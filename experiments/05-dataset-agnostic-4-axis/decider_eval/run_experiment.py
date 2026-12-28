"""Dataset-agnostic exact tokenizer + 4-axis Decider v1.3 (NO 5-class question) + offline NVIDIA validation."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from classifiers import DeciderResult, OpenRouter4AxisDecisionsClassifier
from dataset_loader import EvalItem, build_benchmark
from features import ExactTokenizerFeatureExtractor
from roofline import dynamollm_output_bucket, estimate_qwen3_14b_h100


def eval_length_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    actual = np.maximum(1.0, actual)
    pred = np.maximum(1.0, pred)
    rho = float(spearmanr(pred, actual).statistic)
    tau = float(kendalltau(pred, actual).statistic)
    mae = float(mean_absolute_error(actual, pred))
    mape = float(np.mean(np.abs(pred - actual) / actual) * 100.0)
    med_ape = float(np.median(np.abs(pred - actual) / actual) * 100.0)
    r2_raw = float(r2_score(actual, pred))
    r2_log = float(r2_score(np.log2(actual), np.log2(pred)))
    dyn_acc = float(
        np.mean([dynamollm_output_bucket(a) == dynamollm_output_bucket(p) for a, p in zip(actual, pred)])
    )
    return {
        "spearman_rho": rho,
        "kendall_tau": tau,
        "mae_tokens": mae,
        "mape_pct": mape,
        "median_ape_pct": med_ape,
        "r2_tokens": r2_raw,
        "r2_log2": r2_log,
        "dynamollm_3bucket_acc": dyn_acc,
    }


def eval_roofline_propagation(
    l_in: np.ndarray,
    l_out_actual: np.ndarray,
    l_out_pred: np.ndarray,
    batch: int,
) -> dict[str, float]:
    t_act, t_pred = [], []
    e_act, e_pred = [], []
    b_act, b_pred = [], []
    for li, loa, lop in zip(l_in, l_out_actual, l_out_pred):
        ra = estimate_qwen3_14b_h100(li, loa, batch=batch)
        rp = estimate_qwen3_14b_h100(li, lop, batch=batch)
        t_act.append(ra.total_ms)
        t_pred.append(rp.total_ms)
        e_act.append(ra.phase_energy_j)
        e_pred.append(rp.phase_energy_j)
        b_act.append(ra.total_bytes_gb)
        b_pred.append(rp.total_bytes_gb)

    ta, tp = np.array(t_act), np.array(t_pred)
    ea, ep = np.array(e_act), np.array(e_pred)
    ba, bp = np.array(b_act), np.array(b_pred)
    return {
        "lat_mae_ms": float(mean_absolute_error(ta, tp)),
        "lat_mape_pct": float(np.mean(np.abs(tp - ta) / ta) * 100.0),
        "lat_med_ape_pct": float(np.median(np.abs(tp - ta) / ta) * 100.0),
        "lat_r2": float(r2_score(ta, tp)),
        "lat_spearman": float(spearmanr(tp, ta).statistic),
        "energy_mae_j": float(mean_absolute_error(ea, ep)),
        "energy_mape_pct": float(np.mean(np.abs(ep - ea) / ea) * 100.0),
        "energy_med_ape_pct": float(np.median(np.abs(ep - ea) / ea) * 100.0),
        "energy_r2": float(r2_score(ea, ep)),
        "bytes_mape_pct": float(np.mean(np.abs(bp - ba) / ba) * 100.0),
    }


def eval_separability_probe(X: np.ndarray, y: list[str], skf: StratifiedKFold) -> dict[str, float]:
    preds = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=2.0))
        clf.fit(X[tr], [y[i] for i in tr])
        preds[te] = clf.predict(X[te])
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro")),
    }


def main() -> None:
    cfg_path = SCRIPT_DIR / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    sources_cfg = config["dataset"]["sources"]
    total_sources = sum(len(v) for v in sources_cfg.values())
    total_items_planned = sum(int(s["count"]) for v in sources_cfg.values() for s in v)
    seed = int(config["seed"])

    print("=== Effective Configuration ===")
    print(json.dumps(config, indent=2))
    print(
        f"ORX_RUN_ID={os.environ.get('ORX_RUN_ID', 'local')} "
        f"ORX_EXPERIMENT={os.environ.get('ORX_EXPERIMENT', 'none')} "
        f"ORX_COMMIT={os.environ.get('ORX_COMMIT', 'none')}"
    )

    orx.plan(
        [
            {"phase": "load_and_tokenize", "of": total_sources, "unit": "sources"},
            {"phase": "score_decider_4axis", "of": total_items_planned, "unit": "items"},
            {"phase": "summarize"},
        ]
    )

    # Stage 1: Load exact 250 stratified prompts, run local Rust Qwen3-14B tokenizer, load persisted Qwen3 & NVIDIA records
    run = orx.progress(total=total_sources, unit="sources", phase="load_and_tokenize", interval=0.0)
    extractor = ExactTokenizerFeatureExtractor(config["tokenizer_model"])

    def _on_source(done: int, name: str, count: int) -> None:
        print(f"[load_and_tokenize] ({done}/{total_sources}) loaded & tokenized {name}: {count} items")
        run.step(done)

    items: list[EvalItem] = build_benchmark(config, extractor=extractor, on_source_loaded=_on_source)

    qwen_persisted_path = Path(config["persisted_qwen_predictions"])
    qwen_records = {r["item_id"]: r for r in map(json.loads, qwen_persisted_path.read_text().splitlines()) if r}

    nv_persisted_path = Path(config["persisted_nvidia_predictions"])
    nv_records = {r["item_id"]: r for r in map(json.loads, nv_persisted_path.read_text().splitlines()) if r}

    # Verify exact local tokenizer against recorded Qwen3-14B API prompt_tokens
    tok_diffs = []
    tok_lats = []
    for it in items:
        q = qwen_records[it.item_id]
        tok_diffs.append(int(it.sys_features["exact_input_tokens"]) - int(q["actual_prompt_tokens"]))
        tok_lats.append(it.tok_latency_ms)
    exact_match_rate = float(np.mean([d == 0 for d in tok_diffs]))
    print(
        f"[load_and_tokenize] Exact Rust Qwen3-14B tokenizer vs API prompt_tokens: "
        f"exact_match={exact_match_rate*100:.1f}% ({sum(d==0 for d in tok_diffs)}/{len(tok_diffs)}), "
        f"max_abs_diff={max(abs(d) for d in tok_diffs)}, "
        f"lat mean={np.mean(tok_lats):.2f}ms p50={np.median(tok_lats):.2f}ms p95={np.percentile(tok_lats, 95):.2f}ms"
    )

    # Stage 2: Fresh Decider v1.3 scoring with ONLY the 4 dataset-agnostic continuous semantic axes (NO 5-class category!)
    clf_cfg = config["classifier"]
    decider = OpenRouter4AxisDecisionsClassifier(clf_cfg)
    decider_results: dict[str, DeciderResult] = {}
    d_errors = 0
    d_lats: list[float] = []
    total_cost = 0.0
    total_decider_in_tokens = 0
    running_act: list[float] = []
    running_pred: list[float] = []
    running_lin: list[float] = []

    def _dec_one(item: EvalItem) -> tuple[EvalItem, DeciderResult]:
        exact_toks = int(item.sys_features["exact_input_tokens"])
        state = f"[System metadata: exact_input_tokens={exact_toks} ({len(item.qwen_prompt)} characters)]\n\n{item.decider_window}"
        return item, decider.score(state)

    try:
        with run.phase("score_decider_4axis", total=len(items), unit="items") as p:
            with ThreadPoolExecutor(max_workers=int(clf_cfg.get("concurrency", 3))) as pool:
                futs = [pool.submit(_dec_one, it) for it in items]
                for done, fut in enumerate(as_completed(futs), 1):
                    item, dres = fut.result()
                    decider_results[item.item_id] = dres
                    q = qwen_records[item.item_id]
                    total_cost += dres.cost_usd
                    total_decider_in_tokens += dres.input_tokens
                    d_lats.append(dres.latency_ms)

                    ok = dres.error is None and dres.pred_out_tokens_geo is not None
                    if not ok:
                        d_errors += 1
                        outcome = "error"
                        print(f"[score_decider_4axis] ERROR on {item.item_id}: {dres.error}")
                    else:
                        running_act.append(float(q["actual_completion_tokens"]))
                        running_pred.append(float(dres.pred_out_tokens_geo))
                        running_lin.append(float(item.sys_features["exact_input_tokens"]))
                        act_b = dynamollm_output_bucket(float(q["actual_completion_tokens"]))
                        pred_b = dynamollm_output_bucket(float(dres.pred_out_tokens_geo))
                        outcome = "correct" if act_b == pred_b else "wrong"

                    p.row("items", category=item.true_category, outcome=outcome)
                    if len(running_act) >= 5:
                        arr_a = np.array(running_act)
                        arr_p = np.array(running_pred)
                        arr_l = np.array(running_lin)
                        rho_now = float(spearmanr(arr_p, arr_a).statistic)
                        mape_now = float(np.mean(np.abs(arr_p - arr_a) / arr_a) * 100.0)
                        dyn_now = float(
                            np.mean([dynamollm_output_bucket(a) == dynamollm_output_bucket(pr) for a, pr in zip(arr_a, arr_p)])
                        )
                        rf_now = eval_roofline_propagation(arr_l, arr_a, arr_p, batch=1)["lat_mape_pct"]
                        p.step(
                            done,
                            zs_spearman=rho_now,
                            zs_mape_pct=mape_now,
                            dynamo_bucket_acc=dyn_now,
                            roofline_zs_mape_pct=rf_now,
                            mean_latency_ms=float(np.mean(d_lats)),
                            error_rate=d_errors / done,
                        )
                    else:
                        p.step(done, mean_latency_ms=float(np.mean(d_lats)), error_rate=d_errors / done)

                    if done % 25 == 0 or done == len(items):
                        print(
                            f"[score_decider_4axis] {done}/{len(items)} | valid={len(running_act)} "
                            f"zs_rho={float(spearmanr(running_pred, running_act).statistic) if len(running_act) >= 5 else 0:.3f} "
                            f"lat={np.mean(d_lats):.0f}ms errs={d_errors}"
                        )
    finally:
        decider.close()

    # Stage 3: Full dataset-agnostic analysis (Zero task regexes, Zero 5-class category question)
    with run.phase("summarize") as p:
        items_sorted = sorted(items, key=lambda x: x.item_id)
        records: list[dict[str, Any]] = []
        for it in items_sorted:
            q = qwen_records[it.item_id]
            d = decider_results[it.item_id]
            nv = nv_records[it.item_id]
            if d.error is not None or d.pred_out_tokens_geo is None:
                continue
            exact_lin = float(it.sys_features["exact_input_tokens"])
            act_lout = float(q["actual_completion_tokens"])
            rf_act_b1 = estimate_qwen3_14b_h100(exact_lin, act_lout, batch=1)
            rf_zs_b1 = estimate_qwen3_14b_h100(exact_lin, d.pred_out_tokens_geo, batch=1)
            records.append(
                {
                    "item_id": it.item_id,
                    "true_category": it.true_category,
                    "subsource": it.subsource,
                    "exact_input_tokens": int(it.sys_features["exact_input_tokens"]),
                    "api_prompt_tokens": int(q["actual_prompt_tokens"]),
                    "tok_diff": int(it.sys_features["exact_input_tokens"]) - int(q["actual_prompt_tokens"]),
                    "tok_latency_ms": round(it.tok_latency_ms, 3),
                    "actual_completion_tokens": int(q["actual_completion_tokens"]),
                    "finish_reason": q.get("finish_reason"),
                    "sys_features": it.sys_features,
                    "decider_length_score": d.length_score_raw,
                    "decider_length_bin_probs": d.length_bin_probs,
                    "decider_pred_out_geo": round(d.pred_out_tokens_geo, 2),
                    "decider_pred_out_arith": round(d.pred_out_tokens_arith or d.pred_out_tokens_geo, 2),
                    "decider_semantic_features": d.semantic_features,
                    "decider_latency_ms": round(d.latency_ms, 1),
                    "decider_input_tokens": d.input_tokens,
                    "nvidia_complexity_features": nv["complexity_features"],
                    "nvidia_task_probs": nv["nvidia_task_probs"],
                    "roofline_b1_actual_ms": round(rf_act_b1.total_ms, 2),
                    "roofline_b1_zs_ms": round(rf_zs_b1.total_ms, 2),
                    "roofline_b1_actual_j": round(rf_act_b1.phase_energy_j, 2),
                    "roofline_b1_zs_j": round(rf_zs_b1.phase_energy_j, 2),
                    "prompt_preview": it.qwen_prompt[:180].replace("\n", " "),
                }
            )

        y_cat = [r["true_category"] for r in records]
        l_in = np.array([float(r["exact_input_tokens"]) for r in records])
        l_out_act = np.array([float(r["actual_completion_tokens"]) for r in records])
        l_out_zs_geo = np.array([float(r["decider_pred_out_geo"]) for r in records])
        l_out_zs_arith = np.array([float(r["decider_pred_out_arith"]) for r in records])

        # Strictly dataset-agnostic feature matrices (ZERO task regexes, ZERO 5-class category labels!)
        sys_keys = ["log_input_tokens", "is_prefill_heavy_2k", "chars_per_token", "unique_token_ratio"]
        X_sys = np.array([[r["sys_features"][k] for k in sys_keys] for r in records], dtype=np.float64)
        X_len_only = np.array([[r["sys_features"]["log_input_tokens"]] for r in records], dtype=np.float64)

        X_dec_len = np.array(
            [r["decider_length_bin_probs"] + [float(r["decider_length_score"] or 0.0)] for r in records],
            dtype=np.float64,
        )
        X_dec_sem3 = np.array(
            [
                [
                    r["decider_semantic_features"].get("reasoning_complexity", 0.0),
                    r["decider_semantic_features"].get("exactness_sensitivity", 0.0),
                    r["decider_semantic_features"].get("long_context_dependency", 0.0),
                ]
                for r in records
            ],
            dtype=np.float64,
        )
        X_dec_4scalar = np.hstack([np.array([[float(r["decider_length_score"] or 0.0)] for r in records]), X_dec_sem3])
        X_dec_4full = np.hstack([X_dec_len, X_dec_sem3])
        X_sys_dec4_scalar = np.hstack([X_sys, X_dec_4scalar])
        X_sys_dec4_full = np.hstack([X_sys, X_dec_4full])

        comp_keys = sorted(records[0]["nvidia_complexity_features"].keys())
        task_keys = sorted(records[0]["nvidia_task_probs"].keys())
        X_nv19 = np.array(
            [
                [r["nvidia_complexity_features"][k] for k in comp_keys]
                + [r["nvidia_task_probs"][k] for k in task_keys]
                for r in records
            ],
            dtype=np.float64,
        )
        X_sys_nv19 = np.hstack([X_sys, X_nv19])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        # Part A: Dataset-Agnostic Representation Separability (5-Fold CV sanity check)
        separability_probes = {
            "exact_length_only_1d": eval_separability_probe(X_len_only, y_cat, skf),
            "exact_sys_agnostic_4d": eval_separability_probe(X_sys, y_cat, skf),
            "decider_4axes_scalar_4d": eval_separability_probe(X_dec_4scalar, y_cat, skf),
            "decider_4axes_full_13d": eval_separability_probe(X_dec_4full, y_cat, skf),
            "exact_sys_plus_decider4_scalar_8d": eval_separability_probe(X_sys_dec4_scalar, y_cat, skf),
            "exact_sys_plus_decider4_full_17d": eval_separability_probe(X_sys_dec4_full, y_cat, skf),
            "nvidia_19d_only": eval_separability_probe(X_nv19, y_cat, skf),
            "offline_exact_sys_plus_nvidia_23d": eval_separability_probe(X_sys_nv19, y_cat, skf),
        }

        # Part B: Strictly Out-of-Fold 5-Fold Ridge Calibration for Output-Length & H100 Roofline
        y_log = np.log(np.maximum(1.0, l_out_act))

        def oof_predict_log(X_mat: np.ndarray, alpha: float = 15.0) -> np.ndarray:
            preds_log = np.zeros(len(records), dtype=np.float64)
            for tr, te in skf.split(X_mat, y_cat):
                pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                pipe.fit(X_mat[tr], y_log[tr])
                preds_log[te] = pipe.predict(X_mat[te])
            return np.clip(np.exp(preds_log), 1.0, 2048.0)

        l_out_fixed = np.zeros(len(records), dtype=np.float64)
        for tr, te in skf.split(X_sys, y_cat):
            l_out_fixed[te] = float(np.median(l_out_act[tr]))

        l_out_sys_cal = oof_predict_log(X_sys, alpha=10.0)
        l_out_dec_len_cal = oof_predict_log(X_dec_len, alpha=10.0)
        l_out_nv_cal = oof_predict_log(X_sys_nv19, alpha=20.0)
        l_out_dec4_cal = oof_predict_log(X_sys_dec4_full, alpha=15.0)

        for i, r in enumerate(records):
            r["cal_pred_out_tokens"] = round(float(l_out_dec4_cal[i]), 2)
            r["nv_cal_pred_out_tokens"] = round(float(l_out_nv_cal[i]), 2)
            r["cal_dynamo_bucket"] = dynamollm_output_bucket(float(l_out_dec4_cal[i]))
            rf_cal_b1 = estimate_qwen3_14b_h100(float(r["exact_input_tokens"]), float(l_out_dec4_cal[i]), batch=1)
            r["roofline_b1_cal_ms"] = round(rf_cal_b1.total_ms, 2)
            r["roofline_b1_cal_j"] = round(rf_cal_b1.phase_energy_j, 2)

        methods = {
            "fixed_median_baseline": l_out_fixed,
            "exact_sys_agnostic_only_cv": l_out_sys_cal,
            "decider_9bin_zeroshot_geo": l_out_zs_geo,
            "decider_9bin_zeroshot_arith": l_out_zs_arith,
            "decider_9bin_calibrated_cv": l_out_dec_len_cal,
            "offline_exact_sys_plus_nvidia_cv": l_out_nv_cal,
            "agnostic_exact_sys_plus_decider4_cv": l_out_dec4_cal,
        }

        length_eval: dict[str, dict[str, float]] = {}
        roofline_b1_eval: dict[str, dict[str, float]] = {}
        roofline_b32_eval: dict[str, dict[str, float]] = {}
        for mname, mpred in methods.items():
            length_eval[mname] = eval_length_metrics(l_out_act, mpred)
            roofline_b1_eval[mname] = eval_roofline_propagation(l_in, l_out_act, mpred, batch=1)
            roofline_b32_eval[mname] = eval_roofline_propagation(l_in, l_out_act, mpred, batch=32)
            p.row(
                "methods",
                method=mname,
                spearman_rho=length_eval[mname]["spearman_rho"],
                mape_pct=length_eval[mname]["mape_pct"],
                r2_log2=length_eval[mname]["r2_log2"],
                dynamo_acc=length_eval[mname]["dynamollm_3bucket_acc"],
                rf_b1_lat_mape=roofline_b1_eval[mname]["lat_mape_pct"],
                rf_b1_energy_mape=roofline_b1_eval[mname]["energy_mape_pct"],
            )

        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_sub[r["subsource"]].append(r)
        per_subsource: dict[str, dict[str, Any]] = {}
        for sub in sorted(by_sub.keys()):
            srecs = by_sub[sub]
            sa = np.array([float(r["actual_completion_tokens"]) for r in srecs])
            szs = np.array([float(r["decider_pred_out_geo"]) for r in srecs])
            scal = np.array([float(r["cal_pred_out_tokens"]) for r in srecs])
            snv = np.array([float(r["nv_cal_pred_out_tokens"]) for r in srecs])
            slin = np.array([float(r["exact_input_tokens"]) for r in srecs])
            rf_zs_sub = eval_roofline_propagation(slin, sa, szs, batch=1)
            rf_cal_sub = eval_roofline_propagation(slin, sa, scal, batch=1)
            rf_nv_sub = eval_roofline_propagation(slin, sa, snv, batch=1)
            per_subsource[sub] = {
                "count": len(srecs),
                "mean_prompt_tokens": float(np.mean(slin)),
                "median_prompt_tokens": float(np.median(slin)),
                "mean_chars_per_token": float(np.mean([r["sys_features"]["chars_per_token"] for r in srecs])),
                "mean_unique_token_ratio": float(np.mean([r["sys_features"]["unique_token_ratio"] for r in srecs])),
                "mean_exactness": float(np.mean([r["decider_semantic_features"]["exactness_sensitivity"] for r in srecs])),
                "mean_reasoning": float(np.mean([r["decider_semantic_features"]["reasoning_complexity"] for r in srecs])),
                "mean_long_ctx": float(np.mean([r["decider_semantic_features"]["long_context_dependency"] for r in srecs])),
                "mean_length_score_norm": float(np.mean([float(r["decider_length_score"] or 0.0) / 8.0 for r in srecs])),
                "actual_median_out": float(np.median(sa)),
                "actual_mean_out": float(np.mean(sa)),
                "zs_median_out": float(np.median(szs)),
                "cal_median_out": float(np.median(scal)),
                "nv_cal_median_out": float(np.median(snv)),
                "zs_spearman": float(spearmanr(szs, sa).statistic) if np.std(szs) > 0 and np.std(sa) > 0 else 0.0,
                "cal_spearman": float(spearmanr(scal, sa).statistic) if np.std(scal) > 0 and np.std(sa) > 0 else 0.0,
                "zs_mape_pct": float(np.mean(np.abs(szs - sa) / sa) * 100.0),
                "cal_mape_pct": float(np.mean(np.abs(scal - sa) / sa) * 100.0),
                "rf_b1_zs_lat_mape": rf_zs_sub["lat_mape_pct"],
                "rf_b1_cal_lat_mape": rf_cal_sub["lat_mape_pct"],
                "rf_b1_cal_energy_mape": rf_cal_sub["energy_mape_pct"],
                "rf_b1_nv_lat_mape": rf_nv_sub["lat_mape_pct"],
            }
            p.row(
                "subsources",
                subsource=sub,
                actual_med_out=float(np.median(sa)),
                zs_med_out=float(np.median(szs)),
                cal_med_out=float(np.median(scal)),
                cal_spearman=per_subsource[sub]["cal_spearman"],
                rf_cal_lat_mape=rf_cal_sub["lat_mape_pct"],
                count=len(srecs),
            )

        zs_m = length_eval["decider_9bin_zeroshot_geo"]
        cal_m = length_eval["agnostic_exact_sys_plus_decider4_cv"]
        rf_zs_b1 = roofline_b1_eval["decider_9bin_zeroshot_geo"]
        rf_cal_b1 = roofline_b1_eval["agnostic_exact_sys_plus_decider4_cv"]

        p.step(
            1,
            cal_spearman=cal_m["spearman_rho"],
            zs_spearman=zs_m["spearman_rho"],
            cal_mape_pct=cal_m["mape_pct"],
            zs_mape_pct=zs_m["mape_pct"],
            cal_r2_log2=cal_m["r2_log2"],
            dynamo_bucket_acc=cal_m["dynamollm_3bucket_acc"],
            roofline_cal_lat_mape_pct=rf_cal_b1["lat_mape_pct"],
            roofline_zs_mape_pct=rf_zs_b1["lat_mape_pct"],
            roofline_cal_energy_mape_pct=rf_cal_b1["energy_mape_pct"],
            roofline_cal_lat_r2=rf_cal_b1["lat_r2"],
            mean_latency_ms=float(np.mean(d_lats)),
            error_rate=(len(items) - len(records)) / max(1, len(items)),
        )

        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary_payload = {
            "experiment_name": config["experiment_name"],
            "tokenizer_model": config["tokenizer_model"],
            "target_model": config["target_llm"]["model"],
            "decider_model": clf_cfg["model"],
            "decider_questions": list(clf_cfg["questions"].keys()),
            "n_planned": len(items),
            "n_valid": len(records),
            "exact_tokenizer_verification": {
                "exact_match_rate": exact_match_rate,
                "exact_matches": sum(d == 0 for d in tok_diffs),
                "max_abs_diff": max(abs(d) for d in tok_diffs),
                "mean_tok_latency_ms": float(np.mean(tok_lats)),
                "p50_tok_latency_ms": float(np.median(tok_lats)),
                "p95_tok_latency_ms": float(np.percentile(tok_lats, 95)),
            },
            "total_cost_usd": total_cost,
            "total_decider_input_tokens": total_decider_in_tokens,
            "mean_decider_latency_ms": float(np.mean(d_lats)),
            "p50_decider_latency_ms": float(np.median(d_lats)),
            "p95_decider_latency_ms": float(np.percentile(d_lats, 95)),
            "separability_probes_5fold_cv": separability_probes,
            "length_evaluation": length_eval,
            "roofline_h100_batch1": roofline_b1_eval,
            "roofline_h100_batch32": roofline_b32_eval,
            "per_subsource": per_subsource,
        }
        with (out_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        print("\n" + "=" * 96)
        print("FINAL SUMMARY: DATASET-AGNOSTIC EXACT TOKENIZER + 4-AXIS DECIDER (ZERO 5-CLASS, ZERO REGEX)")
        print("=" * 96)
        print(
            f"Valid: {len(records)}/{len(items)} | Exact Rust Tokenizer Match: {exact_match_rate*100:.1f}% "
            f"(max diff={max(abs(d) for d in tok_diffs)}, p50={np.median(tok_lats):.2f}ms, p95={np.percentile(tok_lats, 95):.2f}ms)"
        )
        print(
            f"Decider 4-Axis (NO category) Latency: mean={np.mean(d_lats):.1f}ms, p50={np.median(d_lats):.1f}ms | "
            f"Tokens: {total_decider_in_tokens} | Extra API Spend: ${total_cost:.5f}"
        )

        print("\n--- Dataset-Agnostic Representation Separability (5-Fold CV Probe, ZERO Task Regexes) ---")
        for pname, pm in separability_probes.items():
            print(f"  {pname:<38} Acc={pm['accuracy']*100:5.1f}%  MacroF1={pm['macro_f1']*100:5.1f}%")

        print("\n--- Output-Length Prediction vs Real Qwen3-14B completion_tokens (ZERO Task Regexes) ---")
        print(f"{'Method':<36} {'Spear':>7} {'Kend':>7} {'MAE':>6} {'MAPE%':>7} {'MedAPE':>7} {'R2log2':>7} {'Dyn3B%':>7}")
        for mname, m in length_eval.items():
            print(
                f"{mname:<36} {m['spearman_rho']:>+7.3f} {m['kendall_tau']:>+7.3f} "
                f"{m['mae_tokens']:>6.1f} {m['mape_pct']:>7.1f} {m['median_ape_pct']:>7.1f} "
                f"{m['r2_log2']:>+7.3f} {m['dynamollm_3bucket_acc']*100:>6.1f}%"
            )

        print("\n--- End-to-End H100 Qwen3-14B Roofline Propagation (Batch=1) ---")
        print(f"{'Method':<36} {'LatMAE':>8} {'LatMAPE':>8} {'LatMed%':>8} {'LatR2':>7} {'EngMAPE':>8} {'EngR2':>7}")
        for mname, m in roofline_b1_eval.items():
            print(
                f"{mname:<36} {m['lat_mae_ms']:>7.1f}ms {m['lat_mape_pct']:>7.1f}% {m['lat_med_ape_pct']:>7.1f}% "
                f"{m['lat_r2']:>+7.3f} {m['energy_mape_pct']:>7.1f}% {m['energy_r2']:>+7.3f}"
            )

        print("\n--- End-to-End H100 Qwen3-14B Roofline Propagation (Batch=32) ---")
        print(f"{'Method':<36} {'LatMAE':>8} {'LatMAPE':>8} {'LatMed%':>8} {'LatR2':>7} {'EngMAPE':>8} {'EngR2':>7}")
        for mname, m in roofline_b32_eval.items():
            print(
                f"{mname:<36} {m['lat_mae_ms']:>7.1f}ms {m['lat_mape_pct']:>7.1f}% {m['lat_med_ape_pct']:>7.1f}% "
                f"{m['lat_r2']:>+7.3f} {m['energy_mape_pct']:>7.1f}% {m['energy_r2']:>+7.3f}"
            )

        print("\n--- Per-Dataset Semantic Fingerprints (4-Axis Decider, NO 5-Class) & H100 B=1 Error ---")
        print(f"{'Dataset':<15} {'InTok':>6} {'Exact':>6} {'Reas':>6} {'LCtx':>6} {'ActMed':>7} {'ZSMed':>6} {'CalMed':>7} {'RF-Cal%':>8} {'RF-NV%':>7}")
        for sub, s in per_subsource.items():
            print(
                f"{sub:<15} {s['mean_prompt_tokens']:>6.0f} {s['mean_exactness']*100:>5.1f}% "
                f"{s['mean_reasoning']*100:>5.1f}% {s['mean_long_ctx']*100:>5.1f}% "
                f"{s['actual_median_out']:>7.1f} {s['zs_median_out']:>6.1f} {s['cal_median_out']:>7.1f} "
                f"{s['rf_b1_cal_lat_mape']:>7.1f}% {s['rf_b1_nv_lat_mape']:>6.1f}%"
            )
        print("=" * 96)


if __name__ == "__main__":
    main()
