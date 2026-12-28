"""Validate Decider v1.3 output-length prediction against real Qwen3-14B completion_tokens & H100 Roofline."""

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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from classifiers import DeciderResult, GenerationResult, OpenRouterMultiAxisDecisionsClassifier, OpenRouterQwenGenerator
from dataset_loader import EvalItem, build_benchmark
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


def main() -> None:
    cfg_path = SCRIPT_DIR / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    categories: list[str] = list(config["categories"])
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
            {"phase": "load_data", "of": total_sources, "unit": "sources"},
            {"phase": "generate_qwen", "of": total_items_planned, "unit": "items"},
            {"phase": "predict_decider", "of": total_items_planned, "unit": "items"},
            {"phase": "summarize"},
        ]
    )

    # Stage 1: Load 250 stratified prompts
    run = orx.progress(total=total_sources, unit="sources", phase="load_data", interval=0.0)

    def _on_source(done: int, name: str, count: int) -> None:
        print(f"[load_data] ({done}/{total_sources}) loaded {name}: {count} items")
        run.step(done)

    items: list[EvalItem] = build_benchmark(config, on_source_loaded=_on_source)
    print(f"[load_data] Prepared {len(items)} prompts across {len(categories)} categories.")

    # Stage 2: Collect true Qwen3-14B completion_tokens & prompt_tokens
    llm_cfg = config["target_llm"]
    qwen = OpenRouterQwenGenerator(llm_cfg)
    qwen_results: dict[str, GenerationResult] = {}
    total_cost = 0.0
    q_errors = 0
    q_out_toks: list[int] = []
    q_lats: list[float] = []

    def _gen_one(item: EvalItem) -> tuple[EvalItem, GenerationResult]:
        return item, qwen.generate(item.qwen_prompt)

    try:
        with run.phase("generate_qwen", total=len(items), unit="items") as p:
            with ThreadPoolExecutor(max_workers=int(llm_cfg.get("concurrency", 5))) as pool:
                futs = [pool.submit(_gen_one, it) for it in items]
                for done, fut in enumerate(as_completed(futs), 1):
                    item, gres = fut.result()
                    qwen_results[item.item_id] = gres
                    total_cost += gres.cost_usd
                    if gres.error is not None or gres.completion_tokens <= 0:
                        q_errors += 1
                        print(f"[generate_qwen] ERROR on {item.item_id}: {gres.error}")
                    else:
                        q_out_toks.append(gres.completion_tokens)
                        q_lats.append(gres.latency_ms)
                    p.step(
                        done,
                        mean_actual_out_toks=float(np.mean(q_out_toks)) if q_out_toks else 0.0,
                        error_rate=q_errors / done,
                    )
                    if total_cost > 0:
                        p.spend(total_cost)
                    if done % 25 == 0 or done == len(items):
                        print(
                            f"[generate_qwen] {done}/{len(items)} | mean_out={np.mean(q_out_toks) if q_out_toks else 0:.1f} tok "
                            f"cost=${total_cost:.4f} errs={q_errors}"
                        )
    finally:
        qwen.close()

    # Stage 3: Predict expected_output_length with Decider v1.3 (9 log-spaced bins + exact prompt_tokens header)
    clf_cfg = config["classifier"]
    decider = OpenRouterMultiAxisDecisionsClassifier(clf_cfg)
    decider_results: dict[str, DeciderResult] = {}
    d_errors = 0
    d_lats: list[float] = []
    running_act: list[float] = []
    running_pred: list[float] = []
    running_lin: list[float] = []

    def _dec_one(item: EvalItem) -> tuple[EvalItem, DeciderResult]:
        gres = qwen_results[item.item_id]
        l_in_tok = gres.prompt_tokens if gres.prompt_tokens > 0 else int(round(item.o1_features["est_input_tokens"]))
        state = f"[System metadata: input_tokens={l_in_tok} ({len(item.qwen_prompt)} characters)]\n\n{item.decider_window}"
        return item, decider.classify(state)

    try:
        with run.phase("predict_decider", total=len(items), unit="items") as p:
            with ThreadPoolExecutor(max_workers=int(clf_cfg.get("concurrency", 3))) as pool:
                futs = [pool.submit(_dec_one, it) for it in items]
                for done, fut in enumerate(as_completed(futs), 1):
                    item, dres = fut.result()
                    decider_results[item.item_id] = dres
                    gres = qwen_results[item.item_id]
                    total_cost += dres.cost_usd
                    d_lats.append(dres.latency_ms)

                    ok = (
                        dres.error is None
                        and dres.pred_out_tokens_geo is not None
                        and gres.error is None
                        and gres.completion_tokens > 0
                    )
                    if not ok:
                        d_errors += 1
                        outcome = "error"
                        if dres.error:
                            print(f"[predict_decider] ERROR on {item.item_id}: {dres.error}")
                    else:
                        running_act.append(float(gres.completion_tokens))
                        running_pred.append(float(dres.pred_out_tokens_geo))
                        running_lin.append(float(gres.prompt_tokens))
                        act_b = dynamollm_output_bucket(gres.completion_tokens)
                        pred_b = dynamollm_output_bucket(dres.pred_out_tokens_geo)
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
                            error_rate=(q_errors + d_errors) / done,
                        )
                    else:
                        p.step(done, mean_latency_ms=float(np.mean(d_lats)), error_rate=(q_errors + d_errors) / done)

                    if done % 25 == 0 or done == len(items):
                        print(
                            f"[predict_decider] {done}/{len(items)} | valid={len(running_act)} "
                            f"zs_rho={float(spearmanr(running_pred, running_act).statistic) if len(running_act)>=5 else 0:.3f} "
                            f"lat={np.mean(d_lats):.0f}ms"
                        )
    finally:
        decider.close()

    # Stage 4: Full analysis — Zero-Shot vs 5-Fold Calibrated vs O(1) vs Fixed, plus H100 Roofline Latency & Energy
    with run.phase("summarize") as p:
        items_sorted = sorted(items, key=lambda x: x.item_id)
        records: list[dict[str, Any]] = []
        for it in items_sorted:
            g = qwen_results[it.item_id]
            d = decider_results[it.item_id]
            if g.error is not None or g.completion_tokens <= 0 or d.error is not None or d.pred_out_tokens_geo is None:
                continue
            rf_act_b1 = estimate_qwen3_14b_h100(g.prompt_tokens, g.completion_tokens, batch=1)
            rf_zs_b1 = estimate_qwen3_14b_h100(g.prompt_tokens, d.pred_out_tokens_geo, batch=1)
            records.append(
                {
                    "item_id": it.item_id,
                    "true_category": it.true_category,
                    "subsource": it.subsource,
                    "actual_prompt_tokens": g.prompt_tokens,
                    "actual_completion_tokens": g.completion_tokens,
                    "actual_reasoning_tokens": g.reasoning_tokens,
                    "finish_reason": g.finish_reason,
                    "qwen_latency_ms": round(g.latency_ms, 1),
                    "qwen_cost_usd": g.cost_usd,
                    "decider_pred_category": d.predicted_category,
                    "decider_length_score": d.length_score_raw,
                    "decider_length_bin_probs": d.length_bin_probs,
                    "decider_pred_out_geo": round(d.pred_out_tokens_geo, 2),
                    "decider_pred_out_arith": round(d.pred_out_tokens_arith or d.pred_out_tokens_geo, 2),
                    "decider_category_probs": d.category_probs,
                    "decider_semantic_features": d.semantic_features,
                    "decider_latency_ms": round(d.latency_ms, 1),
                    "o1_features": it.o1_features,
                    "actual_dynamo_bucket": dynamollm_output_bucket(g.completion_tokens),
                    "zs_dynamo_bucket": dynamollm_output_bucket(d.pred_out_tokens_geo),
                    "roofline_b1_actual_ms": round(rf_act_b1.total_ms, 2),
                    "roofline_b1_zs_ms": round(rf_zs_b1.total_ms, 2),
                    "roofline_b1_actual_j": round(rf_act_b1.phase_energy_j, 2),
                    "roofline_b1_zs_j": round(rf_zs_b1.phase_energy_j, 2),
                    "prompt_preview": it.qwen_prompt[:180].replace("\n", " "),
                    "output_preview": g.output_preview,
                }
            )

        y_cat = [r["true_category"] for r in records]
        l_in = np.array([float(r["actual_prompt_tokens"]) for r in records])
        l_out_act = np.array([float(r["actual_completion_tokens"]) for r in records])
        l_out_zs_geo = np.array([float(r["decider_pred_out_geo"]) for r in records])
        l_out_zs_arith = np.array([float(r["decider_pred_out_arith"]) for r in records])

        # 5-fold stratified cross-validation for calibrated predictors (strictly out-of-fold!)
        o1_keys = [
            "log_input_tokens",
            "is_prefill_heavy_2k",
            "line_count_log",
            "code_syntax_score",
            "math_digit_ratio",
            "has_mcq_options",
            "structured_data_score",
        ]
        X_o1 = np.array([[r["o1_features"][k] for k in o1_keys] for r in records], dtype=np.float64)
        X_dec_len = np.array(
            [r["decider_length_bin_probs"] + [float(r["decider_length_score"] or 0.0)] for r in records],
            dtype=np.float64,
        )
        X_dec_all = np.array(
            [
                r["decider_length_bin_probs"]
                + [float(r["decider_length_score"] or 0.0)]
                + [r["decider_category_probs"].get(c, 0.0) for c in categories]
                + [
                    r["decider_semantic_features"].get("reasoning_complexity", 0.0),
                    r["decider_semantic_features"].get("exactness_sensitivity", 0.0),
                    r["decider_semantic_features"].get("long_context_dependency", 0.0),
                ]
                for r in records
            ],
            dtype=np.float64,
        )
        X_hybrid = np.hstack([X_o1, X_dec_all])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        y_log = np.log(np.maximum(1.0, l_out_act))

        def oof_predict_log(X_mat: np.ndarray, alpha: float = 10.0) -> np.ndarray:
            preds_log = np.zeros(len(records), dtype=np.float64)
            for tr, te in skf.split(X_mat, y_cat):
                pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                pipe.fit(X_mat[tr], y_log[tr])
                preds_log[te] = pipe.predict(X_mat[te])
            return np.clip(np.exp(preds_log), 1.0, 2048.0)

        # Out-of-fold global median baseline
        l_out_fixed = np.zeros(len(records), dtype=np.float64)
        for tr, te in skf.split(X_o1, y_cat):
            l_out_fixed[te] = float(np.median(l_out_act[tr]))

        l_out_o1_cal = oof_predict_log(X_o1, alpha=10.0)
        l_out_dec_len_cal = oof_predict_log(X_dec_len, alpha=10.0)
        l_out_hybrid_cal = oof_predict_log(X_hybrid, alpha=20.0)

        # Attach calibrated predictions per record
        for i, r in enumerate(records):
            r["cal_pred_out_tokens"] = round(float(l_out_hybrid_cal[i]), 2)
            r["cal_dynamo_bucket"] = dynamollm_output_bucket(float(l_out_hybrid_cal[i]))
            rf_cal_b1 = estimate_qwen3_14b_h100(r["actual_prompt_tokens"], float(l_out_hybrid_cal[i]), batch=1)
            r["roofline_b1_cal_ms"] = round(rf_cal_b1.total_ms, 2)
            r["roofline_b1_cal_j"] = round(rf_cal_b1.phase_energy_j, 2)

        methods = {
            "fixed_median_baseline": l_out_fixed,
            "o1_features_only_cv": l_out_o1_cal,
            "decider_9bin_zeroshot_geo": l_out_zs_geo,
            "decider_9bin_zeroshot_arith": l_out_zs_arith,
            "decider_9bin_calibrated_cv": l_out_dec_len_cal,
            "hybrid_o1_plus_decider_cv": l_out_hybrid_cal,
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

        # Per-subsource breakdown
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_sub[r["subsource"]].append(r)
        per_subsource: dict[str, dict[str, Any]] = {}
        for sub in sorted(by_sub.keys()):
            srecs = by_sub[sub]
            sa = np.array([float(r["actual_completion_tokens"]) for r in srecs])
            szs = np.array([float(r["decider_pred_out_geo"]) for r in srecs])
            scal = np.array([float(r["cal_pred_out_tokens"]) for r in srecs])
            slin = np.array([float(r["actual_prompt_tokens"]) for r in srecs])
            rf_zs_sub = eval_roofline_propagation(slin, sa, szs, batch=1)
            rf_cal_sub = eval_roofline_propagation(slin, sa, scal, batch=1)
            per_subsource[sub] = {
                "count": len(srecs),
                "mean_prompt_tokens": float(np.mean(slin)),
                "actual_median_out": float(np.median(sa)),
                "actual_mean_out": float(np.mean(sa)),
                "zs_median_out": float(np.median(szs)),
                "cal_median_out": float(np.median(scal)),
                "zs_spearman": float(spearmanr(szs, sa).statistic) if np.std(szs) > 0 and np.std(sa) > 0 else 0.0,
                "cal_spearman": float(spearmanr(scal, sa).statistic) if np.std(scal) > 0 and np.std(sa) > 0 else 0.0,
                "zs_mape_pct": float(np.mean(np.abs(szs - sa) / sa) * 100.0),
                "cal_mape_pct": float(np.mean(np.abs(scal - sa) / sa) * 100.0),
                "rf_b1_zs_lat_mape": rf_zs_sub["lat_mape_pct"],
                "rf_b1_cal_lat_mape": rf_cal_sub["lat_mape_pct"],
                "rf_b1_cal_energy_mape": rf_cal_sub["energy_mape_pct"],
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
        cal_m = length_eval["hybrid_o1_plus_decider_cv"]
        rf_zs_b1 = roofline_b1_eval["decider_9bin_zeroshot_geo"]
        rf_cal_b1 = roofline_b1_eval["hybrid_o1_plus_decider_cv"]
        rf_fix_b1 = roofline_b1_eval["fixed_median_baseline"]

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
        if total_cost > 0:
            p.spend(total_cost)

        # Save outputs
        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary_payload = {
            "experiment_name": config["experiment_name"],
            "target_model": llm_cfg["model"],
            "reasoning_enabled": llm_cfg["reasoning_enabled"],
            "decider_model": clf_cfg["model"],
            "n_planned": len(items),
            "n_valid": len(records),
            "n_finish_length": sum(1 for r in records if r["finish_reason"] == "length"),
            "total_cost_usd": total_cost,
            "mean_decider_latency_ms": float(np.mean(d_lats)),
            "length_evaluation": length_eval,
            "roofline_h100_batch1": roofline_b1_eval,
            "roofline_h100_batch32": roofline_b32_eval,
            "per_subsource": per_subsource,
        }
        with (out_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        print("\n" + "=" * 92)
        print("FINAL SUMMARY: DECIDER v1.3 OUTPUT-LENGTH & H100 ROOFLINE VALIDATION (TARGET: QWEN3-14B)")
        print("=" * 92)
        print(
            f"Valid items: {len(records)}/{len(items)} | finish_reason=='length': {summary_payload['n_finish_length']} | "
            f"Actual Qwen3-14B out_toks: median={np.median(l_out_act):.1f}, mean={np.mean(l_out_act):.1f}, "
            f"p90={np.percentile(l_out_act, 90):.1f}, max={np.max(l_out_act):.0f}"
        )
        print(f"Total API spend: ${total_cost:.5f} | Decider mean latency: {np.mean(d_lats):.1f}ms")

        print("\n--- Output-Length Prediction Accuracy vs Real Qwen3-14B completion_tokens ---")
        print(f"{'Method':<28} {'Spear':>7} {'Kend':>7} {'MAE':>7} {'MAPE%':>7} {'MedAPE':>7} {'R2log2':>7} {'Dyn3B%':>7}")
        for mname, m in length_eval.items():
            print(
                f"{mname:<28} {m['spearman_rho']:>+7.3f} {m['kendall_tau']:>+7.3f} "
                f"{m['mae_tokens']:>7.1f} {m['mape_pct']:>7.1f} {m['median_ape_pct']:>7.1f} "
                f"{m['r2_log2']:>+7.3f} {m['dynamollm_3bucket_acc']*100:>6.1f}%"
            )

        print("\n--- End-to-End H100 Qwen3-14B Roofline Propagation (Batch=1) ---")
        print(f"{'Method':<28} {'LatMAE':>8} {'LatMAPE':>8} {'LatMed%':>8} {'LatR2':>7} {'EngMAPE':>8} {'EngR2':>7}")
        for mname, m in roofline_b1_eval.items():
            print(
                f"{mname:<28} {m['lat_mae_ms']:>7.1f}ms {m['lat_mape_pct']:>7.1f}% {m['lat_med_ape_pct']:>7.1f}% "
                f"{m['lat_r2']:>+7.3f} {m['energy_mape_pct']:>7.1f}% {m['energy_r2']:>+7.3f}"
            )

        print("\n--- End-to-End H100 Qwen3-14B Roofline Propagation (Batch=32) ---")
        print(f"{'Method':<28} {'LatMAE':>8} {'LatMAPE':>8} {'LatMed%':>8} {'LatR2':>7} {'EngMAPE':>8} {'EngR2':>7}")
        for mname, m in roofline_b32_eval.items():
            print(
                f"{mname:<28} {m['lat_mae_ms']:>7.1f}ms {m['lat_mape_pct']:>7.1f}% {m['lat_med_ape_pct']:>7.1f}% "
                f"{m['lat_r2']:>+7.3f} {m['energy_mape_pct']:>7.1f}% {m['energy_r2']:>+7.3f}"
            )

        print("\n--- Per-Dataset Actual Qwen3-14B Output Length vs Decider Zero-Shot & Calibrated ---")
        print(f"{'Dataset':<15} {'N':>3} {'InTok':>6} {'ActMed':>7} {'ZSMed':>7} {'CalMed':>7} {'ZS-Rho':>7} {'RF-ZS%':>7} {'RF-Cal%':>8}")
        for sub, s in per_subsource.items():
            print(
                f"{sub:<15} {s['count']:>3d} {s['mean_prompt_tokens']:>6.0f} "
                f"{s['actual_median_out']:>7.1f} {s['zs_median_out']:>7.1f} {s['cal_median_out']:>7.1f} "
                f"{s['zs_spearman']:>+7.3f} {s['rf_b1_zs_lat_mape']:>6.1f}% {s['rf_b1_cal_lat_mape']:>7.1f}%"
            )
        print("=" * 92)


if __name__ == "__main__":
    main()
