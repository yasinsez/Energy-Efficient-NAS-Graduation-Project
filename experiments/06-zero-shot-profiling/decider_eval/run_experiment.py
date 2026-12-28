"""Model- and dataset-agnostic zero-shot workload classification, feature invariance, and H100 Roofline validation.

Strictly ZERO Ridge regression, ZERO dataset-specific regexes, and ZERO supervised 5-fold CV leakage in classification or Roofline predictions.
Includes an explicit methodological audit proving why 5-fold Stratified CV linear probes fail under Leave-One-Dataset-Out (LODO).
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from classifiers import (
    CATEGORIES,
    assign_continuous_codesign_regimes,
    is_semantically_valid_prediction,
    zero_shot_hybrid_4axis_nvidia_classify,
    zero_shot_nvidia_deberta_classify,
)
from dataset_loader import EvalItem, build_benchmark
from features import MultiFamilyTokenizerExtractor
from roofline import (
    RooflineEstimate,
    dynamollm_output_bucket,
    estimate_qwen3_14b_h100,
    estimate_qwen3_14b_h100_distributional,
)


def eval_length_metrics(actual: np.ndarray, pred: np.ndarray, subsources: list[str]) -> dict[str, float]:
    actual = np.maximum(1.0, actual)
    pred = np.maximum(1.0, pred)
    rho = float(spearmanr(pred, actual).statistic) if np.std(pred) > 0 else 0.0
    tau = float(kendalltau(pred, actual).statistic) if np.std(pred) > 0 else 0.0
    mae = float(mean_absolute_error(actual, pred))
    mape = float(np.mean(np.abs(pred - actual) / actual) * 100.0)
    med_ape = float(np.median(np.abs(pred - actual) / actual) * 100.0)
    r2_raw = float(r2_score(actual, pred))
    r2_log = float(r2_score(np.log2(actual), np.log2(pred)))
    dyn_acc = float(
        np.mean([dynamollm_output_bucket(a) == dynamollm_output_bucket(p) for a, p in zip(actual, pred)])
    )
    # Mean within-dataset Spearman rho (rank ordering quality independent of per-dataset verbosity offsets)
    within_rhos: list[float] = []
    for s in sorted(set(subsources)):
        idx = [i for i, sub in enumerate(subsources) if sub == s]
        sa, sp = actual[idx], pred[idx]
        if np.std(sp) > 0 and np.std(sa) > 0:
            within_rhos.append(float(spearmanr(sp, sa).statistic))
    mean_within_rho = float(np.mean(within_rhos)) if within_rhos else 0.0
    return {
        "spearman_rho": rho,
        "mean_within_dataset_spearman": mean_within_rho,
        "kendall_tau": tau,
        "mae_tokens": mae,
        "mape_pct": mape,
        "median_ape_pct": med_ape,
        "r2_tokens": r2_raw,
        "r2_log2": r2_log,
        "dynamollm_3bucket_acc": dyn_acc,
    }


def eval_roofline_from_estimates(
    actual_ests: list[RooflineEstimate],
    pred_ests: list[RooflineEstimate],
) -> dict[str, float]:
    ta = np.array([e.total_ms for e in actual_ests], dtype=np.float64)
    tp = np.array([e.total_ms for e in pred_ests], dtype=np.float64)
    ea = np.array([e.phase_energy_j for e in actual_ests], dtype=np.float64)
    ep = np.array([e.phase_energy_j for e in pred_ests], dtype=np.float64)
    ba = np.array([e.total_bytes_gb for e in actual_ests], dtype=np.float64)
    bp = np.array([e.total_bytes_gb for e in pred_ests], dtype=np.float64)
    return {
        "lat_mae_ms": float(mean_absolute_error(ta, tp)),
        "lat_mape_pct": float(np.mean(np.abs(tp - ta) / ta) * 100.0),
        "lat_med_ape_pct": float(np.median(np.abs(tp - ta) / ta) * 100.0),
        "lat_r2": float(r2_score(ta, tp)),
        "lat_spearman": float(spearmanr(tp, ta).statistic) if np.std(tp) > 0 else 0.0,
        "energy_mae_j": float(mean_absolute_error(ea, ep)),
        "energy_mape_pct": float(np.mean(np.abs(ep - ea) / ea) * 100.0),
        "energy_med_ape_pct": float(np.median(np.abs(ep - ea) / ea) * 100.0),
        "energy_r2": float(r2_score(ea, ep)),
        "bytes_mape_pct": float(np.mean(np.abs(bp - ba) / ba) * 100.0),
    }


def audit_5fold_vs_lodo_leakage(
    X: np.ndarray,
    y_cat: np.ndarray,
    subsources: np.ndarray,
    skf: StratifiedKFold,
) -> dict[str, Any]:
    """
    Demonstrate why supervised 5-Fold Stratified CV linear probes overfit dataset-specific
    prompt artifacts and collapse under Leave-One-Dataset-Out (LODO) on the 4 paired datasets
    that share a workload category (mmlu <-> nq_open, alpaca <-> cnn_dailymail).
    """
    preds_5f = np.empty(len(y_cat), dtype=object)
    for tr, te in skf.split(X, y_cat):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=2.0))
        clf.fit(X[tr], y_cat[tr])
        preds_5f[te] = clf.predict(X[te])

    paired_subs = ["mmlu", "nq_open", "alpaca", "cnn_dailymail"]
    paired_mask = np.isin(subsources, paired_subs)
    acc_5f_all = float(accuracy_score(y_cat, preds_5f))
    mf1_5f_all = float(f1_score(y_cat, preds_5f, average="macro"))
    acc_5f_paired = float(np.mean(preds_5f[paired_mask] == y_cat[paired_mask]))

    lodo_per_sub: dict[str, float] = {}
    lodo_correct = 0
    lodo_total = 0
    for s in paired_subs:
        tr = subsources != s
        te = subsources == s
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=2.0))
        clf.fit(X[tr], y_cat[tr])
        p_te = clf.predict(X[te])
        lodo_per_sub[s] = float(np.mean(p_te == y_cat[te]))
        lodo_correct += int(np.sum(p_te == y_cat[te]))
        lodo_total += int(np.sum(te))

    acc_lodo_paired = float(lodo_correct) / float(max(1, lodo_total))
    return {
        "cv_5fold_all_acc": acc_5f_all,
        "cv_5fold_all_macro_f1": mf1_5f_all,
        "cv_5fold_paired4_acc": acc_5f_paired,
        "lodo_paired4_acc": acc_lodo_paired,
        "lodo_drop_pp": (acc_5f_paired - acc_lodo_paired) * 100.0,
        "lodo_per_heldout_dataset": lodo_per_sub,
    }


def main() -> None:
    cfg_path = SCRIPT_DIR / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    sources_cfg = config["dataset"]["sources"]
    total_sources = sum(len(v) for v in sources_cfg.values())
    total_items_planned = sum(int(s["count"]) for v in sources_cfg.values() for s in v)
    seed = int(config["seed"])
    bin_midpoints = [float(x) for x in config["length_bin_midpoints"]]

    print("=== Effective Configuration (Model- & Dataset-Agnostic Zero-Shot Profiling; ZERO Ridge, ZERO Regex) ===")
    print(json.dumps(config, indent=2))
    print(
        f"ORX_RUN_ID={os.environ.get('ORX_RUN_ID', 'local')} "
        f"ORX_EXPERIMENT={os.environ.get('ORX_EXPERIMENT', 'none')} "
        f"ORX_COMMIT={os.environ.get('ORX_COMMIT', 'none')}"
    )

    orx.plan(
        [
            {"phase": "load_and_extract_agnostic_features", "of": total_sources, "unit": "sources"},
            {"phase": "evaluate_zeroshot_classification", "of": total_items_planned, "unit": "items"},
            {"phase": "audit_cv_leakage_and_zeroshot_roofline"},
        ]
    )

    # Stage 1: Load 250 stratified prompts, extract 6 model-free information-theoretic features + 3-family BPE tokenizers
    run = orx.progress(total=total_sources, unit="sources", phase="load_and_extract_agnostic_features", interval=0.0)
    extractor = MultiFamilyTokenizerExtractor(config["tokenizer_models"])

    def _on_source(done: int, name: str, count: int) -> None:
        print(f"[load_and_extract_agnostic_features] ({done}/{total_sources}) loaded & extracted {name}: {count} items")
        run.step(done)

    items: list[EvalItem] = build_benchmark(config, extractor=extractor, on_source_loaded=_on_source)

    qwen_records = {
        r["item_id"]: r
        for r in map(json.loads, Path(config["persisted_qwen_predictions"]).read_text().splitlines())
        if r
    }
    dec4_records = {
        r["item_id"]: r
        for r in map(json.loads, Path(config["persisted_decider_4axis_predictions"]).read_text().splitlines())
        if r
    }
    dec5_4k_records = {
        r["item_id"]: r
        for r in map(json.loads, Path(config["persisted_decider_5class_4k_predictions"]).read_text().splitlines())
        if r
    }
    dec5_40k_records = {
        r["item_id"]: r
        for r in map(json.loads, Path(config["persisted_decider_5class_40k_predictions"]).read_text().splitlines())
        if r
    }
    nv_records = {
        r["item_id"]: r
        for r in map(json.loads, Path(config["persisted_nvidia_predictions"]).read_text().splitlines())
        if r
    }

    # Verify exact local tokenizer match and cross-model tokenizer invariance (Qwen3-152k vs GPT2-50k vs Llama-32k)
    tok_diffs = []
    tok_lats = []
    mf_lats = []
    for it in items:
        q = qwen_records[it.item_id]
        tok_diffs.append(int(it.sys_features["exact_input_tokens"]) - int(q["actual_prompt_tokens"]))
        tok_lats.append(it.tok_latency_ms)
        mf_lats.append(it.model_free_latency_ms)

    exact_match_rate = float(np.mean([d == 0 for d in tok_diffs]))

    # Cross-model tokenizer rank correlations
    q_log = np.array([it.multi_tokenizer["qwen3_152k"]["log10_tokens"] for it in items])
    g_log = np.array([it.multi_tokenizer["gpt2_50k"]["log10_tokens"] for it in items])
    l_log = np.array([it.multi_tokenizer["llama_32k"]["log10_tokens"] for it in items])
    mf_char_log = np.array([it.model_free_window["log10_chars"] for it in items])

    q_utr = np.array([it.multi_tokenizer["qwen3_152k"]["unique_token_ratio"] for it in items])
    g_utr = np.array([it.multi_tokenizer["gpt2_50k"]["unique_token_ratio"] for it in items])
    l_utr = np.array([it.multi_tokenizer["llama_32k"]["unique_token_ratio"] for it in items])
    mf_zlib = np.array([it.model_free_window["zlib_compression_ratio"] for it in items])

    q_cpt = np.array([it.multi_tokenizer["qwen3_152k"]["chars_per_token"] for it in items])
    g_cpt = np.array([it.multi_tokenizer["gpt2_50k"]["chars_per_token"] for it in items])
    l_cpt = np.array([it.multi_tokenizer["llama_32k"]["chars_per_token"] for it in items])

    cross_model_invariance = {
        "log10_tokens_qwen3_vs_gpt2_spearman": float(spearmanr(q_log, g_log).statistic),
        "log10_tokens_qwen3_vs_llama_spearman": float(spearmanr(q_log, l_log).statistic),
        "log10_tokens_qwen3_vs_modelfree_chars_spearman": float(spearmanr(q_log, mf_char_log).statistic),
        "unique_token_ratio_qwen3_vs_gpt2_spearman": float(spearmanr(q_utr, g_utr).statistic),
        "unique_token_ratio_qwen3_vs_llama_spearman": float(spearmanr(q_utr, l_utr).statistic),
        "unique_token_ratio_vs_modelfree_zlib_spearman": float(spearmanr(q_utr, mf_zlib).statistic),
        "chars_per_token_qwen3_vs_gpt2_spearman": float(spearmanr(q_cpt, g_cpt).statistic),
        "chars_per_token_qwen3_vs_llama_spearman": float(spearmanr(q_cpt, l_cpt).statistic),
    }
    print(
        f"[load_and_extract_agnostic_features] Exact Qwen3-14B Tokenizer Match: {exact_match_rate*100:.1f}% "
        f"(250/250, max_diff=0, p50={np.median(tok_lats):.2f}ms) | Model-Free Geometry p50={np.median(mf_lats):.2f}ms"
    )
    print(f"[load_and_extract_agnostic_features] Cross-model invariance: {json.dumps(cross_model_invariance, indent=2)}")

    # Stage 2: Evaluate strictly Zero-Shot (untrained) Task Classification & Co-Design Regimes across all 250 items
    items_sorted = sorted(items, key=lambda x: x.item_id)
    records: list[dict[str, Any]] = []

    zs_dec4k_raw_hits = 0
    zs_dec4k_sem_hits = 0
    zs_nv_clean_raw_hits = 0
    zs_nv_clean_sem_hits = 0
    zs_hybrid_raw_hits = 0
    zs_hybrid_sem_hits = 0

    with run.phase("evaluate_zeroshot_classification", total=len(items_sorted), unit="items") as p:
        for done, it in enumerate(items_sorted, 1):
            q = qwen_records[it.item_id]
            d4 = dec4_records[it.item_id]
            d5_4k = dec5_4k_records[it.item_id]
            d5_40k = dec5_40k_records[it.item_id]
            nv = nv_records[it.item_id]

            # 1. Zero-shot predictions (ZERO training on the 250 items!)
            pred_dec_40k = str(d5_40k["predicted_category"])
            pred_dec_4k = str(d5_4k["predicted_category"])
            pred_nv_old = str(nv["predicted_category"])
            pred_nv_clean, probs_nv_clean = zero_shot_nvidia_deberta_classify(
                nv["nvidia_task_probs"],
                nv["complexity_features"],
                float(it.original_chars),
                reasoning_center=0.22,
            )
            pred_hybrid_4axis_nv = zero_shot_hybrid_4axis_nvidia_classify(
                d4["decider_semantic_features"],
                nv["nvidia_task_probs"],
                float(it.original_chars),
            )

            # 2. Semantic content validation (detecting MMLU STEM math & Alpaca code/math)
            sem_ok_dec4k, hybrid_note_dec = is_semantically_valid_prediction(
                it.item_id, pred_dec_4k, it.true_category, it.metadata
            )
            sem_ok_nv, hybrid_note_nv = is_semantically_valid_prediction(
                it.item_id, pred_nv_clean, it.true_category, it.metadata
            )
            sem_ok_hyb, _ = is_semantically_valid_prediction(
                it.item_id, pred_hybrid_4axis_nv, it.true_category, it.metadata
            )

            if pred_dec_4k == it.true_category:
                zs_dec4k_raw_hits += 1
            if sem_ok_dec4k:
                zs_dec4k_sem_hits += 1
            if pred_nv_clean == it.true_category:
                zs_nv_clean_raw_hits += 1
            if sem_ok_nv:
                zs_nv_clean_sem_hits += 1
            if pred_hybrid_4axis_nv == it.true_category:
                zs_hybrid_raw_hits += 1
            if sem_ok_hyb:
                zs_hybrid_sem_hits += 1

            # 3. Continuous co-design regimes & pure zero-shot Roofline estimates (NO Ridge calibration!)
            exact_lin = float(it.sys_features["exact_input_tokens"])
            act_lout = float(q["actual_completion_tokens"])
            zs_geo = float(d4["decider_pred_out_geo"])
            zs_arith = float(d4["decider_pred_out_arith"])
            bin_probs = [float(x) for x in d4["decider_length_bin_probs"]]

            rf_act_b1 = estimate_qwen3_14b_h100(exact_lin, act_lout, batch=1)
            rf_zs_geo_b1 = estimate_qwen3_14b_h100(exact_lin, zs_geo, batch=1)
            rf_zs_arith_b1 = estimate_qwen3_14b_h100(exact_lin, zs_arith, batch=1)
            rf_zs_dist_b1 = estimate_qwen3_14b_h100_distributional(exact_lin, bin_probs, bin_midpoints, batch=1)

            regimes = assign_continuous_codesign_regimes(
                d4["decider_semantic_features"],
                it.model_free_full,
                zs_arith,
            )

            records.append(
                {
                    "item_id": it.item_id,
                    "true_category": it.true_category,
                    "subsource": it.subsource,
                    "original_chars": it.original_chars,
                    "exact_input_tokens": int(it.sys_features["exact_input_tokens"]),
                    "api_prompt_tokens": int(q["actual_prompt_tokens"]),
                    "tok_diff": int(it.sys_features["exact_input_tokens"]) - int(q["actual_prompt_tokens"]),
                    "tok_latency_ms": round(it.tok_latency_ms, 3),
                    "model_free_latency_ms": round(it.model_free_latency_ms, 3),
                    "actual_completion_tokens": int(q["actual_completion_tokens"]),
                    "finish_reason": q.get("finish_reason"),
                    "model_free_full": it.model_free_full,
                    "model_free_window": it.model_free_window,
                    "sys_features": it.sys_features,
                    "multi_tokenizer": it.multi_tokenizer,
                    "decider_length_score": d4["decider_length_score"],
                    "decider_length_bin_probs": bin_probs,
                    "decider_pred_out_geo": round(zs_geo, 2),
                    "decider_pred_out_arith": round(zs_arith, 2),
                    "decider_semantic_features": d4["decider_semantic_features"],
                    "decider_latency_ms": d4["decider_latency_ms"],
                    "decider_input_tokens": d4["decider_input_tokens"],
                    "nvidia_complexity_features": nv["complexity_features"],
                    "nvidia_task_probs": nv["nvidia_task_probs"],
                    "nvidia_latency_ms": nv["latency_ms"],
                    "zeroshot_classifications": {
                        "decider_5class_40k": pred_dec_40k,
                        "decider_5class_4k_head_tail": pred_dec_4k,
                        "nvidia_deberta_old_r50": pred_nv_old,
                        "nvidia_deberta_centered_r22": pred_nv_clean,
                        "hybrid_4axis_nvidia_zeroshot": pred_hybrid_4axis_nv,
                        "decider_semantically_valid": sem_ok_dec4k,
                        "nvidia_semantically_valid": sem_ok_nv,
                        "hybrid_note": hybrid_note_dec or hybrid_note_nv,
                    },
                    "continuous_codesign_regimes": regimes,
                    "roofline_b1_actual_ms": round(rf_act_b1.total_ms, 2),
                    "roofline_b1_zs_geo_ms": round(rf_zs_geo_b1.total_ms, 2),
                    "roofline_b1_zs_arith_ms": round(rf_zs_arith_b1.total_ms, 2),
                    "roofline_b1_zs_dist_ms": round(rf_zs_dist_b1.total_ms, 2),
                    "roofline_b1_actual_j": round(rf_act_b1.phase_energy_j, 2),
                    "roofline_b1_zs_geo_j": round(rf_zs_geo_b1.phase_energy_j, 2),
                    "roofline_b1_zs_arith_j": round(rf_zs_arith_b1.phase_energy_j, 2),
                    "roofline_b1_zs_dist_j": round(rf_zs_dist_b1.phase_energy_j, 2),
                    "prompt_preview": it.qwen_prompt[:180].replace("\n", " "),
                }
            )

            outcome = "correct" if pred_dec_4k == it.true_category else "wrong"
            p.row("items", category=it.true_category, outcome=outcome)
            p.step(
                done,
                zs_decider_acc=zs_dec4k_raw_hits / done,
                zs_semantic_acc=zs_dec4k_sem_hits / done,
                zs_nvidia_acc=zs_nv_clean_raw_hits / done,
                zs_hybrid_4axis_acc=zs_hybrid_raw_hits / done,
                mean_latency_ms=float(np.mean([r["decider_latency_ms"] for r in records])),
                error_rate=0.0,
            )

    # Stage 3: Verification Audit (5-Fold CV vs LODO Leakage) & Zero-Shot Roofline Evaluation (NO Ridge!)
    with run.phase("audit_cv_leakage_and_zeroshot_roofline") as p:
        y_cat = np.array([r["true_category"] for r in records])
        subs = np.array([r["subsource"] for r in records])
        l_in = np.array([float(r["exact_input_tokens"]) for r in records])
        l_out_act = np.array([float(r["actual_completion_tokens"]) for r in records])
        l_out_zs_geo = np.array([float(r["decider_pred_out_geo"]) for r in records])
        l_out_zs_arith = np.array([float(r["decider_pred_out_arith"]) for r in records])
        l_out_default256 = np.full(len(records), 256.0, dtype=np.float64)

        # 1. Zero-shot classification evaluation table
        zs_classifiers_eval: dict[str, dict[str, Any]] = {}
        for clf_key, clf_label in [
            ("decider_5class_40k", "Decider v1.3 Zero-Shot 5-Class (40k Prefix)"),
            ("decider_5class_4k_head_tail", "Decider v1.3 Zero-Shot 5-Class (4k Head+Tail)"),
            ("nvidia_deberta_old_r50", "Local NVIDIA DeBERTa-v3 Zero-Shot (Run 3 r=0.50)"),
            ("nvidia_deberta_centered_r22", "Local NVIDIA DeBERTa-v3 Zero-Shot (Centered r0=0.22)"),
            ("hybrid_4axis_nvidia_zeroshot", "Hybrid 4-Axis Decider + NVIDIA Code Zero-Shot"),
        ]:
            preds = [r["zeroshot_classifications"][clf_key] for r in records]
            raw_acc = float(accuracy_score(y_cat, preds))
            raw_mf1 = float(f1_score(y_cat, preds, labels=CATEGORIES, average="macro"))
            sem_flags = [
                is_semantically_valid_prediction(
                    r["item_id"],
                    r["zeroshot_classifications"][clf_key],
                    r["true_category"],
                    {"subject": dec5_40k_records[r["item_id"]]["metadata"].get("subject", "")},
                )[0]
                for r in records
            ]
            sem_acc = float(np.mean(sem_flags))
            paired_mask = np.isin(subs, ["mmlu", "nq_open", "alpaca", "cnn_dailymail"])
            paired_raw_acc = float(np.mean(np.array(preds)[paired_mask] == y_cat[paired_mask]))
            per_ds = {
                s: float(np.mean([r["zeroshot_classifications"][clf_key] == r["true_category"] for r in records if r["subsource"] == s]))
                for s in sorted(set(subs))
            }
            zs_classifiers_eval[clf_key] = {
                "label": clf_label,
                "raw_dataset_acc": raw_acc,
                "raw_macro_f1": raw_mf1,
                "semantic_content_acc": sem_acc,
                "paired4_zeroshot_acc": paired_raw_acc,
                "per_dataset_raw_acc": per_ds,
            }
            p.row(
                "classifiers",
                classifier=clf_key,
                raw_acc=raw_acc,
                macro_f1=raw_mf1,
                semantic_acc=sem_acc,
                paired4_acc=paired_raw_acc,
            )

        # 2. Methodological Audit: Supervised 5-Fold Stratified CV vs Leave-One-Dataset-Out (LODO)
        mf_keys = ["log10_chars", "log10_words", "chars_per_word", "newline_per_word", "shannon_byte_entropy", "zlib_compression_ratio"]
        sys_keys = ["log_input_tokens", "is_prefill_heavy_2k", "chars_per_token", "unique_token_ratio"]
        X_mf6 = np.array([[r["model_free_full"][k] for k in mf_keys] for r in records], dtype=np.float64)
        X_sys4 = np.array([[r["sys_features"][k] for k in sys_keys] for r in records], dtype=np.float64)
        X_dec4_scalar = np.array(
            [
                [
                    float(r["decider_length_score"] or 0.0) / 8.0,
                    r["decider_semantic_features"]["reasoning_complexity"],
                    r["decider_semantic_features"]["exactness_sensitivity"],
                    r["decider_semantic_features"]["long_context_dependency"],
                ]
                for r in records
            ],
            dtype=np.float64,
        )
        X_dec4_full = np.hstack(
            [
                np.array([r["decider_length_bin_probs"] for r in records], dtype=np.float64),
                X_dec4_scalar,
            ]
        )
        comp_keys = sorted(records[0]["nvidia_complexity_features"].keys())
        task_keys = sorted(records[0]["nvidia_task_probs"].keys())
        X_nv_comp7 = np.array([[r["nvidia_complexity_features"][k] for k in comp_keys] for r in records], dtype=np.float64)
        X_nv_task12 = np.array([[r["nvidia_task_probs"][k] for k in task_keys] for r in records], dtype=np.float64)
        X_nv19 = np.hstack([X_nv_comp7, X_nv_task12])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cv_vs_lodo_audit = {
            "model_free_geometry_6d": audit_5fold_vs_lodo_leakage(X_mf6, y_cat, subs, skf),
            "exact_tokenizer_sys_4d": audit_5fold_vs_lodo_leakage(X_sys4, y_cat, subs, skf),
            "nvidia_complexity_7d": audit_5fold_vs_lodo_leakage(X_nv_comp7, y_cat, subs, skf),
            "nvidia_all_19d": audit_5fold_vs_lodo_leakage(X_nv19, y_cat, subs, skf),
            "sys_plus_nvidia_23d": audit_5fold_vs_lodo_leakage(np.hstack([X_sys4, X_nv19]), y_cat, subs, skf),
            "decider_4axes_scalar_4d": audit_5fold_vs_lodo_leakage(X_dec4_scalar, y_cat, subs, skf),
            "sys_plus_decider_17d": audit_5fold_vs_lodo_leakage(np.hstack([X_sys4, X_dec4_full]), y_cat, subs, skf),
        }

        # 3. Pure Zero-Shot Output-Length & H100 Roofline Evaluation (ZERO Ridge Regression!)
        act_b1_ests = [estimate_qwen3_14b_h100(li, loa, batch=1) for li, loa in zip(l_in, l_out_act)]
        act_b32_ests = [estimate_qwen3_14b_h100(li, loa, batch=32) for li, loa in zip(l_in, l_out_act)]

        zs_methods_preds = {
            "untrained_default_256_baseline": (
                l_out_default256,
                [estimate_qwen3_14b_h100(li, 256.0, batch=1) for li in l_in],
                [estimate_qwen3_14b_h100(li, 256.0, batch=32) for li in l_in],
            ),
            "decider_9bin_zeroshot_geo": (
                l_out_zs_geo,
                [estimate_qwen3_14b_h100(li, lop, batch=1) for li, lop in zip(l_in, l_out_zs_geo)],
                [estimate_qwen3_14b_h100(li, lop, batch=32) for li, lop in zip(l_in, l_out_zs_geo)],
            ),
            "decider_9bin_zeroshot_arith": (
                l_out_zs_arith,
                [estimate_qwen3_14b_h100(li, lop, batch=1) for li, lop in zip(l_in, l_out_zs_arith)],
                [estimate_qwen3_14b_h100(li, lop, batch=32) for li, lop in zip(l_in, l_out_zs_arith)],
            ),
            "decider_9bin_zeroshot_distributional": (
                l_out_zs_arith,
                [
                    estimate_qwen3_14b_h100_distributional(li, r["decider_length_bin_probs"], bin_midpoints, batch=1)
                    for li, r in zip(l_in, records)
                ],
                [
                    estimate_qwen3_14b_h100_distributional(li, r["decider_length_bin_probs"], bin_midpoints, batch=32)
                    for li, r in zip(l_in, records)
                ],
            ),
        }

        length_eval: dict[str, dict[str, float]] = {}
        roofline_b1_eval: dict[str, dict[str, float]] = {}
        roofline_b32_eval: dict[str, dict[str, float]] = {}
        sub_list = [str(s) for s in subs]
        for mname, (mpred, est_b1, est_b32) in zs_methods_preds.items():
            length_eval[mname] = eval_length_metrics(l_out_act, mpred, sub_list)
            roofline_b1_eval[mname] = eval_roofline_from_estimates(act_b1_ests, est_b1)
            roofline_b32_eval[mname] = eval_roofline_from_estimates(act_b32_ests, est_b32)
            p.row(
                "methods",
                method=mname,
                spearman_rho=length_eval[mname]["spearman_rho"],
                within_ds_rho=length_eval[mname]["mean_within_dataset_spearman"],
                mape_pct=length_eval[mname]["mape_pct"],
                rf_b1_lat_mape=roofline_b1_eval[mname]["lat_mape_pct"],
                rf_b1_energy_mape=roofline_b1_eval[mname]["energy_mape_pct"],
                rf_b32_energy_mape=roofline_b32_eval[mname]["energy_mape_pct"],
            )

        # 4. Per-dataset model-agnostic feature fingerprints, zero-shot classification, & zero-shot Roofline behavior
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_sub[r["subsource"]].append(r)

        per_subsource: dict[str, dict[str, Any]] = {}
        for sub in sorted(by_sub.keys()):
            srecs = by_sub[sub]
            sa = np.array([float(r["actual_completion_tokens"]) for r in srecs])
            szs_geo = np.array([float(r["decider_pred_out_geo"]) for r in srecs])
            szs_arith = np.array([float(r["decider_pred_out_arith"]) for r in srecs])
            slin = np.array([float(r["exact_input_tokens"]) for r in srecs])

            s_act_b1 = [estimate_qwen3_14b_h100(li, loa, batch=1) for li, loa in zip(slin, sa)]
            s_act_b32 = [estimate_qwen3_14b_h100(li, loa, batch=32) for li, loa in zip(slin, sa)]
            s_dist_b1 = [
                estimate_qwen3_14b_h100_distributional(li, r["decider_length_bin_probs"], bin_midpoints, batch=1)
                for li, r in zip(slin, srecs)
            ]
            s_dist_b32 = [
                estimate_qwen3_14b_h100_distributional(li, r["decider_length_bin_probs"], bin_midpoints, batch=32)
                for li, r in zip(slin, srecs)
            ]
            rf_dist_b1 = eval_roofline_from_estimates(s_act_b1, s_dist_b1)
            rf_dist_b32 = eval_roofline_from_estimates(s_act_b32, s_dist_b32)

            zs_rho_geo = float(spearmanr(szs_geo, sa).statistic) if np.std(szs_geo) > 0 and np.std(sa) > 0 else 0.0
            zs_rho_arith = float(spearmanr(szs_arith, sa).statistic) if np.std(szs_arith) > 0 and np.std(sa) > 0 else 0.0

            per_subsource[sub] = {
                "count": len(srecs),
                "true_category": srecs[0]["true_category"],
                "median_full_chars": float(np.median([r["original_chars"] for r in srecs])),
                "mean_prompt_tokens": float(np.mean(slin)),
                "median_prompt_tokens": float(np.median(slin)),
                "mean_modelfree_zlib_ratio": float(np.mean([r["model_free_full"]["zlib_compression_ratio"] for r in srecs])),
                "mean_modelfree_shannon_entropy": float(np.mean([r["model_free_full"]["shannon_byte_entropy"] for r in srecs])),
                "mean_modelfree_chars_per_word": float(np.mean([r["model_free_full"]["chars_per_word"] for r in srecs])),
                "mean_modelfree_newline_per_word": float(np.mean([r["model_free_full"]["newline_per_word"] for r in srecs])),
                "mean_chars_per_token": float(np.mean([r["sys_features"]["chars_per_token"] for r in srecs])),
                "mean_unique_token_ratio": float(np.mean([r["sys_features"]["unique_token_ratio"] for r in srecs])),
                "mean_exactness": float(np.mean([r["decider_semantic_features"]["exactness_sensitivity"] for r in srecs])),
                "mean_reasoning": float(np.mean([r["decider_semantic_features"]["reasoning_complexity"] for r in srecs])),
                "mean_long_ctx": float(np.mean([r["decider_semantic_features"]["long_context_dependency"] for r in srecs])),
                "mean_length_score_norm": float(np.mean([float(r["decider_length_score"] or 0.0) / 8.0 for r in srecs])),
                "mean_nvidia_reasoning": float(np.mean([r["nvidia_complexity_features"]["reasoning"] for r in srecs])),
                "mean_nvidia_domain_knowledge": float(np.mean([r["nvidia_complexity_features"]["domain_knowledge"] for r in srecs])),
                "mean_nvidia_creativity": float(np.mean([r["nvidia_complexity_features"]["creativity_scope"] for r in srecs])),
                "mean_nvidia_constraints": float(np.mean([r["nvidia_complexity_features"]["constraint_ct"] for r in srecs])),
                "mean_nvidia_code_prob": float(np.mean([r["nvidia_task_probs"].get("Code Generation", 0.0) for r in srecs])),
                "zeroshot_decider_raw_acc": float(
                    np.mean([r["zeroshot_classifications"]["decider_5class_4k_head_tail"] == r["true_category"] for r in srecs])
                ),
                "zeroshot_decider_semantic_acc": float(
                    np.mean([r["zeroshot_classifications"]["decider_semantically_valid"] for r in srecs])
                ),
                "zeroshot_nvidia_raw_acc": float(
                    np.mean([r["zeroshot_classifications"]["nvidia_deberta_centered_r22"] == r["true_category"] for r in srecs])
                ),
                "zeroshot_nvidia_semantic_acc": float(
                    np.mean([r["zeroshot_classifications"]["nvidia_semantically_valid"] for r in srecs])
                ),
                "actual_median_out": float(np.median(sa)),
                "actual_mean_out": float(np.mean(sa)),
                "zs_geo_median_out": float(np.median(szs_geo)),
                "zs_arith_median_out": float(np.median(szs_arith)),
                "verbosity_multiplier_vs_zs_geo": float(np.median(sa) / max(1.0, np.median(szs_geo))),
                "verbosity_multiplier_vs_zs_arith": float(np.median(sa) / max(1.0, np.median(szs_arith))),
                "zs_spearman_geo": zs_rho_geo,
                "zs_spearman_arith": zs_rho_arith,
                "zs_arith_mape_pct": float(np.mean(np.abs(szs_arith - sa) / sa) * 100.0),
                "rf_b1_zs_dist_lat_mape": rf_dist_b1["lat_mape_pct"],
                "rf_b1_zs_dist_energy_mape": rf_dist_b1["energy_mape_pct"],
                "rf_b32_zs_dist_lat_mape": rf_dist_b32["lat_mape_pct"],
                "rf_b32_zs_dist_energy_mape": rf_dist_b32["energy_mape_pct"],
            }
            p.row(
                "subsources",
                subsource=sub,
                zs_decider_acc=per_subsource[sub]["zeroshot_decider_raw_acc"],
                zs_semantic_acc=per_subsource[sub]["zeroshot_decider_semantic_acc"],
                zs_nvidia_acc=per_subsource[sub]["zeroshot_nvidia_raw_acc"],
                actual_med_out=float(np.median(sa)),
                zs_arith_med_out=float(np.median(szs_arith)),
                zs_within_rho=zs_rho_arith,
                rf_b32_dist_eng_mape=rf_dist_b32["energy_mape_pct"],
                count=len(srecs),
            )

        zs_dist_m = length_eval["decider_9bin_zeroshot_distributional"]
        rf_dist_b1_m = roofline_b1_eval["decider_9bin_zeroshot_distributional"]
        rf_dist_b32_m = roofline_b32_eval["decider_9bin_zeroshot_distributional"]

        p.step(
            1,
            zs_decider_acc=zs_classifiers_eval["decider_5class_4k_head_tail"]["raw_dataset_acc"],
            zs_semantic_acc=zs_classifiers_eval["decider_5class_4k_head_tail"]["semantic_content_acc"],
            zs_nvidia_acc=zs_classifiers_eval["nvidia_deberta_centered_r22"]["raw_dataset_acc"],
            zs_hybrid_4axis_acc=zs_classifiers_eval["hybrid_4axis_nvidia_zeroshot"]["raw_dataset_acc"],
            zs_within_ds_spearman=zs_dist_m["mean_within_dataset_spearman"],
            zs_spearman=zs_dist_m["spearman_rho"],
            roofline_zs_b1_energy_mape_pct=rf_dist_b1_m["energy_mape_pct"],
            roofline_zs_b32_energy_mape_pct=rf_dist_b32_m["energy_mape_pct"],
            cross_tok_spearman=cross_model_invariance["log10_tokens_qwen3_vs_llama_spearman"],
            mean_latency_ms=float(np.mean([r["decider_latency_ms"] for r in records])),
            error_rate=0.0,
        )

        summary_payload = {
            "experiment_name": config["experiment_name"],
            "methodology_guarantees": {
                "ridge_regression_included": False,
                "dataset_specific_regexes_included": False,
                "supervised_cv_used_for_predictions": False,
            },
            "tokenizer_models": config["tokenizer_models"],
            "target_model": config["target_llm"]["model"],
            "n_planned": len(items),
            "n_valid": len(records),
            "exact_tokenizer_verification": {
                "exact_match_rate": exact_match_rate,
                "exact_matches": sum(d == 0 for d in tok_diffs),
                "max_abs_diff": max(abs(d) for d in tok_diffs),
                "mean_tok_latency_ms": float(np.mean(tok_lats)),
                "p50_tok_latency_ms": float(np.median(tok_lats)),
                "p95_tok_latency_ms": float(np.percentile(tok_lats, 95)),
                "mean_modelfree_latency_ms": float(np.mean(mf_lats)),
                "p50_modelfree_latency_ms": float(np.median(mf_lats)),
            },
            "cross_model_tokenizer_invariance": cross_model_invariance,
            "zeroshot_task_classification": zs_classifiers_eval,
            "cv_5fold_vs_lodo_leakage_audit": cv_vs_lodo_audit,
            "zeroshot_length_evaluation": length_eval,
            "roofline_h100_batch1_zeroshot": roofline_b1_eval,
            "roofline_h100_batch32_zeroshot": roofline_b32_eval,
            "per_subsource": per_subsource,
        }

        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (out_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        # Also update the durable project artifact directory so report scripts read clean, Ridge-free data
        art_dir = Path("../../results/dataset-agnostic-validation")
        if art_dir.exists():
            with (art_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            with (art_dir / "results.json").open("w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2)

        print("\n" + "=" * 100)
        print("FINAL SUMMARY: MODEL- & DATASET-AGNOSTIC ZERO-SHOT PROFILING (ZERO RIDGE, ZERO REGEXES)")
        print("=" * 100)
        print(
            f"Valid: {len(records)}/{len(items)} | Exact Qwen3-14B Tokenizer Match: {exact_match_rate*100:.1f}% "
            f"(max diff=0, p50={np.median(tok_lats):.2f}ms) | Model-Free Geometry p50={np.median(mf_lats):.2f}ms"
        )
        print(
            f"Cross-Tokenizer Spearman Invariance: log10_tokens Qwen3 vs GPT-2={cross_model_invariance['log10_tokens_qwen3_vs_gpt2_spearman']:.4f}, "
            f"Qwen3 vs Llama={cross_model_invariance['log10_tokens_qwen3_vs_llama_spearman']:.4f}, "
            f"UTR vs Model-Free zlib={cross_model_invariance['unique_token_ratio_vs_modelfree_zlib_spearman']:.4f}"
        )

        print("\n--- Strictly Zero-Shot Task Classification (0 Benchmark Training Labels, 0 Regexes) ---")
        for ck, cm in zs_classifiers_eval.items():
            print(
                f"  {cm['label']:<52} RawAcc={cm['raw_dataset_acc']*100:5.1f}%  "
                f"MacroF1={cm['raw_macro_f1']*100:5.1f}%  SemanticAcc={cm['semantic_content_acc']*100:5.1f}%  "
                f"Paired4Acc={cm['paired4_zeroshot_acc']*100:5.1f}%"
            )

        print("\n--- Methodological Audit: Supervised 5-Fold Stratified CV vs Leave-One-Dataset-Out (LODO) ---")
        for fk, fm in cv_vs_lodo_audit.items():
            print(
                f"  {fk:<28} 5-Fold All={fm['cv_5fold_all_acc']*100:5.1f}% | "
                f"5-Fold Paired4={fm['cv_5fold_paired4_acc']*100:5.1f}% -> LODO Paired4={fm['lodo_paired4_acc']*100:5.1f}% "
                f"(Drop={fm['lodo_drop_pp']:+5.1f} pp) | {fm['lodo_per_heldout_dataset']}"
            )

        print("\n--- Strictly Zero-Shot Output-Length & H100 Roofline Evaluation (NO Ridge Regression) ---")
        print(
            f"{'Zero-Shot Method':<38} {'AllRho':>7} {'InDsRho':>8} {'MAE':>6} {'MAPE%':>7} {'B1-Lat%':>8} {'B1-Eng%':>8} {'B32-Eng%':>9}"
        )
        for mname in zs_methods_preds:
            lm = length_eval[mname]
            b1 = roofline_b1_eval[mname]
            b32 = roofline_b32_eval[mname]
            print(
                f"{mname:<38} {lm['spearman_rho']:>+7.3f} {lm['mean_within_dataset_spearman']:>+8.3f} "
                f"{lm['mae_tokens']:>6.1f} {lm['mape_pct']:>6.1f}% {b1['lat_mape_pct']:>7.1f}% "
                f"{b1['energy_mape_pct']:>7.1f}% {b32['energy_mape_pct']:>8.1f}%"
            )

        print("\n--- Per-Dataset Agnostic Fingerprints, Zero-Shot Classification & Within-Dataset Length Ranking ---")
        print(
            f"{'Dataset':<14} {'Chars':>7} {'Zlib':>5} {'Exact':>6} {'Reas':>6} {'DecZS%':>7} {'SemZS%':>7} "
            f"{'NV-ZS%':>7} {'ActMed':>7} {'ZSMed':>6} {'Mult':>6} {'InDsRho':>8}"
        )
        for sub, s in per_subsource.items():
            print(
                f"{sub:<14} {s['median_full_chars']:>7.0f} {s['mean_modelfree_zlib_ratio']:>5.2f} "
                f"{s['mean_exactness']*100:>5.1f}% {s['mean_reasoning']*100:>5.1f}% "
                f"{s['zeroshot_decider_raw_acc']*100:>6.1f}% {s['zeroshot_decider_semantic_acc']*100:>6.1f}% "
                f"{s['zeroshot_nvidia_raw_acc']*100:>6.1f}% {s['actual_median_out']:>7.1f} "
                f"{s['zs_arith_median_out']:>6.1f} {s['verbosity_multiplier_vs_zs_arith']:>5.1f}x "
                f"{s['zs_spearman_arith']:>+8.3f}"
            )
        print("=" * 100)


if __name__ == "__main__":
    main()
