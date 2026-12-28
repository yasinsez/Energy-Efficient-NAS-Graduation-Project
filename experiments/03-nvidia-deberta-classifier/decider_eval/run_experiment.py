"""Run local NVIDIA DeBERTa-v3 workload feature representation + classification experiment."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from classifiers import build_classifier
from dataset_loader import EvalItem, build_benchmark


def format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    short = {
        "short_factual_qa": "FactualQA",
        "math_reasoning": "Math",
        "code_generation": "Code",
        "long_context": "LongCtx",
        "general_chat_summarization": "Chat/Sum",
    }
    names = [short.get(lbl, lbl[:10]) for lbl in labels]
    col_w = max(10, max(len(n) for n in names) + 2)
    corner = "True / Pred"
    header = f"{corner:<{col_w}}" + "".join(f"{n:>{col_w}}" for n in names) + f"{'Total':>{col_w}}"
    lines = [header, "-" * len(header)]
    for i, name in enumerate(names):
        row_sum = int(np.sum(cm[i]))
        vals = "".join(f"{int(cm[i, j]):>{col_w}}" for j in range(len(names)))
        lines.append(f"{name:<{col_w}}{vals}{row_sum:>{col_w}}")
    return "\n".join(lines)


def eval_feature_probe(
    X: np.ndarray,
    y: list[str],
    categories: list[str],
    seed: int,
) -> tuple[dict[str, float], list[str]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    preds = list(cross_val_predict(clf, X, y, cv=cv))
    return (
        {
            "accuracy": float(accuracy_score(y, preds)),
            "macro_f1": float(f1_score(y, preds, labels=categories, average="macro", zero_division=0)),
        },
        preds,
    )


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
            {"phase": "classify", "of": total_items_planned, "unit": "items"},
            {"phase": "summarize"},
        ]
    )

    # Stage 1: Load datasets + O(1) features
    run = orx.progress(total=total_sources, unit="sources", phase="load_data", interval=0.0)

    def _on_source(done: int, name: str, count: int) -> None:
        print(f"[load_data] ({done}/{total_sources}) loaded {name}: {count} items")
        run.step(done)

    items: list[EvalItem] = build_benchmark(config, on_source_loaded=_on_source)
    print(f"[load_data] Prepared {len(items)} total stratified items across {len(categories)} categories.")

    # Stage 2: Load local NVIDIA DeBERTa-v3 classifier & extract features per item
    clf_cfg = config["classifier"]
    print(f"[classify] Loading {clf_cfg['model']} locally...")
    classifier = build_classifier(clf_cfg)
    print(f"[classify] Loaded on device={classifier.device}")

    records: list[dict[str, Any]] = []
    y_true_running: list[str] = []
    y_pred_running: list[str] = []
    latencies: list[float] = []
    confs: list[float] = []
    n_correct = 0
    total_in_tokens = 0

    with run.phase("classify", total=len(items), unit="items") as p:
        for done, item in enumerate(items, 1):
            res = classifier.classify(item.prompt, est_input_tokens=item.o1_features["est_input_tokens"])
            if res.predicted_category == item.true_category:
                n_correct += 1
                outcome = "correct"
            else:
                outcome = "wrong"

            y_true_running.append(item.true_category)
            y_pred_running.append(res.predicted_category)
            latencies.append(res.latency_ms)
            confs.append(res.confidence)
            total_in_tokens += res.input_tokens

            records.append(
                {
                    "item_id": item.item_id,
                    "true_category": item.true_category,
                    "predicted_category": res.predicted_category,
                    "correct": outcome == "correct",
                    "outcome": outcome,
                    "subsource": item.subsource,
                    "original_chars": item.original_chars,
                    "prompt_chars": len(item.prompt),
                    "o1_features": item.o1_features,
                    "o1_latency_ms": round(item.o1_latency_ms, 4),
                    "nvidia_task_probs": res.nvidia_task_probs,
                    "nvidia_task_top1": res.nvidia_task_top1,
                    "nvidia_task_top2": res.nvidia_task_top2,
                    "complexity_features": res.complexity_features,
                    "metadata": item.metadata,
                    "probabilities": res.probabilities,
                    "confidence": res.confidence,
                    "latency_ms": round(res.latency_ms, 2),
                    "input_tokens": res.input_tokens,
                    "device": res.device,
                    "error": res.error,
                    "prompt_preview": item.prompt[:220].replace("\n", " "),
                }
            )

            acc_now = n_correct / done
            macro_f1_now = float(
                f1_score(
                    y_true_running,
                    y_pred_running,
                    labels=categories,
                    average="macro",
                    zero_division=0,
                )
            )
            mean_lat = float(np.mean(latencies))
            mean_conf = float(np.mean(confs))

            p.row("items", category=item.true_category, outcome=outcome)
            p.step(
                done,
                accuracy=acc_now,
                macro_f1=macro_f1_now,
                mean_latency_ms=mean_lat,
                mean_confidence=mean_conf,
                error_rate=0.0,
            )

            if done % 25 == 0 or done == len(items):
                print(
                    f"[classify] {done}/{len(items)} | zs_map_acc={acc_now:.4f} "
                    f"macro_f1={macro_f1_now:.4f} lat={mean_lat:.1f}ms"
                )

    # Stage 3: Summarize zero-shot mapping + 5-fold CV feature probes + continuous fingerprints
    with run.phase("summarize") as p:
        records.sort(key=lambda r: r["item_id"])
        y_true = [r["true_category"] for r in records]
        y_pred_zs = [r["predicted_category"] for r in records]

        zs_acc = float(sum(1 for r in records if r["correct"]) / len(records))
        prec_zs, rec_zs, f1_zs, sup_zs = precision_recall_fscore_support(
            y_true, y_pred_zs, labels=categories, zero_division=0
        )
        zs_macro_f1 = float(np.mean(f1_zs))

        # Build feature matrices for 5-fold CV probes
        o1_keys = [
            "log_input_tokens",
            "is_prefill_heavy_2k",
            "line_count_log",
            "code_syntax_score",
            "math_digit_ratio",
            "has_mcq_options",
            "structured_data_score",
        ]
        task12_keys = sorted(records[0]["nvidia_task_probs"].keys())
        comp_keys = [
            "creativity_scope",
            "reasoning",
            "contextual_knowledge",
            "domain_knowledge",
            "constraint_ct",
            "number_of_few_shots",
            "prompt_complexity_score",
        ]
        X_o1 = np.array([[r["o1_features"][k] for k in o1_keys] for r in records], dtype=np.float64)
        X_t12 = np.array([[r["nvidia_task_probs"][k] for k in task12_keys] for r in records], dtype=np.float64)
        X_comp = np.array([[r["complexity_features"][k] for k in comp_keys] for r in records], dtype=np.float64)
        X_nv_all = np.hstack([X_t12, X_comp])
        X_hybrid = np.hstack([X_o1, X_nv_all])

        probe_o1, _ = eval_feature_probe(X_o1, y_true, categories, seed)
        probe_comp, _ = eval_feature_probe(X_comp, y_true, categories, seed)
        probe_t12, _ = eval_feature_probe(X_t12, y_true, categories, seed)
        probe_nv_all, _ = eval_feature_probe(X_nv_all, y_true, categories, seed)
        probe_hybrid, y_pred_hybrid = eval_feature_probe(X_hybrid, y_true, categories, seed)

        probes = {
            "o1_system_only": probe_o1,
            "nvidia_complexity_7dim": probe_comp,
            "nvidia_task12_only": probe_t12,
            "nvidia_all_19dim": probe_nv_all,
            "hybrid_o1_plus_nvidia": probe_hybrid,
        }

        mean_lat = float(np.mean(latencies))
        p50_lat = float(np.percentile(latencies, 50))
        p95_lat = float(np.percentile(latencies, 95))
        mean_o1_lat = float(np.mean([r["o1_latency_ms"] for r in records]))
        mean_conf = float(np.mean(confs))

        # Per-category summary (using hybrid CV predictions for feature separability + zero-shot accuracy)
        prec_h, rec_h, f1_h, sup_h = precision_recall_fscore_support(
            y_true, y_pred_hybrid, labels=categories, zero_division=0
        )
        per_category_summary: dict[str, dict[str, Any]] = {}
        for i, cat in enumerate(categories):
            cat_recs = [r for r in records if r["true_category"] == cat]
            cat_zs_acc = float(sum(1 for r in cat_recs if r["correct"]) / max(1, len(cat_recs)))
            per_category_summary[cat] = {
                "zero_shot_acc": cat_zs_acc,
                "zero_shot_f1": float(f1_zs[i]),
                "hybrid_cv_precision": float(prec_h[i]),
                "hybrid_cv_recall": float(rec_h[i]),
                "hybrid_cv_f1": float(f1_h[i]),
                "support": int(sup_h[i]),
                "mean_complexity": {
                    k: float(np.mean([r["complexity_features"][k] for r in cat_recs])) for k in comp_keys
                },
                "mean_task_probs": {
                    k: float(np.mean([r["nvidia_task_probs"][k] for r in cat_recs])) for k in task12_keys
                },
            }
            p.row(
                "categories",
                category=cat,
                f1=float(f1_zs[i]),
                precision=float(prec_zs[i]),
                recall=float(rec_zs[i]),
                accuracy=cat_zs_acc,
                support=int(sup_zs[i]),
                mean_conf=float(np.mean([r["confidence"] for r in cat_recs])),
            )

        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_sub[r["subsource"]].append(r)
        per_subsource_summary: dict[str, dict[str, Any]] = {}
        for sub in sorted(by_sub.keys()):
            srecs = by_sub[sub]
            s_zs_acc = float(sum(1 for r in srecs if r["correct"]) / len(srecs))
            s_mconf = float(np.mean([r["confidence"] for r in srecs]))
            s_lats = [r["latency_ms"] for r in srecs]
            expected_cat = srecs[0]["true_category"]
            mean_comp = {k: float(np.mean([r["complexity_features"][k] for r in srecs])) for k in comp_keys}
            mean_t12 = {k: float(np.mean([r["nvidia_task_probs"][k] for r in srecs])) for k in task12_keys}
            top3_tasks = sorted(mean_t12.items(), key=lambda kv: -kv[1])[:3]
            per_subsource_summary[sub] = {
                "expected_category": expected_cat,
                "count": len(srecs),
                "zero_shot_acc": s_zs_acc,
                "mean_conf": s_mconf,
                "mean_latency_ms": float(np.mean(s_lats)),
                "median_input_tokens": float(np.median([r["o1_features"]["est_input_tokens"] for r in srecs])),
                "mean_complexity": mean_comp,
                "mean_task_probs": mean_t12,
                "top3_nvidia_tasks": top3_tasks,
            }
            p.row(
                "subsources",
                subsource=sub,
                expected_category=expected_cat,
                accuracy=s_zs_acc,
                count=len(srecs),
                mean_conf=s_mconf,
            )

        # Report zero-shot accuracy as headline (consistent with baseline & sibling 1), plus CV metrics
        p.step(
            1,
            accuracy=zs_acc,
            macro_f1=zs_macro_f1,
            weighted_f1=float(f1_score(y_true, y_pred_zs, labels=categories, average="weighted", zero_division=0)),
            mean_latency_ms=mean_lat,
            p95_latency_ms=p95_lat,
            mean_confidence=mean_conf,
            error_rate=0.0,
        )

        cm_zs = confusion_matrix(y_true, y_pred_zs, labels=categories)
        cm_hyb = confusion_matrix(y_true, y_pred_hybrid, labels=categories)

        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary_payload = {
            "experiment_name": config["experiment_name"],
            "model": clf_cfg["model"],
            "device": str(classifier.device),
            "n_total": len(records),
            "n_correct_zero_shot": sum(1 for r in records if r["correct"]),
            "n_errors": 0,
            "metrics": {
                "zero_shot_accuracy": zs_acc,
                "zero_shot_macro_f1": zs_macro_f1,
                "hybrid_cv_accuracy": probe_hybrid["accuracy"],
                "hybrid_cv_macro_f1": probe_hybrid["macro_f1"],
                "mean_latency_ms": mean_lat,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
                "mean_o1_latency_ms": mean_o1_lat,
                "mean_confidence": mean_conf,
                "error_rate": 0.0,
                "total_input_tokens": total_in_tokens,
                "total_cost_usd": 0.0,
            },
            "feature_probes_5fold_cv": probes,
            "categories": categories,
            "per_category": per_category_summary,
            "per_subsource": per_subsource_summary,
            "confusion_matrix_zero_shot": cm_zs.tolist(),
            "confusion_matrix_hybrid_cv": cm_hyb.tolist(),
        }
        with (out_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        print("\n" + "=" * 84)
        print("FINAL EVALUATION SUMMARY (NVIDIA DeBERTa-v3 LOCAL + O(1) LENGTH)")
        print("=" * 84)
        print(f"Model           : {clf_cfg['model']} (local device={classifier.device})")
        print(f"Total items     : {len(records)} (0 API calls, $0.00 cost)")
        print(f"Zero-Shot Map   : Acc={zs_acc*100:.2f}% | Macro F1={zs_macro_f1*100:.2f}%")
        print(f"Hybrid 5-FoldCV : Acc={probe_hybrid['accuracy']*100:.2f}% | Macro F1={probe_hybrid['macro_f1']*100:.2f}%")
        print(f"Local Latency   : mean={mean_lat:.1f}ms | p50={p50_lat:.1f}ms | p95={p95_lat:.1f}ms (O(1) feats: {mean_o1_lat:.3f}ms)")

        print("\n--- Continuous Feature Representation Probes (5-Fold CV Logistic Regression) ---")
        for pname, pm in probes.items():
            print(f"  {pname:<26} Acc={pm['accuracy']*100:6.2f}%  MacroF1={pm['macro_f1']*100:6.2f}%")

        print("\n--- Per-Dataset Mean NVIDIA Continuous Complexity & Task Fingerprint ---")
        print(
            f"{'Dataset':<14} {'MedTok':>7} {'Comp%':>6} {'Reas%':>6} {'Crea%':>6} "
            f"{'Dom%':>6} {'Cnst%':>6} {'Lat':>6}  Top-2 NVIDIA Task Mixture"
        )
        for sub, s in per_subsource_summary.items():
            mc = s["mean_complexity"]
            top2 = ", ".join(f"{k}:{v*100:.0f}%" for k, v in s["top3_nvidia_tasks"][:2])
            print(
                f"{sub:<14} {s['median_input_tokens']:>7.0f} "
                f"{mc['prompt_complexity_score']*100:>5.1f}% {mc['reasoning']*100:>5.1f}% "
                f"{mc['creativity_scope']*100:>5.1f}% {mc['domain_knowledge']*100:>5.1f}% "
                f"{mc['constraint_ct']*100:>5.1f}% {s['mean_latency_ms']:>5.1f}  {top2}"
            )

        print("\n--- Confusion Matrix (Hybrid O(1)+NVIDIA 5-Fold CV) ---")
        print(format_confusion_matrix(cm_hyb, categories))

        spotlight_ids = [
            "longbench_v2_368",
            "longbench_v2_57",
            "longbench_v2_215",
            "alpaca_18167",
            "mmlu_1186",
            "gsm8k_0",
        ]
        by_id = {r["item_id"]: r for r in records}
        print("\n--- Spotlight NVIDIA Continuous Profiles on Representative & Hybrid Prompts ---")
        for sid in spotlight_ids:
            if sid in by_id:
                r = by_id[sid]
                cf = r["complexity_features"]
                top_mix = sorted(r["nvidia_task_probs"].items(), key=lambda kv: -kv[1])[:3]
                mix_s = ", ".join(f"{k}:{v*100:.1f}%" for k, v in top_mix)
                print(
                    f"  [{sid}] {r['subsource']} (~{int(r['o1_features']['est_input_tokens'])} tok) | "
                    f"comp={cf['prompt_complexity_score']*100:.0f}% reas={cf['reasoning']*100:.0f}% "
                    f"crea={cf['creativity_scope']*100:.0f}% dom={cf['domain_knowledge']*100:.0f}% cnst={cf['constraint_ct']*100:.0f}%"
                )
                print(f"      NVIDIA task mixture: {mix_s}")
        print("=" * 84)


if __name__ == "__main__":
    main()
