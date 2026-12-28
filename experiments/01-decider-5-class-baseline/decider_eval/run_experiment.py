"""Run the 5-class prompt workload classification experiment."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from classifiers import ClassificationResult, build_classifier
from dataset_loader import EvalItem, build_benchmark


def compute_ece(top_probs: list[float], correct_flags: list[int], n_bins: int = 10) -> float:
    if not top_probs:
        return float("nan")
    probs = np.asarray(top_probs, dtype=np.float64)
    corr = np.asarray(correct_flags, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(corr[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def compute_multiclass_brier(
    records: list[dict[str, Any]],
    categories: list[str],
) -> float:
    valid = [r for r in records if r["error"] is None and r["probabilities"]]
    if not valid:
        return float("nan")
    total = 0.0
    for r in valid:
        probs = r["probabilities"]
        true_cat = r["true_category"]
        sq = 0.0
        for c in categories:
            y = 1.0 if c == true_cat else 0.0
            p = float(probs.get(c, 0.0))
            sq += (p - y) ** 2
        total += sq
    return float(total / len(valid))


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


def main() -> None:
    cfg_path = SCRIPT_DIR / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    categories: list[str] = list(config["categories"])
    sources_cfg = config["dataset"]["sources"]
    total_sources = sum(len(v) for v in sources_cfg.values())
    total_items_planned = sum(int(s["count"]) for v in sources_cfg.values() for s in v)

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

    # Stage 1: Load and sample public datasets
    run = orx.progress(total=total_sources, unit="sources", phase="load_data", interval=0.0)

    def _on_source(done: int, name: str, count: int) -> None:
        print(f"[load_data] ({done}/{total_sources}) loaded {name}: {count} items")
        run.step(done)

    items: list[EvalItem] = build_benchmark(config, on_source_loaded=_on_source)
    print(f"[load_data] Prepared {len(items)} total stratified items across {len(categories)} categories.")

    # Stage 2: Classify every item
    clf_cfg = config["classifier"]
    classifier = build_classifier(clf_cfg)
    concurrency = max(1, int(clf_cfg.get("concurrency", 3)))

    records: list[dict[str, Any]] = []
    y_true_running: list[str] = []
    y_pred_running: list[str] = []
    latencies: list[float] = []
    confs: list[float] = []
    n_correct = 0
    n_errors = 0
    total_cost = 0.0
    total_in_tokens = 0
    resolved_models: set[str] = set()

    def _run_one(item: EvalItem) -> tuple[EvalItem, ClassificationResult]:
        return item, classifier.classify(item.prompt)

    try:
        with run.phase("classify", total=len(items), unit="items") as p:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_run_one, item) for item in items]
                for done, fut in enumerate(as_completed(futures), 1):
                    item, res = fut.result()
                    if res.resolved_model:
                        resolved_models.add(res.resolved_model)
                    is_error = res.error is not None or res.predicted_category is None
                    if is_error:
                        n_errors += 1
                        outcome = "error"
                        pred_for_metric = "__error__"
                    else:
                        if res.predicted_category == item.true_category:
                            n_correct += 1
                            outcome = "correct"
                        else:
                            outcome = "wrong"
                        pred_for_metric = res.predicted_category

                    y_true_running.append(item.true_category)
                    y_pred_running.append(pred_for_metric)
                    latencies.append(res.latency_ms)
                    if res.confidence is not None:
                        confs.append(res.confidence)
                    total_cost += res.cost_usd
                    total_in_tokens += res.input_tokens

                    top_prob = (
                        float(res.probabilities.get(res.predicted_category, 0.0))
                        if res.predicted_category and res.probabilities
                        else None
                    )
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
                            "metadata": item.metadata,
                            "probabilities": res.probabilities,
                            "top_prob": top_prob,
                            "confidence": res.confidence,
                            "latency_ms": round(res.latency_ms, 2),
                            "input_tokens": res.input_tokens,
                            "output_tokens": res.output_tokens,
                            "cost_usd": res.cost_usd,
                            "resolved_model": res.resolved_model,
                            "error": res.error,
                            "prompt_preview": item.prompt[:220].replace("\n", " "),
                        }
                    )

                    acc_now = n_correct / done
                    err_rate_now = n_errors / done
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
                    mean_conf = float(np.mean(confs)) if confs else 0.0

                    p.row("items", category=item.true_category, outcome=outcome)
                    p.step(
                        done,
                        accuracy=acc_now,
                        macro_f1=macro_f1_now,
                        mean_latency_ms=mean_lat,
                        mean_confidence=mean_conf,
                        error_rate=err_rate_now,
                    )
                    if total_cost > 0:
                        p.spend(total_cost)

                    if is_error:
                        print(
                            f"[classify] ERROR on {item.item_id} ({item.subsource}): {res.error}"
                        )
                    if done % 25 == 0 or done == len(items):
                        print(
                            f"[classify] {done}/{len(items)} | acc={acc_now:.4f} "
                            f"macro_f1={macro_f1_now:.4f} lat={mean_lat:.0f}ms "
                            f"conf={mean_conf:.3f} errs={n_errors}"
                        )
    finally:
        classifier.close()

    # Stage 3: Final metrics, breakdowns, confusion matrix, and artifacts
    with run.phase("summarize") as p:
        y_true = [r["true_category"] for r in records]
        y_pred = [r["predicted_category"] or "__error__" for r in records]

        overall_acc = float(sum(1 for r in records if r["correct"]) / len(records))
        error_rate = float(sum(1 for r in records if r["outcome"] == "error") / len(records))
        prec, rec, f1s, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=categories, zero_division=0
        )
        macro_f1 = float(np.mean(f1s))
        weighted_f1 = float(
            f1_score(y_true, y_pred, labels=categories, average="weighted", zero_division=0)
        )

        valid_top_probs = [r["top_prob"] for r in records if r["top_prob"] is not None]
        valid_corr = [1 if r["correct"] else 0 for r in records if r["top_prob"] is not None]
        ece = compute_ece(valid_top_probs, valid_corr, n_bins=10)
        brier = compute_multiclass_brier(records, categories)

        mean_lat = float(np.mean(latencies))
        p50_lat = float(np.percentile(latencies, 50))
        p95_lat = float(np.percentile(latencies, 95))
        mean_conf = float(np.mean(confs)) if confs else 0.0

        # Emit per-category table rows
        per_category_summary: dict[str, dict[str, Any]] = {}
        for i, cat in enumerate(categories):
            cat_recs = [r for r in records if r["true_category"] == cat]
            cat_acc = float(sum(1 for r in cat_recs if r["correct"]) / max(1, len(cat_recs)))
            cat_confs = [r["confidence"] for r in cat_recs if r["confidence"] is not None]
            cat_mean_conf = float(np.mean(cat_confs)) if cat_confs else 0.0
            per_category_summary[cat] = {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1s[i]),
                "accuracy": cat_acc,
                "support": int(sup[i]),
                "mean_conf": cat_mean_conf,
            }
            p.row(
                "categories",
                category=cat,
                f1=float(f1s[i]),
                precision=float(prec[i]),
                recall=float(rec[i]),
                accuracy=cat_acc,
                support=int(sup[i]),
                mean_conf=cat_mean_conf,
            )

        # Emit per-subsource table rows
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_sub[r["subsource"]].append(r)
        per_subsource_summary: dict[str, dict[str, Any]] = {}
        for sub in sorted(by_sub.keys()):
            srecs = by_sub[sub]
            s_acc = float(sum(1 for r in srecs if r["correct"]) / len(srecs))
            s_confs = [r["confidence"] for r in srecs if r["confidence"] is not None]
            s_mconf = float(np.mean(s_confs)) if s_confs else 0.0
            s_lats = [r["latency_ms"] for r in srecs]
            expected_cat = srecs[0]["true_category"]
            pred_dist: dict[str, int] = defaultdict(int)
            for r in srecs:
                pred_dist[r["predicted_category"] or "ERROR"] += 1
            per_subsource_summary[sub] = {
                "expected_category": expected_cat,
                "count": len(srecs),
                "accuracy": s_acc,
                "mean_conf": s_mconf,
                "mean_latency_ms": float(np.mean(s_lats)),
                "pred_distribution": dict(pred_dist),
            }
            p.row(
                "subsources",
                subsource=sub,
                expected_category=expected_cat,
                accuracy=s_acc,
                count=len(srecs),
                mean_conf=s_mconf,
            )

        # Final headline signal emission
        p.step(
            1,
            accuracy=overall_acc,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            ece=ece,
            brier_score=brier,
            mean_latency_ms=mean_lat,
            p95_latency_ms=p95_lat,
            mean_confidence=mean_conf,
            error_rate=error_rate,
        )

        # Confusion matrix (includes only valid labels; errors counted separately)
        cm = confusion_matrix(y_true, y_pred, labels=categories)

        # Save outputs locally in the run directory
        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary_payload = {
            "experiment_name": config["experiment_name"],
            "model": clf_cfg["model"],
            "resolved_models": sorted(resolved_models),
            "n_total": len(records),
            "n_correct": sum(1 for r in records if r["correct"]),
            "n_errors": sum(1 for r in records if r["outcome"] == "error"),
            "metrics": {
                "accuracy": overall_acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "ece": ece,
                "brier_score": brier,
                "mean_latency_ms": mean_lat,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
                "mean_confidence": mean_conf,
                "error_rate": error_rate,
                "total_input_tokens": total_in_tokens,
                "total_cost_usd": total_cost,
            },
            "categories": categories,
            "per_category": per_category_summary,
            "per_subsource": per_subsource_summary,
            "confusion_matrix": cm.tolist(),
        }
        with (out_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        # Print comprehensive final summary to stdout
        print("\n" + "=" * 72)
        print("FINAL EVALUATION SUMMARY")
        print("=" * 72)
        print(f"Model requested : {clf_cfg['model']}")
        print(f"Resolved model  : {', '.join(sorted(resolved_models)) or 'n/a'}")
        print(f"Total items     : {len(records)} (correct={summary_payload['n_correct']}, errors={summary_payload['n_errors']})")
        print(f"Accuracy        : {overall_acc:.4f} ({overall_acc * 100:.2f}%)")
        print(f"Macro F1        : {macro_f1:.4f}")
        print(f"Weighted F1     : {weighted_f1:.4f}")
        print(f"ECE (10-bin)    : {ece:.4f}")
        print(f"Brier score     : {brier:.4f}")
        print(f"Latency (ms)    : mean={mean_lat:.1f} | p50={p50_lat:.1f} | p95={p95_lat:.1f}")
        print(f"Mean confidence : {mean_conf:.4f}")
        print(f"Input tokens    : {total_in_tokens:,} | Total cost: ${total_cost:.6f}")

        print("\n--- Per-Category Metrics ---")
        print(f"{'Category':<28} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7} {'Conf':>7} {'N':>5}")
        for cat in categories:
            s = per_category_summary[cat]
            print(
                f"{cat:<28} {s['precision']:>7.3f} {s['recall']:>7.3f} "
                f"{s['f1']:>7.3f} {s['accuracy']:>7.3f} {s['mean_conf']:>7.3f} {s['support']:>5d}"
            )

        print("\n--- Per-Subsource Breakdown ---")
        print(f"{'Subsource':<18} {'Expected':<28} {'Acc':>7} {'Conf':>7} {'Lat(ms)':>8} {'N':>4}  Predictions")
        for sub, s in per_subsource_summary.items():
            preds_str = ", ".join(f"{k}:{v}" for k, v in sorted(s["pred_distribution"].items(), key=lambda x: -x[1]))
            print(
                f"{sub:<18} {s['expected_category']:<28} {s['accuracy']:>7.3f} "
                f"{s['mean_conf']:>7.3f} {s['mean_latency_ms']:>8.1f} {s['count']:>4d}  {preds_str}"
            )

        print("\n--- Confusion Matrix (rows=true, cols=predicted) ---")
        print(format_confusion_matrix(cm, categories))

        # Show top 15 misclassifications by confidence
        wrongs = [r for r in records if r["outcome"] == "wrong"]
        wrongs.sort(key=lambda r: float(r["top_prob"] or 0.0), reverse=True)
        print(f"\n--- Top Misclassifications ({len(wrongs)} total wrong) ---")
        for r in wrongs[:15]:
            meta_str = ", ".join(f"{k}={v}" for k, v in r["metadata"].items() if k in ("subject", "domain", "length_bucket", "task_id"))
            print(
                f"  [{r['item_id']}] {r['subsource']} ({meta_str}) | "
                f"true={r['true_category']} -> pred={r['predicted_category']} "
                f"(p={r['top_prob']:.3f}, chars={r['original_chars']})"
            )
            print(f"     preview: {r['prompt_preview'][:150]}")
        print("=" * 72)


if __name__ == "__main__":
    main()
