"""Experiment: OOD Feature Importance, Interaction Effects, Fusion & Latency Pareto across 12 Datasets.

7 Original Seen Datasets (Set A, N=250) + 5 Brand-New Unseen OOD Datasets (Set B, N=125) = 375 prompts.
- ZERO Ridge regression.
- ZERO dataset-specific regexes (`re` is not imported anywhere).
- Evaluates strictly out-of-distribution (12-Dataset Leave-One-Dataset-Out [LODO], Set A -> Set B,
  Set B -> Set A, and 0-training-label Zero-Shot).
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import kruskal, spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decider_eval.classifiers import (
    CATEGORIES,
    DECIDER_8AXIS_KEYS,
    DECIDER_LEGACY_4AXIS_KEYS,
    NVIDIA_COMPLEXITY_KEYS,
    NVIDIA_TASK_KEYS,
    NvidiaLocalClassifier,
    OpenRouter8AxisDecisionsClassifier,
    zero_shot_decider_8axis_classify,
    zero_shot_fused_classify,
    zero_shot_nvidia_classify,
)
from decider_eval.dataset_loader import EvalItem, build_12dataset_benchmark
from decider_eval.features import MODEL_FREE_KEYS

ARTIFACTS_DIR = Path("../../results/ood-feature-importance-fusion")


def emit_orx(payload: dict[str, Any]) -> None:
    print(f"::orx::{json.dumps(payload, separators=(',', ':'))}", flush=True)


def make_ood_probe() -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=1.0, random_state=42))


def eval_12dataset_lodo(
    X: np.ndarray,
    y: np.ndarray,
    subsources: np.ndarray,
) -> dict[str, Any]:
    """Leave-One-Dataset-Out evaluation across all 12 datasets (every class has >= 2 datasets)."""
    y_pred = np.empty_like(y)
    per_ds: dict[str, float] = {}
    unique_ds = sorted(set(subsources.tolist()))
    for ds in unique_ds:
        test_mask = subsources == ds
        train_mask = ~test_mask
        clf = make_ood_probe()
        clf.fit(X[train_mask], y[train_mask])
        preds = clf.predict(X[test_mask])
        y_pred[test_mask] = preds
        per_ds[ds] = round(float(accuracy_score(y[test_mask], preds)), 4)

    acc = float(accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, labels=CATEGORIES, average="macro", zero_division=0))
    return {
        "lodo_acc": round(acc, 4),
        "lodo_macro_f1": round(macro_f1, 4),
        "per_dataset_acc": per_ds,
    }


def eval_cross_split(
    X: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    train_split: str,
    test_split: str,
) -> dict[str, float]:
    tr = splits == train_split
    te = splits == test_split
    clf = make_ood_probe()
    clf.fit(X[tr], y[tr])
    preds = clf.predict(X[te])
    return {
        "acc": round(float(accuracy_score(y[te], preds)), 4),
        "macro_f1": round(float(f1_score(y[te], preds, labels=CATEGORIES, average="macro", zero_division=0)), 4),
    }


def eval_lodo_lofo_and_perm_importance(
    X: np.ndarray,
    y: np.ndarray,
    subsources: np.ndarray,
    feat_names: list[str],
    n_repeats: int = 8,
) -> list[dict[str, Any]]:
    """
    Compute two complementary OOD feature importance metrics strictly on held-out datasets:
    1. Leave-One-Feature-Out (LOFO): drop feature j, refit LODO, measure Macro-F1 loss.
    2. OOD Permutation Importance: fit on 11 datasets, permute feature j ONLY on the held-out
       12th dataset (n_repeats times), measure mean Macro-F1 drop across all 12 datasets.
    """
    base = eval_12dataset_lodo(X, y, subsources)
    base_f1 = base["lodo_macro_f1"]

    # Fit 12 LODO models once for fast OOD permutation importance
    unique_ds = sorted(set(subsources.tolist()))
    fitted_models: dict[str, Any] = {}
    for ds in unique_ds:
        tr = subsources != ds
        clf = make_ood_probe()
        clf.fit(X[tr], y[tr])
        fitted_models[ds] = clf

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    n_feat = X.shape[1]

    for j, fname in enumerate(feat_names):
        # 1. LOFO
        keep_idx = [k for k in range(n_feat) if k != j]
        lofo_f1 = eval_12dataset_lodo(X[:, keep_idx], y, subsources)["lodo_macro_f1"] if keep_idx else 0.0
        lofo_drop = round(base_f1 - lofo_f1, 4)

        # 2. OOD Permutation Importance
        perm_f1s: list[float] = []
        for _ in range(n_repeats):
            y_pred_perm = np.empty_like(y)
            for ds in unique_ds:
                te = subsources == ds
                X_te = X[te].copy()
                X_te[:, j] = rng.permutation(X_te[:, j])
                y_pred_perm[te] = fitted_models[ds].predict(X_te)
            perm_f1s.append(float(f1_score(y, y_pred_perm, labels=CATEGORIES, average="macro", zero_division=0)))
        perm_drop_mean = round(base_f1 - float(np.mean(perm_f1s)), 4)
        perm_drop_std = round(float(np.std(perm_f1s)), 4)

        rows.append(
            {
                "feature": fname,
                "lofo_f1_drop": lofo_drop,
                "ood_perm_f1_drop": perm_drop_mean,
                "ood_perm_std": perm_drop_std,
                "lofo_f1_without": lofo_f1,
            }
        )

    rows.sort(key=lambda r: (-r["ood_perm_f1_drop"], -r["lofo_f1_drop"]))
    return rows


def greedy_forward_lodo_selection(
    X: np.ndarray,
    y: np.ndarray,
    subsources: np.ndarray,
    feat_names: list[str],
    max_k: int = 8,
) -> list[dict[str, Any]]:
    """Greedy forward feature selection strictly optimizing 12-Dataset LODO Macro-F1."""
    selected: list[int] = []
    remaining = list(range(len(feat_names)))
    trace: list[dict[str, Any]] = []
    prev_f1 = 0.0

    for step in range(1, min(max_k, len(feat_names)) + 1):
        best_idx = -1
        best_f1 = -1.0
        best_acc = 0.0
        for idx in remaining:
            cand = selected + [idx]
            res = eval_12dataset_lodo(X[:, cand], y, subsources)
            if res["lodo_macro_f1"] > best_f1:
                best_f1 = res["lodo_macro_f1"]
                best_acc = res["lodo_acc"]
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
        trace.append(
            {
                "k": step,
                "added_feature": feat_names[best_idx],
                "lodo_macro_f1": round(best_f1, 4),
                "lodo_acc": round(best_acc, 4),
                "marginal_gain": round(best_f1 - prev_f1, 4),
                "selected_features": [feat_names[i] for i in selected],
            }
        )
        prev_f1 = best_f1
    return trace


def compute_pairwise_interactions(
    X_all: np.ndarray,
    y: np.ndarray,
    subsources: np.ndarray,
    all_feat_names: list[str],
    single_f1_map: dict[str, float],
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """
    Evaluate pairwise synergy vs. redundancy strictly on 12-dataset LODO Macro-F1:
      synergy_delta = LODO_F1({i, j}) - max(LODO_F1({i}), LODO_F1({j}))
    """
    name_to_idx = {n: i for i, n in enumerate(all_feat_names)}
    records: list[dict[str, Any]] = []

    for f1, f2 in pairs:
        i, j = name_to_idx[f1], name_to_idx[f2]
        res = eval_12dataset_lodo(X_all[:, [i, j]], y, subsources)
        pair_f1 = res["lodo_macro_f1"]
        s1 = single_f1_map[f1]
        s2 = single_f1_map[f2]
        syn = round(pair_f1 - max(s1, s2), 4)
        rho = float(spearmanr(X_all[:, i], X_all[:, j]).statistic)
        if math.isnan(rho):
            rho = 0.0
        records.append(
            {
                "f1": f1,
                "f2": f2,
                "pair_lodo_f1": round(pair_f1, 4),
                "f1_lodo_f1": round(s1, 4),
                "f2_lodo_f1": round(s2, 4),
                "synergy_delta": syn,
                "spearman_r": round(rho, 4),
            }
        )

    top_synergies = sorted(records, key=lambda r: (-r["synergy_delta"], -r["pair_lodo_f1"]))[:12]
    top_pairs_overall = sorted(records, key=lambda r: (-r["pair_lodo_f1"], -r["synergy_delta"]))[:12]
    top_redundant = sorted(
        [r for r in records if abs(r["spearman_r"]) >= 0.55],
        key=lambda r: (-abs(r["spearman_r"]), r["synergy_delta"]),
    )[:10]

    return {
        "n_pairs_tested": len(records),
        "top_synergies": top_synergies,
        "top_pairs_by_f1": top_pairs_overall,
        "top_redundant": top_redundant,
    }


def main() -> None:
    t_start = time.perf_counter()
    cfg_path = Path(__file__).parent / "config.json"
    cfg = json.loads(cfg_path.read_text())

    # ------------------------------------------------------------------
    # Stage 1: Load 12 Datasets (7 Set A + 5 Unseen OOD Set B) + Model-Free Geometry
    # ------------------------------------------------------------------
    emit_orx({"stage": "load_12_datasets_and_modelfree", "status": "started"})
    items: list[EvalItem] = build_12dataset_benchmark(cfg)
    n_total = len(items)
    n_set_a = sum(1 for it in items if it.split_group == "set_a")
    n_set_b = sum(1 for it in items if it.split_group == "set_b_ood")
    print(f"[Stage 1] Loaded {n_total} prompts across 12 datasets (Set A={n_set_a}, Unseen Set B={n_set_b})", flush=True)
    emit_orx({"stage": "load_12_datasets_and_modelfree", "status": "done", "progress": 1.0})

    # ------------------------------------------------------------------
    # Stage 2: Score all 375 items with Decider v1.3 (8 Agnostic Continuous Axes)
    # ------------------------------------------------------------------
    emit_orx({"stage": "score_decider_8axis", "status": "started"})
    dec_cfg = cfg["decider_classifier"]
    dec_client = OpenRouter8AxisDecisionsClassifier(dec_cfg)
    dec_results: dict[str, Any] = {}
    dec_errors = 0

    def _run_dec(item: EvalItem) -> tuple[str, Any]:
        # Strictly model-free metadata header (characters & words only, zero tokenizer dependency)
        n_c = int(item.model_free_full["n_chars"])
        n_w = int(item.model_free_full["n_words"])
        state = f"[System metadata: prompt_chars={n_c} ({n_w} words)]\n\n{item.decider_window}"
        return item.item_id, dec_client.score(state)

    try:
        with ThreadPoolExecutor(max_workers=int(dec_cfg.get("concurrency", 4))) as pool:
            futs = [pool.submit(_run_dec, it) for it in items]
            done_cnt = 0
            for fut in as_completed(futs):
                iid, res = fut.result()
                dec_results[iid] = res
                if res.error:
                    dec_errors += 1
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == n_total:
                    emit_orx({"stage": "score_decider_8axis", "progress": round(done_cnt / n_total, 4)})
                    print(f"[Stage 2] Decider 8-Axis: {done_cnt}/{n_total} (errors={dec_errors})", flush=True)
    finally:
        dec_client.close()
    emit_orx({"stage": "score_decider_8axis", "status": "done", "progress": 1.0})

    # ------------------------------------------------------------------
    # Stage 3: Local NVIDIA DeBERTa-v3 (Reuse Persisted Set A + Run Local MPS on Unseen Set B)
    # ------------------------------------------------------------------
    emit_orx({"stage": "score_local_nvidia", "status": "started"})
    nv_results: dict[str, dict[str, Any]] = {}
    persisted_nv_path = Path(cfg["persisted_set_a_nvidia"])
    if persisted_nv_path.exists():
        for line in persisted_nv_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            nv_results[row["item_id"]] = {
                "nvidia_task_probs": row["nvidia_task_probs"],
                "complexity_features": row["complexity_features"],
                "nvidia_task_top1": row.get("nvidia_task_top1", ""),
                "nvidia_task_top2": row.get("nvidia_task_top2", ""),
                "latency_ms": float(row.get("latency_ms", 0.0)),
                "input_tokens": int(row.get("input_tokens", 0)),
                "device": str(row.get("device", "mps")),
                "source": "persisted_run3",
            }

    to_score_nv = [it for it in items if it.item_id not in nv_results]
    print(
        f"[Stage 3] Loaded {n_total - len(to_score_nv)} persisted Set A NVIDIA rows; "
        f"scoring {len(to_score_nv)} Unseen Set B items locally on DeBERTa-v3...",
        flush=True,
    )
    if to_score_nv:
        nv_clf = NvidiaLocalClassifier(cfg["nvidia_classifier"])
        for idx, it in enumerate(to_score_nv, start=1):
            r = nv_clf.score(it.nvidia_window)
            nv_results[it.item_id] = {
                "nvidia_task_probs": r.nvidia_task_probs,
                "complexity_features": r.complexity_features,
                "nvidia_task_top1": r.nvidia_task_top1,
                "nvidia_task_top2": r.nvidia_task_top2,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "device": r.device,
                "source": "live_local_mps",
            }
            if idx % 25 == 0 or idx == len(to_score_nv):
                emit_orx({"stage": "score_local_nvidia", "progress": round(idx / len(to_score_nv), 4)})
                print(f"[Stage 3] Local NVIDIA DeBERTa-v3: {idx}/{len(to_score_nv)} (device={r.device})", flush=True)
    emit_orx({"stage": "score_local_nvidia", "status": "done", "progress": 1.0})

    # ------------------------------------------------------------------
    # Stage 4: Build Unified 33-Feature Matrix & Run OOD Analysis
    # ------------------------------------------------------------------
    emit_orx({"stage": "analyze_ood_importance_interactions_fusion", "status": "started"})
    valid_items = [it for it in items if dec_results[it.item_id].error is None and it.item_id in nv_results]
    if len(valid_items) != n_total:
        print(f"[WARN] Valid items: {len(valid_items)}/{n_total}", flush=True)

    mf_names = [f"mf:{k}" for k in MODEL_FREE_KEYS]
    dec_names = [f"dec:{k}" for k in DECIDER_8AXIS_KEYS]
    dec_leg_names = [f"dec:{k}" for k in DECIDER_LEGACY_4AXIS_KEYS]
    nv_comp_names = [f"nv:{k}" for k in NVIDIA_COMPLEXITY_KEYS]
    nv_task_names = [f"nv:{k}" for k in NVIDIA_TASK_KEYS]
    all_feat_names = mf_names + dec_names + nv_comp_names + nv_task_names
    name_to_idx = {n: i for i, n in enumerate(all_feat_names)}

    X_rows: list[list[float]] = []
    y_list: list[str] = []
    ds_list: list[str] = []
    split_list: list[str] = []

    mf_lats: list[float] = []
    nv_lats: list[float] = []
    dec_lats: list[float] = []
    dec_costs: list[float] = []

    pred_rows: list[dict[str, Any]] = []
    zs_preds: dict[str, list[str]] = {
        "zs_nvidia_centered": [],
        "zs_decider_8axis_pure": [],
        "zs_fused_decider_nvidia": [],
    }

    for it in valid_items:
        dec_r = dec_results[it.item_id]
        nv_r = nv_results[it.item_id]

        vec = (
            [float(it.model_free_full[k]) for k in MODEL_FREE_KEYS]
            + [float(dec_r.axes_8d.get(k, 0.0)) for k in DECIDER_8AXIS_KEYS]
            + [float(nv_r["complexity_features"].get(k, 0.0)) for k in NVIDIA_COMPLEXITY_KEYS]
            + [float(nv_r["nvidia_task_probs"].get(k, 0.0)) for k in NVIDIA_TASK_KEYS]
        )
        X_rows.append(vec)
        y_list.append(it.true_category)
        ds_list.append(it.subsource)
        split_list.append(it.split_group)

        mf_lats.append(it.model_free_latency_ms)
        nv_lats.append(float(nv_r["latency_ms"]))
        dec_lats.append(float(dec_r.latency_ms))
        dec_costs.append(float(dec_r.cost_usd))

        n_chars = float(it.model_free_full["n_chars"])
        p_nv, _ = zero_shot_nvidia_classify(nv_r["nvidia_task_probs"], nv_r["complexity_features"], n_chars)
        p_dec, _ = zero_shot_decider_8axis_classify(dec_r.axes_8d, n_chars)
        p_fus, _ = zero_shot_fused_classify(dec_r.axes_8d, nv_r["nvidia_task_probs"], nv_r["complexity_features"], n_chars)
        zs_preds["zs_nvidia_centered"].append(p_nv)
        zs_preds["zs_decider_8axis_pure"].append(p_dec)
        zs_preds["zs_fused_decider_nvidia"].append(p_fus)

        pred_rows.append(
            {
                "item_id": it.item_id,
                "split_group": it.split_group,
                "subsource": it.subsource,
                "true_category": it.true_category,
                "model_free": it.model_free_full,
                "model_free_latency_ms": it.model_free_latency_ms,
                "decider_8axis": dec_r.axes_8d,
                "decider_length_bin_probs": dec_r.length_bin_probs,
                "decider_pred_out_arith": dec_r.pred_out_tokens_arith,
                "decider_latency_ms": dec_r.latency_ms,
                "decider_input_tokens": dec_r.input_tokens,
                "decider_cost_usd": dec_r.cost_usd,
                "nvidia_complexity": nv_r["complexity_features"],
                "nvidia_task_probs": nv_r["nvidia_task_probs"],
                "nvidia_latency_ms": nv_r["latency_ms"],
                "zs_nvidia_pred": p_nv,
                "zs_decider_8axis_pred": p_dec,
                "zs_fused_pred": p_fus,
                "prompt_preview": it.decider_window[:160].replace("\n", " "),
            }
        )

    X_all = np.asarray(X_rows, dtype=np.float64)
    y_all = np.asarray(y_list)
    ds_all = np.asarray(ds_list)
    split_all = np.asarray(split_list)

    # Latency summary
    mf_arr = np.asarray(mf_lats, dtype=np.float64)
    nv_arr = np.asarray(nv_lats, dtype=np.float64)
    dec_arr = np.asarray(dec_lats, dtype=np.float64)
    par_arr = mf_arr + np.maximum(nv_arr, dec_arr)
    seq_arr = mf_arr + nv_arr + dec_arr

    def _lat_stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    latency_summary = {
        "model_free_cpu": _lat_stats(mf_arr),
        "local_nvidia_mps": _lat_stats(nv_arr),
        "decider_8axis_api": _lat_stats(dec_arr),
        "fused_parallel_wallclock": _lat_stats(par_arr),
        "fused_sequential_wallclock": _lat_stats(seq_arr),
        "decider_total_cost_usd": round(float(np.sum(dec_costs)), 6),
    }

    # Protocol 1: Feature-set comparison (12-Dataset LODO, Set A -> Set B, Set B -> Set A)
    feature_sets: dict[str, tuple[list[str], str]] = {
        "model_free_6d": (mf_names, "model_free_cpu"),
        "nvidia_complexity_7d": (nv_comp_names, "local_nvidia_mps"),
        "nvidia_tasks_12d": (nv_task_names, "local_nvidia_mps"),
        "nvidia_all_19d": (nv_comp_names + nv_task_names, "local_nvidia_mps"),
        "mf_plus_nvidia_25d": (mf_names + nv_comp_names + nv_task_names, "local_nvidia_mps"),
        "decider_legacy_4d": (dec_leg_names, "decider_8axis_api"),
        "decider_8axis_8d": (dec_names, "decider_8axis_api"),
        "mf_plus_decider_legacy_10d": (mf_names + dec_leg_names, "decider_8axis_api"),
        "mf_plus_decider_8axis_14d": (mf_names + dec_names, "decider_8axis_api"),
        "nvidia_plus_decider_8axis_27d": (nv_comp_names + nv_task_names + dec_names, "fused_parallel_wallclock"),
        "fused_all_33d": (all_feat_names, "fused_parallel_wallclock"),
    }

    ood_feature_set_results: dict[str, Any] = {}
    for fs_name, (cols, lat_key) in feature_sets.items():
        idxs = [name_to_idx[c] for c in cols]
        X_sub = X_all[:, idxs]
        lodo = eval_12dataset_lodo(X_sub, y_all, ds_all)
        a_to_b = eval_cross_split(X_sub, y_all, split_all, "set_a", "set_b_ood")
        b_to_a = eval_cross_split(X_sub, y_all, split_all, "set_b_ood", "set_a")
        ood_feature_set_results[fs_name] = {
            "n_features": len(cols),
            "p50_latency_ms": latency_summary[lat_key]["p50_ms"],
            "lodo_acc": lodo["lodo_acc"],
            "lodo_macro_f1": lodo["lodo_macro_f1"],
            "set_a_to_set_b_acc": a_to_b["acc"],
            "set_a_to_set_b_f1": a_to_b["macro_f1"],
            "set_b_to_set_a_acc": b_to_a["acc"],
            "set_b_to_set_a_f1": b_to_a["macro_f1"],
            "per_dataset_lodo_acc": lodo["per_dataset_acc"],
        }

    # Protocol 2: Strictly Zero-Shot (0-Training-Label) Evaluation
    zero_shot_summary: dict[str, Any] = {}
    for zs_name, preds_list in zs_preds.items():
        p_arr = np.asarray(preds_list)
        mask_a = split_all == "set_a"
        mask_b = split_all == "set_b_ood"
        per_ds = {
            ds: round(float(accuracy_score(y_all[ds_all == ds], p_arr[ds_all == ds])), 4)
            for ds in sorted(set(ds_all.tolist()))
        }
        zero_shot_summary[zs_name] = {
            "all_12ds_acc": round(float(accuracy_score(y_all, p_arr)), 4),
            "all_12ds_macro_f1": round(float(f1_score(y_all, p_arr, labels=CATEGORIES, average="macro", zero_division=0)), 4),
            "set_a_7ds_acc": round(float(accuracy_score(y_all[mask_a], p_arr[mask_a])), 4),
            "set_a_7ds_macro_f1": round(float(f1_score(y_all[mask_a], p_arr[mask_a], labels=CATEGORIES, average="macro", zero_division=0)), 4),
            "set_b_ood_5ds_acc": round(float(accuracy_score(y_all[mask_b], p_arr[mask_b])), 4),
            "set_b_ood_5ds_macro_f1": round(float(f1_score(y_all[mask_b], p_arr[mask_b], labels=CATEGORIES, average="macro", zero_division=0)), 4),
            "per_dataset_acc": per_ds,
        }

    # Protocol 3: Single-Feature OOD Importance (All 33 Features) + LOFO & OOD Permutation Importance
    y_int = np.asarray([CATEGORIES.index(c) for c in y_list])
    mi_vals = mutual_info_classif(X_all, y_int, random_state=42)
    single_feature_rows: list[dict[str, Any]] = []
    single_f1_map: dict[str, float] = {}

    for j, fname in enumerate(all_feat_names):
        res = eval_12dataset_lodo(X_all[:, [j]], y_all, ds_all)
        single_f1_map[fname] = res["lodo_macro_f1"]
        groups = [X_all[y_all == c, j] for c in CATEGORIES]
        try:
            h_stat = float(kruskal(*groups).statistic)
            if math.isnan(h_stat):
                h_stat = 0.0
        except Exception:
            h_stat = 0.0
        family = "model_free" if fname.startswith("mf:") else ("decider_8axis" if fname.startswith("dec:") else "nvidia_local")
        single_feature_rows.append(
            {
                "feature": fname,
                "family": family,
                "single_lodo_macro_f1": res["lodo_macro_f1"],
                "single_lodo_acc": res["lodo_acc"],
                "mutual_info": round(float(mi_vals[j]), 4),
                "kruskal_h": round(h_stat, 2),
            }
        )
    single_feature_rows.sort(key=lambda r: (-r["single_lodo_macro_f1"], -r["mutual_info"]))

    # Multivariate LOFO + OOD Permutation Importance inside each family and fused
    imp_decider = eval_lodo_lofo_and_perm_importance(
        X_all[:, [name_to_idx[c] for c in mf_names + dec_names]],
        y_all,
        ds_all,
        mf_names + dec_names,
    )
    imp_nvidia = eval_lodo_lofo_and_perm_importance(
        X_all[:, [name_to_idx[c] for c in mf_names + nv_comp_names + nv_task_names]],
        y_all,
        ds_all,
        mf_names + nv_comp_names + nv_task_names,
    )
    imp_fused = eval_lodo_lofo_and_perm_importance(X_all, y_all, ds_all, all_feat_names)

    # Greedy Forward Selection (Minimal OOD Cores)
    core_offline_nv = greedy_forward_lodo_selection(
        X_all[:, [name_to_idx[c] for c in mf_names + nv_comp_names + nv_task_names]],
        y_all,
        ds_all,
        mf_names + nv_comp_names + nv_task_names,
        max_k=8,
    )
    core_decider = greedy_forward_lodo_selection(
        X_all[:, [name_to_idx[c] for c in mf_names + dec_names]],
        y_all,
        ds_all,
        mf_names + dec_names,
        max_k=8,
    )
    core_fused = greedy_forward_lodo_selection(X_all, y_all, ds_all, all_feat_names, max_k=8)

    # Protocol 4: Pairwise Interaction Effects (Synergy vs. Redundancy)
    dec_mf_cols = mf_names + dec_names
    dec_pairs = [(dec_mf_cols[i], dec_mf_cols[j]) for i in range(len(dec_mf_cols)) for j in range(i + 1, len(dec_mf_cols))]
    interactions_decider = compute_pairwise_interactions(X_all, y_all, ds_all, all_feat_names, single_f1_map, dec_pairs)

    nv_ranked = [r["feature"] for r in single_feature_rows if r["family"] in ("nvidia_local", "model_free")][:14]
    nv_pairs = [(nv_ranked[i], nv_ranked[j]) for i in range(len(nv_ranked)) for j in range(i + 1, len(nv_ranked))]
    interactions_nvidia = compute_pairwise_interactions(X_all, y_all, ds_all, all_feat_names, single_f1_map, nv_pairs)

    top_nv_only = [r["feature"] for r in single_feature_rows if r["family"] == "nvidia_local"][:10]
    cross_pairs = [(d, n) for d in dec_names for n in top_nv_only]
    interactions_cross = compute_pairwise_interactions(X_all, y_all, ds_all, all_feat_names, single_f1_map, cross_pairs)

    # Emit headline metrics
    emit_orx(
        {
            "step": n_total,
            "ood_lodo_fused_f1": ood_feature_set_results["fused_all_33d"]["lodo_macro_f1"],
            "ood_lodo_dec8_f1": ood_feature_set_results["mf_plus_decider_8axis_14d"]["lodo_macro_f1"],
            "ood_lodo_nv_f1": ood_feature_set_results["mf_plus_nvidia_25d"]["lodo_macro_f1"],
            "zs_fused_f1": zero_shot_summary["zs_fused_decider_nvidia"]["all_12ds_macro_f1"],
            "zs_dec8_f1": zero_shot_summary["zs_decider_8axis_pure"]["all_12ds_macro_f1"],
            "zs_nv_f1": zero_shot_summary["zs_nvidia_centered"]["all_12ds_macro_f1"],
        }
    )

    # Persist outputs to both local outputs dir and artifacts dir
    results_payload = {
        "experiment_name": cfg["experiment_name"],
        "n_valid": len(valid_items),
        "n_total": n_total,
        "decider_errors": dec_errors,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "latency_summary": latency_summary,
        "ood_feature_set_results": ood_feature_set_results,
        "zero_shot_summary": zero_shot_summary,
        "single_feature_ood_ranking": single_feature_rows,
        "multivariate_importance": {
            "mf_plus_decider_8axis_14d": imp_decider,
            "mf_plus_nvidia_25d": imp_nvidia,
            "fused_all_33d": imp_fused,
        },
        "greedy_forward_cores": {
            "offline_mf_nvidia_core": core_offline_nv,
            "decider_mf_core": core_decider,
            "fused_core": core_fused,
        },
        "pairwise_interactions": {
            "decider_plus_modelfree": interactions_decider,
            "nvidia_plus_modelfree": interactions_nvidia,
            "cross_family_decider_x_nvidia": interactions_cross,
        },
    }

    for out_dir in (Path(__file__).parent / "outputs", ARTIFACTS_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(results_payload, indent=2))
        with (out_dir / "predictions.jsonl").open("w") as f:
            for row in pred_rows:
                f.write(json.dumps(row) + "\n")

    emit_orx({"stage": "analyze_ood_importance_interactions_fusion", "status": "done", "progress": 1.0})

    # ------------------------------------------------------------------
    # Concise Terminal Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("FINAL SUMMARY: 12-DATASET OOD FEATURE IMPORTANCE, INTERACTIONS, FUSION & LATENCY PARETO")
    print("=" * 104)
    print(
        f"Valid: {len(valid_items)}/{n_total} (Set A=7 datasets, Unseen Set B=5 datasets) | "
        f"Decider Cost: ${latency_summary['decider_total_cost_usd']:.4f}"
    )
    print(
        f"Latencies (p50): Model-Free={latency_summary['model_free_cpu']['p50_ms']:.2f}ms | "
        f"Local NVIDIA={latency_summary['local_nvidia_mps']['p50_ms']:.1f}ms | "
        f"Decider 8-Axis={latency_summary['decider_8axis_api']['p50_ms']:.1f}ms | "
        f"Fused Parallel={latency_summary['fused_parallel_wallclock']['p50_ms']:.1f}ms"
    )

    print("\n--- Protocol 1: Out-of-Distribution Generalization (12-DS LODO, Set A->B, Set B->A) ---")
    print(f"{'Feature Set':32s} {'Dim':>3s} {'p50ms':>6s} {'LODO-F1':>8s} {'LODO-Acc':>8s} {'A->B F1':>8s} {'B->A F1':>8s}")
    for fs_name, r in ood_feature_set_results.items():
        print(
            f"{fs_name:32s} {r['n_features']:3d} {r['p50_latency_ms']:6.1f} "
            f"{100*r['lodo_macro_f1']:7.1f}% {100*r['lodo_acc']:7.1f}% "
            f"{100*r['set_a_to_set_b_f1']:7.1f}% {100*r['set_b_to_set_a_f1']:7.1f}%"
        )

    print("\n--- Protocol 2: Strictly Zero-Shot (0-Training-Label, 0-Regex) Across 12 Datasets ---")
    for zs_name, r in zero_shot_summary.items():
        print(
            f"  {zs_name:26s} All12 F1={100*r['all_12ds_macro_f1']:5.1f}% (Acc={100*r['all_12ds_acc']:5.1f}%) | "
            f"SetA F1={100*r['set_a_7ds_macro_f1']:5.1f}% | Unseen SetB F1={100*r['set_b_ood_5ds_macro_f1']:5.1f}%"
        )

    print("\n--- Protocol 3: Top-12 Single Features by Unseen 12-Dataset LODO Macro-F1 ---")
    for r in single_feature_rows[:12]:
        print(
            f"  {r['feature']:34s} [{r['family']:13s}] LODO-F1={100*r['single_lodo_macro_f1']:5.1f}%  "
            f"MI={r['mutual_info']:.3f}  KruskalH={r['kruskal_h']:6.1f}"
        )

    print("\n--- Protocol 3b: Top OOD Permutation & LOFO Importance (Decider+MF 14d / NVIDIA+MF 25d / Fused 33d) ---")
    print("  [Decider+MF 14d top 6]:", [(r["feature"], r["ood_perm_f1_drop"], r["lofo_f1_drop"]) for r in imp_decider[:6]])
    print("  [NVIDIA+MF  25d top 6]:", [(r["feature"], r["ood_perm_f1_drop"], r["lofo_f1_drop"]) for r in imp_nvidia[:6]])
    print("  [Fused All  33d top 8]:", [(r["feature"], r["ood_perm_f1_drop"], r["lofo_f1_drop"]) for r in imp_fused[:8]])

    print("\n--- Protocol 4: Top Pairwise Synergy Interactions (Delta LODO-F1 over Best Single) ---")
    print("  [Decider+MF]:", [(r["f1"], r["f2"], r["pair_lodo_f1"], r["synergy_delta"], r["spearman_r"]) for r in interactions_decider["top_synergies"][:5]])
    print("  [NVIDIA+MF]: ", [(r["f1"], r["f2"], r["pair_lodo_f1"], r["synergy_delta"], r["spearman_r"]) for r in interactions_nvidia["top_synergies"][:5]])
    print("  [Cross DecxNV]:", [(r["f1"], r["f2"], r["pair_lodo_f1"], r["synergy_delta"], r["spearman_r"]) for r in interactions_cross["top_synergies"][:5]])

    print("\n--- Greedy Forward Minimal OOD Cores (k=1..6) ---")
    print("  [Offline MF+NV]:", [(r["k"], r["added_feature"], r["lodo_macro_f1"]) for r in core_offline_nv[:6]])
    print("  [Decider MF+8A]:", [(r["k"], r["added_feature"], r["lodo_macro_f1"]) for r in core_decider[:6]])
    print("  [Fused All]:    ", [(r["k"], r["added_feature"], r["lodo_macro_f1"]) for r in core_fused[:6]])
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
