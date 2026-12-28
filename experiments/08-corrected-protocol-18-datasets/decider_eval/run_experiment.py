"""Corrected-protocol experiment (Run 8).

Fixes all methodological issues identified in the audit:
  1. No length filters on any dataset (QMSum / Dolly / Set C sampled from natural distributions).
  2. Fresh non-HumanEval/non-MBPP coding benchmark in Set C (bigcode/bigcodebench).
  3. The Decider input carries NO length header (`item.decider_window` only), so no-length variants are truly length-free.
  4. A fresh held-out Set C (6 new datasets, N=240) is scored with zero-shot rules frozen in git BEFORE launch.
  5. Decider is scored R=3 times per item (shuffled call order) to measure API nondeterminism.
  6. Local NVIDIA DeBERTa-v3 is run live on every item in the same run/machine so latencies are directly comparable.
  7. No greedy or nested feature selection. Only fixed a-priori feature sets, LOFO, and pairwise synergy
     evaluated with paired bootstrap CIs stratified by dataset.
ZERO Ridge regression, ZERO regexes (`re` is not imported).
"""

from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decider_eval import orx_run as orx
from decider_eval.classifiers import (
    CATEGORIES,
    DECIDER_8AXIS_KEYS,
    DECIDER_LEGACY_4AXIS_KEYS,
    NVIDIA_COMPLEXITY_KEYS,
    NVIDIA_TASK_KEYS,
    NvidiaLocalClassifier,
    OpenRouter8AxisDecisionsClassifier,
    zero_shot_decider_8axis_classify,
    zero_shot_decider_8axis_nolen_classify,
    zero_shot_decider_8axis_nolen_v2_classify,
    zero_shot_fused_classify,
    zero_shot_nvidia_classify,
)
from decider_eval.dataset_loader import EvalItem, build_benchmark
from decider_eval.features import MODEL_FREE_KEYS

ARTIFACTS_DIR = Path("../../results/corrected-protocol-validation")
CAT_IDX = {c: i for i, c in enumerate(CATEGORIES)}


# ----------------------------------------------------------------------------- metrics
def macro_f1(y: np.ndarray, p: np.ndarray, k: int = 5) -> float:
    """Macro-F1 over all k classes (absent class contributes 0), matches sklearn labels=CATEGORIES."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return float(f1.mean())


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float((y == p).mean())


class Boot:
    """Item bootstrap stratified by dataset, with resamples shared across methods (paired)."""

    def __init__(self, ds: np.ndarray, idx: np.ndarray, reps: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        groups = [idx[ds[idx] == d] for d in sorted(set(ds[idx].tolist()))]
        self.samples = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(reps)]

    def f1s(self, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        return np.array([macro_f1(y[s], p[s]) for s in self.samples])


def ci(a: np.ndarray) -> list[float]:
    return [round(float(np.percentile(a, 2.5)) * 100, 1), round(float(np.percentile(a, 97.5)) * 100, 1)]


def make_probe() -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=42))


def lodo_predict(X: np.ndarray, y: np.ndarray, ds: np.ndarray) -> np.ndarray:
    """Leave-One-Dataset-Out predictions. Fixed feature set, nothing is selected on held-out data."""
    out = np.empty_like(y)
    for d in sorted(set(ds.tolist())):
        te = ds == d
        out[te] = make_probe().fit(X[~te], y[~te]).predict(X[te])
    return out


def train_test_predict(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    return make_probe().fit(X[tr], y[tr]).predict(X[te])


# ----------------------------------------------------------------------------- main
def main() -> None:
    t_start = time.perf_counter()
    cfg = json.loads((Path(__file__).parent / "config.json").read_text())
    R = int(cfg.get("decider_repeats", 3))
    reps = int(cfg.get("bootstrap_reps", 1500))
    seed = int(cfg.get("seed", 42))

    expected_n = sum(
        int(spec["count"])
        for g in ("set_a_sources", "set_b_ood_sources", "set_c_test_sources")
        for src_list in cfg["dataset"][g].values()
        for spec in src_list
    )
    n_sources = sum(
        len(src_list)
        for g in ("set_a_sources", "set_b_ood_sources", "set_c_test_sources")
        for src_list in cfg["dataset"][g].values()
    )

    orx.plan(
        [
            {"phase": "load_datasets", "of": n_sources, "unit": "datasets"},
            {"phase": "score_decider", "of": expected_n * R, "unit": "calls"},
            {"phase": "score_local_nvidia", "of": expected_n, "unit": "prompts"},
            {"phase": "analyze", "of": 1, "unit": "report"},
        ]
    )

    # ---- Stage 1: load
    run = orx.progress(total=n_sources, unit="datasets", phase="load_datasets")
    items: list[EvalItem] = build_benchmark(
        cfg,
        on_source_loaded=lambda done_cnt, _name, _cnt: run.step(done_cnt),
    )
    run.flush()
    n = len(items)
    counts = {g: sum(1 for it in items if it.split_group == g) for g in ("set_a", "set_b_ood", "set_c_test")}
    print(f"[Stage 1] Loaded {n} prompts across {n_sources} datasets: {counts}", flush=True)

    # ---- Stage 2: Decider, R repeats (shuffled), NO length header (input = text window only)
    dec_cfg = cfg["decider_classifier"]
    client = OpenRouter8AxisDecisionsClassifier(dec_cfg)
    dec: dict[tuple[str, int], Any] = {}
    dec_wall_ms: dict[tuple[str, int], float] = {}
    total = n * R
    done = 0
    errs = 0
    cum_spend = 0.0

    schedule = [(it, r) for r in range(R) for it in items]
    random.Random(seed + 999).shuffle(schedule)

    def _run(item: EvalItem, r: int) -> tuple[str, int, Any, float]:
        t0 = time.perf_counter()
        res = client.score(item.decider_window)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return item.item_id, r, res, wall_ms

    try:
        with run.phase("score_decider", total=total, unit="calls") as p_dec:
            with ThreadPoolExecutor(max_workers=int(dec_cfg.get("concurrency", 4))) as pool:
                futs = [pool.submit(_run, it, r) for it, r in schedule]
                for fut in as_completed(futs):
                    iid, r, res, wall_ms = fut.result()
                    dec[(iid, r)] = res
                    dec_wall_ms[(iid, r)] = round(wall_ms, 2)
                    errs += int(res.error is not None)
                    cum_spend += float(res.cost_usd)
                    done += 1
                    p_dec.step(
                        done,
                        error_rate=errs / float(done),
                        dec_lat_ms=res.latency_ms,
                    )
                    if done % 150 == 0 or done == total:
                        run.spend(round(cum_spend, 6))
                        print(f"[Stage 2] Decider {done}/{total} calls (errors={errs})", flush=True)
    finally:
        client.close()

    # ---- Stage 3: NVIDIA live on every item (same run, same machine as Decider timings)
    nv: dict[str, Any] = {}
    with run.phase("score_local_nvidia", total=n, unit="prompts") as p_nv:
        nv_clf = NvidiaLocalClassifier(cfg["nvidia_classifier"])
        for i, it in enumerate(items, start=1):
            res_nv = nv_clf.score(it.nvidia_window)
            nv[it.item_id] = res_nv
            p_nv.step(i, nv_lat_ms=res_nv.latency_ms)
            if i % 150 == 0 or i == n:
                print(f"[Stage 3] NVIDIA {i}/{n} (device={res_nv.device})", flush=True)

    # ---- Stage 4: analysis
    with run.phase("analyze", total=1, unit="report") as p_ana:
        valid = [it for it in items if all(dec[(it.item_id, r)].error is None for r in range(R))]
        dropped = n - len(valid)
        print(f"[Stage 4] valid items {len(valid)}/{n} (dropped for Decider errors: {dropped})", flush=True)

        ids = [it.item_id for it in valid]
        y = np.array([CAT_IDX[it.true_category] for it in valid])
        ds = np.array([it.subsource for it in valid])
        sp = np.array([it.split_group for it in valid])
        nch = np.array([it.model_free_full["n_chars"] for it in valid])
        idx_all = np.arange(len(valid))
        idx_a, idx_b, idx_c = (np.where(sp == s)[0] for s in ("set_a", "set_b_ood", "set_c_test"))
        ds_names = sorted(set(ds.tolist()))

        axes_r = [[dec[(it.item_id, r)].axes_8d for it in valid] for r in range(R)]
        axes_mean = [
            {k: float(np.mean([axes_r[r][i][k] for r in range(R)])) for k in DECIDER_8AXIS_KEYS}
            for i in range(len(valid))
        ]

        def cls(fn: Any, *a: Any) -> int:
            return CAT_IDX[fn(*a)[0]]

        nvp = [nv[i] for i in ids]
        zs: dict[str, list[np.ndarray]] = {}
        zs["nv_r0.50"] = [
            np.array([cls(zero_shot_nvidia_classify, nvp[i].nvidia_task_probs, nvp[i].complexity_features, nch[i], 0.50) for i in idx_all])
        ]
        zs["nv_r0.22"] = [
            np.array([cls(zero_shot_nvidia_classify, nvp[i].nvidia_task_probs, nvp[i].complexity_features, nch[i], 0.22) for i in idx_all])
        ]
        for name, fn in (
            ("dec8_with_8k", lambda a, i: cls(zero_shot_decider_8axis_classify, a, nch[i])),
            ("dec8_no_length", lambda a, _i: cls(zero_shot_decider_8axis_nolen_classify, a)),
            ("dec8_no_length_v2", lambda a, _i: cls(zero_shot_decider_8axis_nolen_v2_classify, a)),
            ("fused_50_50", lambda a, i: cls(zero_shot_fused_classify, a, nvp[i].nvidia_task_probs, nvp[i].complexity_features, nch[i])),
        ):
            zs[name] = [np.array([fn(axes_r[r][i], i) for i in idx_all]) for r in range(R)]

        zs_avg = {
            "dec8_with_8k": np.array([cls(zero_shot_decider_8axis_classify, axes_mean[i], nch[i]) for i in idx_all]),
            "dec8_no_length": np.array([cls(zero_shot_decider_8axis_nolen_classify, axes_mean[i]) for i in idx_all]),
            "dec8_no_length_v2": np.array([cls(zero_shot_decider_8axis_nolen_v2_classify, axes_mean[i]) for i in idx_all]),
            "fused_50_50": np.array(
                [cls(zero_shot_fused_classify, axes_mean[i], nvp[i].nvidia_task_probs, nvp[i].complexity_features, nch[i]) for i in idx_all]
            ),
            "nv_r0.50": zs["nv_r0.50"][0],
            "nv_r0.22": zs["nv_r0.22"][0],
        }

        boots = {
            "set_a": Boot(ds, idx_a, reps, 1),
            "set_b": Boot(ds, idx_b, reps, 2),
            "set_c": Boot(ds, idx_c, reps, 3),
            "all": Boot(ds, idx_all, reps, 4),
        }
        split_idx = {"set_a": idx_a, "set_b": idx_b, "set_c": idx_c, "all": idx_all}

        zero_shot: dict[str, Any] = {}
        for m, runs in zs.items():
            row: dict[str, Any] = {}
            avg = zs_avg[m]
            for sname, sidx in split_idx.items():
                f_rep = [macro_f1(y[sidx], p[sidx]) * 100 for p in runs]
                p0 = runs[0]
                entry = {
                    "f1_single_call_mean": round(float(np.mean(f_rep)), 1),
                    "f1_single_call_sd": round(float(np.std(f_rep)), 2),
                    "f1_repeat0": round(macro_f1(y[sidx], p0[sidx]) * 100, 1),
                    "f1_repeat0_ci95": ci(boots[sname].f1s(y, p0)),
                    "f1_avg_axes": round(macro_f1(y[sidx], avg[sidx]) * 100, 1),
                    "acc_avg_axes": round(accuracy(y[sidx], avg[sidx]) * 100, 1),
                    "f1_avg_axes_ci95": ci(boots[sname].f1s(y, avg)),
                }
                row[sname] = entry
            row["per_dataset_acc_avg_axes"] = {
                d: round(accuracy(y[ds == d], avg[ds == d]) * 100, 1) for d in ds_names
            }
            zero_shot[m] = row

        # Paired differences on Set C (fresh held-out test, single-call repeat 0 AND avg axes)
        paired_c: dict[str, Any] = {}
        bc = boots["set_c"]
        base_c0 = {k: bc.f1s(y, zs[k][0]) for k in zs_avg}
        base_cavg = {k: bc.f1s(y, v) for k, v in zs_avg.items()}
        for a_, b_ in (
            ("dec8_with_8k", "nv_r0.22"),
            ("dec8_with_8k", "fused_50_50"),
            ("dec8_with_8k", "dec8_no_length"),
            ("dec8_with_8k", "dec8_no_length_v2"),
            ("dec8_no_length_v2", "nv_r0.22"),
            ("fused_50_50", "nv_r0.22"),
        ):
            d0 = base_c0[a_] - base_c0[b_]
            davg = base_cavg[a_] - base_cavg[b_]
            paired_c[f"{a_} - {b_}"] = {
                "repeat0_mean_pp": round(float(d0.mean()) * 100, 1),
                "repeat0_ci95_pp": ci(d0),
                "repeat0_excludes_zero": bool(np.percentile(d0, 2.5) > 0 or np.percentile(d0, 97.5) < 0),
                "avg_mean_pp": round(float(davg.mean()) * 100, 1),
                "avg_ci95_pp": ci(davg),
                "avg_excludes_zero": bool(np.percentile(davg, 2.5) > 0 or np.percentile(davg, 97.5) < 0),
            }

        # Decider nondeterminism
        sd_axis = {
            k: round(float(np.mean([np.std([axes_r[r][i][k] for r in range(R)]) for i in idx_all])), 4)
            for k in DECIDER_8AXIS_KEYS
        }
        agree = {
            m: round(float(np.mean([len({int(zs[m][r][i]) for r in range(R)}) == 1 for i in idx_all])) * 100, 1)
            for m in ("dec8_with_8k", "dec8_no_length", "dec8_no_length_v2", "fused_50_50")
        }

        # Fixed-feature LODO (all 18 datasets) and train(A+B)->test(C); ZERO feature selection
        def feats(keys_mf: bool, keys_dec: list[str], nv_c: bool, nv_t: bool) -> tuple[np.ndarray, list[str]]:
            cols, names = [], []
            if keys_mf:
                cols += [[valid[i].model_free_full[k] for i in idx_all] for k in MODEL_FREE_KEYS]
                names += [f"mf:{k}" for k in MODEL_FREE_KEYS]
            for k in keys_dec:
                cols.append([axes_mean[i][k] for i in idx_all])
                names.append(f"dec:{k}")
            if nv_c:
                cols += [[nvp[i].complexity_features[k] for i in idx_all] for k in NVIDIA_COMPLEXITY_KEYS]
                names += [f"nv:{k}" for k in NVIDIA_COMPLEXITY_KEYS]
            if nv_t:
                cols += [[nvp[i].nvidia_task_probs[k] for i in idx_all] for k in NVIDIA_TASK_KEYS]
                names += [f"nv:{k}" for k in NVIDIA_TASK_KEYS]
            return np.array(cols, dtype=float).T, names

        sets = {
            "model_free_6d": feats(True, [], False, False),
            "nvidia_19d": feats(False, [], True, True),
            "nvidia_plus_mf_25d": feats(True, [], True, True),
            "decider_legacy_4d": feats(False, DECIDER_LEGACY_4AXIS_KEYS, False, False),
            "decider_8axis_8d": feats(False, DECIDER_8AXIS_KEYS, False, False),
            "decider_plus_mf_14d": feats(True, DECIDER_8AXIS_KEYS, False, False),
            "fused_33d": feats(True, DECIDER_8AXIS_KEYS, True, True),
        }
        boot_all = boots["all"]
        boot_c = boots["set_c"]
        tr_ab = np.concatenate([idx_a, idx_b])
        probe_results: dict[str, Any] = {}
        lodo_preds: dict[str, np.ndarray] = {}
        for nm, (X, _names) in sets.items():
            p = lodo_predict(X, y, ds)
            lodo_preds[nm] = p
            pc = np.full(len(y), -1)
            pc[idx_c] = train_test_predict(X, y, tr_ab, idx_c)
            probe_results[nm] = {
                "n_features": X.shape[1],
                "lodo_f1": round(macro_f1(y, p) * 100, 1),
                "lodo_f1_ci95": ci(boot_all.f1s(y, p)),
                "train_AB_test_C_f1": round(macro_f1(y[idx_c], pc[idx_c]) * 100, 1),
                "train_AB_test_C_f1_ci95": ci(boot_c.f1s(y, np.where(pc < 0, 0, pc))),
                "lodo_per_dataset_acc": {d: round(accuracy(y[ds == d], p[ds == d]) * 100, 1) for d in ds_names},
            }

        paired_lodo: dict[str, Any] = {}
        for a_, b_ in (
            ("decider_8axis_8d", "fused_33d"),
            ("decider_8axis_8d", "nvidia_plus_mf_25d"),
            ("decider_plus_mf_14d", "fused_33d"),
        ):
            d = boot_all.f1s(y, lodo_preds[a_]) - boot_all.f1s(y, lodo_preds[b_])
            paired_lodo[f"{a_} - {b_}"] = {
                "mean_pp": round(float(d.mean()) * 100, 1),
                "ci95_pp": ci(d),
                "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
            }

        # LOFO with paired bootstrap CIs (fixed sets)
        lofo: dict[str, Any] = {}
        small_boot = Boot(ds, idx_all, min(reps, 600), 5)
        for nm in ("decider_plus_mf_14d", "nvidia_plus_mf_25d", "fused_33d"):
            X, names = sets[nm]
            full_f = small_boot.f1s(y, lodo_preds[nm])
            lofo_rows = []
            for j, fname in enumerate(names):
                keep = [k for k in range(X.shape[1]) if k != j]
                pj = lodo_predict(X[:, keep], y, ds)
                d = full_f - small_boot.f1s(y, pj)
                lo, hi = float(np.percentile(d, 2.5)) * 100, float(np.percentile(d, 97.5)) * 100
                lofo_rows.append(
                    {
                        "feature": fname,
                        "lofo_drop_pp": round(float(d.mean()) * 100, 1),
                        "ci95_pp": [round(lo, 1), round(hi, 1)],
                        "helps": lo > 0,
                        "hurts": hi < 0,
                    }
                )
            lofo_rows.sort(key=lambda r: -r["lofo_drop_pp"])
            lofo[nm] = lofo_rows

        # Pairwise synergy on fixed single/pair LODO fits with paired bootstrap
        Xd, dnames = sets["decider_8axis_8d"]
        Xn, nnames = sets["nvidia_19d"]
        apriori_nv = ["nv:reasoning", "nv:Code Generation", "nv:Open QA", "nv:Summarization", "nv:creativity_scope"]
        pool_X = np.concatenate([Xd, Xn], axis=1)
        pool_names = dnames + nnames
        pn = {nme: i for i, nme in enumerate(pool_names)}
        single_cache: dict[str, np.ndarray] = {}

        def single(nme: str) -> np.ndarray:
            if nme not in single_cache:
                single_cache[nme] = lodo_predict(pool_X[:, [pn[nme]]], y, ds)
            return single_cache[nme]

        def pair_stats(a_: str, b_: str) -> dict[str, Any]:
            pp = lodo_predict(pool_X[:, [pn[a_], pn[b_]]], y, ds)
            pa, pb = single(a_), single(b_)
            f_pair, f_a, f_b = small_boot.f1s(y, pp), small_boot.f1s(y, pa), small_boot.f1s(y, pb)
            syn = f_pair - np.maximum(f_a, f_b)
            rho = float(spearmanr(pool_X[:, pn[a_]], pool_X[:, pn[b_]]).statistic)
            return {
                "a": a_,
                "b": b_,
                "pair_f1": round(macro_f1(y, pp) * 100, 1),
                "single_f1": [round(macro_f1(y, pa) * 100, 1), round(macro_f1(y, pb) * 100, 1)],
                "synergy_pp": round(float(syn.mean()) * 100, 1),
                "ci95_pp": [round(float(np.percentile(syn, 2.5)) * 100, 1), round(float(np.percentile(syn, 97.5)) * 100, 1)],
                "significant": bool(np.percentile(syn, 2.5) > 0),
                "spearman_rho": round(0.0 if np.isnan(rho) else rho, 2),
            }

        dec_pairs = [
            pair_stats(f"dec:{a_}", f"dec:{b_}")
            for i, a_ in enumerate(DECIDER_8AXIS_KEYS)
            for b_ in DECIDER_8AXIS_KEYS[i + 1 :]
        ]
        cross_pairs = [pair_stats(f"dec:{a_}", b_) for a_ in DECIDER_8AXIS_KEYS for b_ in apriori_nv]
        for lst in (dec_pairs, cross_pairs):
            lst.sort(key=lambda r: -r["synergy_pp"])
        single_f1 = {nme: round(macro_f1(y, single(nme)) * 100, 1) for nme in list(single_cache)}

        # Same-run latencies
        mf_l = np.array([it.model_free_latency_ms for it in valid])
        nv_l = np.array([nvp[i].latency_ms for i in idx_all])
        dec_l = np.array([dec[(ids[i], r)].latency_ms for i in idx_all for r in range(R)])
        dec_w = np.array([dec_wall_ms[(ids[i], r)] for i in idx_all for r in range(R)])
        dec_l0 = np.array([dec[(ids[i], 0)].latency_ms for i in idx_all])

        def lat(a: np.ndarray) -> dict[str, float]:
            return {
                "p50_ms": round(float(np.percentile(a, 50)), 1),
                "mean_ms": round(float(a.mean()), 1),
                "p95_ms": round(float(np.percentile(a, 95)), 1),
            }

        latency = {
            "model_free_cpu": lat(mf_l),
            "local_nvidia": lat(nv_l),
            "decider_api_all_calls": lat(dec_l),
            "decider_wall_with_retries": lat(dec_w),
            "fused_parallel": lat(mf_l + np.maximum(nv_l, dec_l0)),
            "fused_sequential": lat(mf_l + nv_l + dec_l0),
            "decider_total_cost_usd": round(float(sum(dec[(ids[i], r)].cost_usd for i in idx_all for r in range(R))), 6),
            "device": nvp[0].device,
        }

        length_diag = {}
        for d in ds_names:
            m = ds == d
            length_diag[d] = {
                "split": str(sp[m][0]),
                "true": CATEGORIES[int(y[m][0])],
                "n": int(m.sum()),
                "median_chars": float(np.median(nch[m])),
                "min_chars": float(nch[m].min()),
                "max_chars": float(nch[m].max()),
                "frac_ge_8000": round(float((nch[m] >= 8000).mean()), 3),
            }

        results = {
            "experiment": cfg["experiment_name"],
            "n_total": n,
            "n_valid": len(valid),
            "decider_error_calls": errs,
            "dropped_items": dropped,
            "split_counts": counts,
            "repeats": R,
            "bootstrap_reps": reps,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "zero_shot": zero_shot,
            "paired_diff_set_c": paired_c,
            "decider_nondeterminism": {
                "mean_item_sd_per_axis": sd_axis,
                "prediction_agreement_all_repeats_pct": agree,
            },
            "fixed_feature_probes": probe_results,
            "paired_diff_lodo": paired_lodo,
            "lofo": lofo,
            "pairwise_decider": dec_pairs,
            "pairwise_decider_x_nvidia_apriori": cross_pairs,
            "single_feature_lodo_f1": single_f1,
            "latency": latency,
            "length_diagnostics": length_diag,
        }

        preds = []
        for i, it in enumerate(valid):
            preds.append(
                {
                    "item_id": it.item_id,
                    "split_group": it.split_group,
                    "subsource": it.subsource,
                    "true_category": it.true_category,
                    "n_chars": nch[i],
                    "decider_axes_by_repeat": [axes_r[r][i] for r in range(R)],
                    "decider_axes_mean": axes_mean[i],
                    "decider_len_bins_repeat0": dec[(it.item_id, 0)].length_bin_probs,
                    "nvidia_complexity": nvp[i].complexity_features,
                    "nvidia_task_probs": nvp[i].nvidia_task_probs,
                    "zs_pred": {m: CATEGORIES[int(zs_avg[m][i])] for m in zs_avg},
                    "preview": it.decider_window[:140].replace("\n", " "),
                }
            )

        for out_dir in (Path(__file__).parent / "outputs", ARTIFACTS_DIR):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
            with (out_dir / "predictions.jsonl").open("w") as f:
                for r_ in preds:
                    f.write(json.dumps(r_, default=float) + "\n")

        for m_name in ("dec8_with_8k", "dec8_no_length", "dec8_no_length_v2", "fused_50_50", "nv_r0.22", "nv_r0.50"):
            r_m = zero_shot[m_name]
            p_ana.row(
                "methods",
                method=m_name,
                set_c_f1=r_m["set_c"]["f1_avg_axes"],
                set_b_f1=r_m["set_b"]["f1_avg_axes"],
                set_a_f1=r_m["set_a"]["f1_avg_axes"],
                set_c_1call=r_m["set_c"]["f1_single_call_mean"],
            )
        for d_name in ds_names:
            p_ana.row(
                "datasets",
                subsource=d_name,
                split=length_diag[d_name]["split"],
                dec8_8k_acc=zero_shot["dec8_with_8k"]["per_dataset_acc_avg_axes"][d_name],
                dec8_v2_acc=zero_shot["dec8_no_length_v2"]["per_dataset_acc_avg_axes"][d_name],
                nv_acc=zero_shot["nv_r0.22"]["per_dataset_acc_avg_axes"][d_name],
                frac_ge_8k=round(100.0 * length_diag[d_name]["frac_ge_8000"], 1),
            )

        p_ana.step(
            1,
            setc_dec8_8k_f1=zero_shot["dec8_with_8k"]["set_c"]["f1_repeat0"],
            setc_dec8_nolen_f1=zero_shot["dec8_no_length"]["set_c"]["f1_repeat0"],
            setc_dec8_nolen_v2_f1=zero_shot["dec8_no_length_v2"]["set_c"]["f1_repeat0"],
            setc_nv_f1=zero_shot["nv_r0.22"]["set_c"]["f1_repeat0"],
            setc_fused_f1=zero_shot["fused_50_50"]["set_c"]["f1_repeat0"],
            lodo_dec8_f1=probe_results["decider_8axis_8d"]["lodo_f1"],
            lodo_fused_f1=probe_results["fused_33d"]["lodo_f1"],
        )
        p_ana.flush()

    # ---- terminal summary
    print("\n" + "=" * 114)
    print(f"CORRECTED PROTOCOL SUMMARY | valid {len(valid)}/{n} | splits {counts} | Decider repeats={R} | errors={errs}")
    print("=" * 114)
    print("\n--- Strictly zero-shot (rules frozen BEFORE Set C scored). r0 = 1-call Macro-F1 [95% CI]; 1call=mean±sd; avg=3-call avg ---")
    for m in ("nv_r0.50", "nv_r0.22", "dec8_no_length", "dec8_no_length_v2", "dec8_with_8k", "fused_50_50"):
        r_ = zero_shot[m]
        print(
            f"  {m:18s} "
            + " | ".join(
                f"{s}: r0={r_[s]['f1_repeat0']:5.1f} {r_[s]['f1_repeat0_ci95']} (1call {r_[s]['f1_single_call_mean']:.1f}±{r_[s]['f1_single_call_sd']:.1f}, avg={r_[s]['f1_avg_axes']:5.1f})"
                for s in ("set_c", "set_b", "set_a")
            )
        )
    print("\n--- Paired differences on fresh Set C (repeat-0 single-call pp, 95% CI) ---")
    for k, v in paired_c.items():
        print(f"  {k:44s} {v['repeat0_mean_pp']:+5.1f} {v['repeat0_ci95_pp']} {'SIGNIFICANT' if v['repeat0_excludes_zero'] else 'n.s.'} (avg: {v['avg_mean_pp']:+5.1f} {v['avg_ci95_pp']})")
    print("\n--- Per-dataset zero-shot accuracy (avg axes) ---")
    for d in ds_names:
        print(
            f"  {d:15s} [{length_diag[d]['split'][:6]}] n={length_diag[d]['n']:3d} >=8k:{100*length_diag[d]['frac_ge_8000']:4.0f}% | "
            + " ".join(
                f"{m[:10]}={zero_shot[m]['per_dataset_acc_avg_axes'][d]:5.1f}"
                for m in ("nv_r0.22", "dec8_no_length", "dec8_no_length_v2", "dec8_with_8k", "fused_50_50")
            )
        )
    print("\n--- Fixed feature sets: LODO over all datasets and train(A+B)->test(C) ---")
    for k, v in probe_results.items():
        print(f"  {k:22s} d={v['n_features']:2d} LODO={v['lodo_f1']:5.1f} {v['lodo_f1_ci95']} | A+B->C={v['train_AB_test_C_f1']:5.1f} {v['train_AB_test_C_f1_ci95']}")
    for k, v in paired_lodo.items():
        print(f"  paired {k:44s} {v['mean_pp']:+5.1f} {v['ci95_pp']} {'SIGNIFICANT' if v['excludes_zero'] else 'n.s.'}")
    print("\n--- Decider nondeterminism ---")
    print("  mean per-item SD of each axis over repeats:", sd_axis)
    print("  zero-shot prediction identical across all repeats (% of items):", agree)
    print("\n--- LOFO: features whose removal measurably helps/hurts (95% CI excludes 0) ---")
    for nm, rows_lofo in lofo.items():
        print(
            f"  [{nm}] helps:",
            [(r["feature"], r["lofo_drop_pp"]) for r in rows_lofo if r["helps"]],
            "| hurts:",
            [(r["feature"], r["lofo_drop_pp"]) for r in rows_lofo if r["hurts"]],
        )
    print("\n--- Significant pairwise synergies (95% CI > 0) ---")
    print("  Decider pairs:", [(r["a"][4:], r["b"][4:], r["synergy_pp"]) for r in dec_pairs if r["significant"]][:8])
    print("  Decider x NVIDIA(a priori):", [(r["a"][4:], r["b"][3:], r["synergy_pp"]) for r in cross_pairs if r["significant"]][:8])
    print("\n--- Latency (same run) ---")
    for k, v in latency.items():
        print(f"  {k}: {v}")
    print("=" * 114, flush=True)


if __name__ == "__main__":
    main()
