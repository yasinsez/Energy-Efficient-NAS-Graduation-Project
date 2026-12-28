#!/usr/bin/env python3
"""Live BSC MareNostrum 5 H100 multi-model data collector, monitor, and merger.

Tracks all 10 H100 jobs (7 dense target LLMs 2.6B->72B + 3 H100 profilers 0.18B->27B)
running on MareNostrum 5 (acc_ehpc), streams live progress and per-dataset H100 energy
measurements to the experiment run card, syncs completed models to ~/.cache/thesis_bsc_raw,
builds durable merged CSVs + analysis_summary.json, and refreshes experiment-tracker.md.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx

ARTIFACT_DIR = Path(
    "../../results/multi-model-bsc-benchmark"
)
SCORED_PATH = ARTIFACT_DIR / "benchmark_prompts_scored.jsonl"
TRACKER_MD = ARTIFACT_DIR / "experiment-tracker.md"
RAW_CACHE_DIR = Path.home() / ".cache" / "thesis_bsc_raw"

POLL_INTERVAL_S = 60

CATEGORIES = [
    "short_factual_qa",
    "math_reasoning",
    "code_generation",
    "long_context",
    "general_chat_summarization",
]

JOBS_SPEC = [
    # (job_name, result_dir, role, family, params_b, gpus, stage_model_dir, exp_stage_gb, b1_target)
    ("mm_gemma-2-2b-it", "gemma-2-2b-it", "Target LLM", "Gemma-2", 2.6, 1, "gemma-2-2b-it", 4.9, 612),
    ("mm_Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct", "Target LLM", "Llama-3.2", 3.2, 1, "Llama-3.2-3B-Instruct", 6.0, 612),
    ("mm_Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3", "Target LLM", "Mistral", 7.2, 1, "Mistral-7B-Instruct-v0.3", 13.5, 612),
    ("mm_Qwen3.5-9B", "Qwen3.5-9B", "Target LLM", "Qwen3.5", 9.0, 1, None, 0.0, 612),
    ("mm_Qwen3-14B", "Qwen3-14B", "Target LLM", "Qwen3", 14.8, 1, None, 0.0, 612),
    ("mm_Qwen3.5-27B", "Qwen3.5-27B", "Target LLM", "Qwen3.5", 27.0, 2, None, 0.0, 612),
    ("mm_Qwen2.5-72B-Instruct", "Qwen2.5-72B-Instruct", "Target LLM", "Qwen2.5", 72.0, 4, None, 0.0, 612),
    ("profiler_nvidia_deberta", "profiler_nvidia_deberta", "H100 Profiler", "DeBERTa-v3", 0.18, 1, "nvidia-prompt-classifier", 0.71, 1735),
    ("profiler_pplx_decider_flash_v1_3", "profiler_pplx_decider_flash_v1_3", "H100 Profiler", "Decider-Flash", 4.0, 1, "pplx-decider-flash-v1.3", 8.5, 1735),
    ("profiler_pplx_decider_v1_3", "profiler_pplx_decider_v1_3", "H100 Profiler", "Decider-v1.3", 27.0, 1, "pplx-decider-v1.3", 48.5, 1735),
]

REMOTE_PROBE = r"""
ROOT=/gpfs/scratch/YOUR_BSC_PROJECT/multi_model_bench
echo "===SQUEUE==="
squeue -u YOUR_BSC_USER -h -o "%i|%j|%T|%M|%l|%N|%r" 2>/dev/null
echo "===SACCT==="
sacct -u YOUR_BSC_USER --starttime=$(date -d '3 days ago' +%Y-%m-%d 2>/dev/null || date +%Y-%m-%d) -n -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList 2>/dev/null | grep -E "\|(mm_|profiler_)" | grep -v "\.batch\|\.extern"
echo "===MODELS==="
for d in "$ROOT"/models/*; do
  [ -d "$d" ] || continue
  sz=$(du -sb "$d" 2>/dev/null | cut -f1)
  echo "$(basename "$d")|${sz:-0}"
done
echo "===PROGRESS==="
for d in "$ROOT"/results/*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  ds_n=$([ -f "$d/per_dataset_batched.jsonl" ] && wc -l < "$d/per_dataset_batched.jsonl" || echo 0)
  bp_n=$([ -f "$d/per_prompt_batched.jsonl" ] && wc -l < "$d/per_prompt_batched.jsonl" || echo 0)
  b1_n=$([ -f "$d/per_prompt_b1.jsonl" ] && wc -l < "$d/per_prompt_b1.jsonl" || echo 0)
  echo "$name|$ds_n|$bp_n|$b1_n"
done
echo "===DS_SUMMARIES==="
for f in "$ROOT"/results/*/per_dataset_batched.jsonl; do
  [ -f "$f" ] || continue
  echo "@FILE:$(basename "$(dirname "$f")")"
  cat "$f"
done
"""


def probe_bsc() -> dict[str, Any]:
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "bsc-gpp", REMOTE_PROBE],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    sections: dict[str, list[str]] = {}
    cur = None
    for line in raw.splitlines():
        if line.startswith("===") and line.endswith("==="):
            cur = line.strip("=")
            sections[cur] = []
        elif cur is not None:
            sections[cur].append(line)

    sq: dict[str, dict[str, str]] = {}
    for line in sections.get("SQUEUE", []):
        parts = line.split("|")
        if len(parts) >= 7:
            jid, jname, st, el, lim, node, reason = parts[:7]
            sq[jname] = {"job_id": jid, "state": st, "elapsed": el, "limit": lim, "node": node or "-", "reason": reason}

    sa: dict[str, dict[str, str]] = {}
    for line in sections.get("SACCT", []):
        parts = line.split("|")
        if len(parts) >= 6:
            jid, jname, st, ec, el, node = parts[:6]
            prev = sa.get(jname)
            try:
                cur_id = int(jid.split(".")[0])
                prev_id = int(prev["job_id"].split(".")[0]) if prev else -1
            except Exception:
                cur_id, prev_id = 0, -1
            if prev is None or cur_id >= prev_id:
                sa[jname] = {"job_id": jid, "state": st, "exit_code": ec, "elapsed": el, "node": node or "-"}

    mb: dict[str, int] = {}
    for line in sections.get("MODELS", []):
        if "|" in line:
            k, v = line.split("|", 1)
            if v.strip().isdigit():
                mb[k] = int(v.strip())

    pr: dict[str, tuple[int, int, int]] = {}
    for line in sections.get("PROGRESS", []):
        parts = line.split("|")
        if len(parts) == 4 and all(x.strip().isdigit() for x in parts[1:]):
            pr[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))

    ds_rows: dict[str, list[dict[str, Any]]] = {}
    cur_m = None
    for line in sections.get("DS_SUMMARIES", []):
        if line.startswith("@FILE:"):
            cur_m = line.split(":", 1)[1].strip()
            ds_rows[cur_m] = []
        elif cur_m and line.strip().startswith("{"):
            try:
                ds_rows[cur_m].append(json.loads(line))
            except Exception:
                pass

    return {"squeue": sq, "sacct": sa, "models_bytes": mb, "progress": pr, "ds_rows": ds_rows}


def sync_completed_result(rdir: str) -> bool:
    dest = RAW_CACHE_DIR / rdir
    marker = dest / ".synced_complete"
    if marker.exists():
        return False
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "rsync",
            "-ah",
            "--exclude=traces",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=20",
            f"YOUR_BSC_USER@transfer1.bsc.es:/gpfs/scratch/YOUR_BSC_PROJECT/multi_model_bench/results/{rdir}/",
            f"{dest}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    marker.write_text(datetime.datetime.now().isoformat())
    return True


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def eta_squared(values: np.ndarray, labels: list[str]) -> float:
    if len(values) < 2:
        return 0.0
    grand = float(np.mean(values))
    ss_tot = float(np.sum((values - grand) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    buckets: dict[str, list[float]] = defaultdict(list)
    for v, lab in zip(values, labels):
        buckets[lab].append(float(v))
    ss_bet = sum(len(vs) * ((float(np.mean(vs)) - grand) ** 2) for vs in buckets.values())
    return ss_bet / ss_tot


def flatten_profiler(p: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "split_group": p["split_group"],
        "dataset": p["dataset"],
        "true_category": p["true_category"],
        "is_core_612": p["is_core_612"],
        "original_chars": p["original_chars"],
        "exec_chars": p["exec_chars"],
        "zs_nvidia_pred": p.get("zs_nvidia_pred"),
        "zs_decider_8axis_pred": p.get("zs_decider_8axis_pred"),
        "zs_decider_nolen_v2_pred": p.get("zs_decider_nolen_v2_pred"),
        "zs_fused_pred": p.get("zs_fused_pred"),
        "decider_pred_out_arith": p.get("decider_pred_out_arith"),
        "decider_pred_out_geo": p.get("decider_pred_out_geo"),
    }
    for k, v in (p.get("model_free") or {}).items():
        out[f"mf_{k}"] = v
    for k, v in (p.get("decider_8axis") or {}).items():
        out[f"dec_{k}"] = v
    for k, v in (p.get("nvidia_complexity") or {}).items():
        out[f"nv_comp_{k}"] = v
    for k, v in (p.get("nvidia_task_probs") or {}).items():
        out[f"nv_task_{k.lower().replace(' ', '_')}"] = v
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    seen = set(keys)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def merge_and_analyze(scored: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_batched_prompts: list[dict[str, Any]] = []
    all_b1_prompts: list[dict[str, Any]] = []
    all_ds_batched: list[dict[str, Any]] = []
    profiler_summary: dict[str, Any] = {}

    for _, rdir, role, _, params_b, *_ in JOBS_SPEC:
        mdir = RAW_CACHE_DIR / rdir
        if not (mdir / "run_meta.json").exists():
            continue
        if role == "Target LLM":
            bp = load_jsonl(mdir / "per_prompt_batched.jsonl")
            b1 = load_jsonl(mdir / "per_prompt_b1.jsonl")
            ds = load_jsonl(mdir / "per_dataset_batched.jsonl")
            for r in bp:
                p = scored.get(r["item_id"])
                if not p:
                    continue
                all_batched_prompts.append(
                    {
                        "model_label": r["model_label"],
                        "family": r["family"],
                        "param_count_b": r["param_count_b"],
                        "tp_size": r["tp_size"],
                        "batch_size": r["batch_size"],
                        "item_id": r["item_id"],
                        **flatten_profiler(p),
                        "raw_prompt_tokens": r.get("raw_prompt_tokens"),
                        "chars_per_token": r.get("chars_per_token"),
                        "unique_token_ratio": r.get("unique_token_ratio"),
                        "prompt_tokens": r.get("prompt_tokens"),
                        "output_tokens": r.get("output_tokens"),
                        "finish_reason": r.get("finish_reason"),
                    }
                )
            for r in b1:
                p = scored.get(r["item_id"])
                if not p:
                    continue
                all_b1_prompts.append(
                    {
                        "model_label": r["model_label"],
                        "family": r["family"],
                        "param_count_b": r["param_count_b"],
                        "tp_size": r["tp_size"],
                        "batch_size": 1,
                        "item_id": r["item_id"],
                        **flatten_profiler(p),
                        "raw_prompt_tokens": r.get("raw_prompt_tokens"),
                        "chars_per_token": r.get("chars_per_token"),
                        "unique_token_ratio": r.get("unique_token_ratio"),
                        "prompt_tokens": r.get("prompt_tokens"),
                        "output_tokens": r.get("output_tokens"),
                        "finish_reason": r.get("finish_reason"),
                        "total_latency_ms": r.get("total_latency_ms"),
                        "tpot_ms": r.get("tpot_ms"),
                        "gpu_energy_j": r.get("gpu_energy_j"),
                        "gpu_avg_power_w": r.get("gpu_avg_power_w"),
                        "gpu_peak_power_w": r.get("gpu_peak_power_w"),
                        "gpu_mj_per_output_token": r.get("gpu_mj_per_output_token"),
                        "gpu_peak_mem_mb": r.get("gpu_peak_mem_mb"),
                        "gpu_avg_util_pct": r.get("gpu_avg_util_pct"),
                        "energy_source": r.get("energy_source"),
                    }
                )
            for r in ds:
                all_ds_batched.append(
                    {k: v for k, v in r.items() if k not in ("per_gpu_avg_power_w", "per_gpu_hw_energy_j", "trace_file")}
                )
        else:
            b1 = load_jsonl(mdir / "per_prompt_b1.jsonl")
            ds = load_jsonl(mdir / "per_dataset_batched.jsonl")
            if b1:
                yt = [r["true_category"] for r in b1]
                yp = [r["zs_pred"] for r in b1]
                profiler_summary[rdir] = {
                    "param_count_b": params_b,
                    "n_b1": len(b1),
                    "all18_acc": round(float(accuracy_score(yt, yp)) * 100.0, 2),
                    "all18_macro_f1": round(float(f1_score(yt, yp, average="macro", labels=CATEGORIES)) * 100.0, 2),
                    "b1_median_latency_ms": round(float(np.median([r["latency_ms"] for r in b1])), 2),
                    "b1_median_energy_mj": round(float(np.median([r["gpu_energy_mj"] for r in b1])), 2),
                    "b1_median_power_w": round(float(np.median([r["gpu_avg_power_w"] for r in b1])), 1),
                    "batched_mean_ms_per_prompt": round(float(np.mean([r["ms_per_prompt"] for r in ds])), 2) if ds else None,
                    "batched_mean_mj_per_prompt": round(float(np.mean([r["mj_per_prompt"] for r in ds])), 2) if ds else None,
                }

    write_csv(ARTIFACT_DIR / "multi_model_per_prompt_batched.csv", all_batched_prompts)
    write_csv(ARTIFACT_DIR / "multi_model_per_prompt_b1.csv", all_b1_prompts)
    write_csv(ARTIFACT_DIR / "multi_model_per_dataset_batched.csv", all_ds_batched)

    summary: dict[str, Any] = {
        "updated_at": datetime.datetime.now().isoformat(),
        "n_scored_prompts": len(scored),
        "n_batched_prompt_rows": len(all_batched_prompts),
        "n_b1_prompt_rows": len(all_b1_prompts),
        "n_dataset_batched_rows": len(all_ds_batched),
        "classification_18ds": {},
        "per_model_summary": {},
        "h100_profilers": profiler_summary,
        "cross_model_output_length_spearman": {},
    }

    scored_list = list(scored.values())
    for sname, subset in [
        ("all_18ds", scored_list),
        ("set_a", [r for r in scored_list if r["split_group"] == "set_a"]),
        ("set_b_ood", [r for r in scored_list if r["split_group"] == "set_b_ood"]),
        ("set_c_test", [r for r in scored_list if r["split_group"] == "set_c_test"]),
    ]:
        cls_res = {}
        for cname, key in [
            ("nvidia_deberta_zs", "zs_nvidia_pred"),
            ("decider_8axis_zs", "zs_decider_8axis_pred"),
            ("decider_8axis_nolen_v2", "zs_decider_nolen_v2_pred"),
            ("fused_50_50_zs", "zs_fused_pred"),
        ]:
            valid = [r for r in subset if r.get(key) is not None]
            if not valid:
                continue
            yt = [r["true_category"] for r in valid]
            yp = [r[key] for r in valid]
            cls_res[cname] = {
                "n": len(valid),
                "acc": round(float(accuracy_score(yt, yp)) * 100.0, 2),
                "macro_f1": round(float(f1_score(yt, yp, average="macro", labels=CATEGORIES)) * 100.0, 2),
            }
        summary["classification_18ds"][sname] = cls_res

    by_m_bp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_batched_prompts:
        by_m_bp[r["model_label"]].append(r)
    by_m_b1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_b1_prompts:
        by_m_b1[r["model_label"]].append(r)

    for mlabel in sorted(by_m_bp.keys(), key=lambda m: by_m_bp[m][0]["param_count_b"]):
        bprows = by_m_bp[mlabel]
        b1rows = by_m_b1.get(mlabel, [])
        info: dict[str, Any] = {
            "family": bprows[0]["family"],
            "param_count_b": bprows[0]["param_count_b"],
            "tp_size": bprows[0]["tp_size"],
            "n_batched": len(bprows),
            "n_b1": len(b1rows),
            "median_out_tokens": round(float(np.median([r["output_tokens"] for r in bprows])), 1),
            "mean_out_tokens": round(float(np.mean([r["output_tokens"] for r in bprows])), 1),
        }
        valid_len = [r for r in bprows if r.get("decider_pred_out_arith") is not None]
        if len(valid_len) > 10:
            rho_all = float(spearmanr([r["decider_pred_out_arith"] for r in valid_len], [r["output_tokens"] for r in valid_len]).statistic)
            by_d: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in valid_len:
                by_d[r["dataset"]].append(r)
            ds_rhos = []
            for drows in by_d.values():
                if len(drows) >= 10:
                    rh = spearmanr([x["decider_pred_out_arith"] for x in drows], [x["output_tokens"] for x in drows]).statistic
                    if not math.isnan(rh):
                        ds_rhos.append(float(rh))
            info["decider_len_spearman_all"] = round(rho_all, 4)
            info["decider_len_spearman_within_ds_mean"] = round(float(np.mean(ds_rhos)), 4) if ds_rhos else None

        if len(b1rows) > 20:
            log_e = np.log10(np.maximum(1e-3, np.array([r["gpu_energy_j"] for r in b1rows], dtype=float)))
            log_lat = np.log10(np.maximum(1.0, np.array([r["total_latency_ms"] for r in b1rows], dtype=float)))
            log_out = np.log10(np.maximum(1.0, np.array([r["output_tokens"] for r in b1rows], dtype=float)))
            info["b1_median_energy_j"] = round(float(np.median([r["gpu_energy_j"] for r in b1rows])), 2)
            info["b1_median_mj_per_tok"] = round(float(np.median([r["gpu_mj_per_output_token"] for r in b1rows])), 1)
            info["b1_median_power_w"] = round(float(np.median([r["gpu_avg_power_w"] for r in b1rows])), 1)
            info["b1_median_tpot_ms"] = round(float(np.median([r["tpot_ms"] for r in b1rows])), 2)
            sep = {}
            for gname, gkey in [
                ("true_category", "true_category"),
                ("decider_8axis_zs", "zs_decider_8axis_pred"),
                ("nvidia_deberta_zs", "zs_nvidia_pred"),
            ]:
                labs = [str(r.get(gkey) or "unknown") for r in b1rows]
                sep[gname] = {
                    "eta2_log_energy_j": round(eta_squared(log_e, labs), 4),
                    "eta2_log_latency_ms": round(eta_squared(log_lat, labs), 4),
                    "eta2_log_output_tokens": round(eta_squared(log_out, labs), 4),
                }
            info["workload_separation_eta2"] = sep
        summary["per_model_summary"][mlabel] = info

    mlist = list(summary["per_model_summary"].keys())
    out_maps = {m: {r["item_id"]: r["output_tokens"] for r in by_m_bp[m]} for m in mlist}
    for m1 in mlist:
        summary["cross_model_output_length_spearman"][m1] = {}
        for m2 in mlist:
            common = sorted(set(out_maps[m1].keys()) & set(out_maps[m2].keys()))
            if len(common) > 10:
                rh = float(spearmanr([out_maps[m1][i] for i in common], [out_maps[m2][i] for i in common]).statistic)
                summary["cross_model_output_length_spearman"][m1][m2] = round(rh, 4)

    tmp = (ARTIFACT_DIR / "analysis_summary.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp.replace(ARTIFACT_DIR / "analysis_summary.json")
    return summary


def write_tracker_md(data: dict[str, Any], summary: dict[str, Any] | None) -> None:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sq, sa, mb, pr, ds_rows = data["squeue"], data["sacct"], data["models_bytes"], data["progress"], data["ds_rows"]
    n_comp = n_run = n_pend = n_stage = 0
    rows_md = []
    for jname, rdir, role, fam, params_b, gpus, sdir, exp_gb, b1_t in JOBS_SPEC:
        info = sq.get(jname) or sa.get(jname)
        ds_n, bp_n, b1_n = pr.get(rdir, (0, 0, 0))
        if info:
            st, jid, el, node = info["state"], info["job_id"], info["elapsed"], info.get("node", "-")
            if st == "COMPLETED":
                n_comp += 1; badge = "COMPLETED"
            elif st == "RUNNING":
                n_run += 1; badge = f"RUNNING ({node})"
            elif st == "PENDING":
                n_pend += 1; badge = "PENDING (acc_ehpc)"
            else:
                badge = st
        else:
            n_stage += 1; jid = "—"; el = "—"
            if sdir and sdir in mb:
                badge = f"UPLOADING ({mb[sdir]/1e9:.2f} / {exp_gb:.1f} GB)"
            else:
                badge = f"QUEUED FOR UPLOAD ({exp_gb:.1f} GB)"
        prog = (
            f"Batched: {ds_n}/18 ds ({bp_n}/1735) · B=1: {b1_n}/{b1_t}"
            if role == "Target LLM"
            else f"B=1: {b1_n}/{b1_t} · Batched: {ds_n}/18 ds"
        )
        rows_md.append(f"| `{rdir}` | {role} | {fam} ({params_b}B) | {gpus}× H100 | `{jid}` | **{badge}** | `{el}` | {prog} |")

    lines = [
        "# Multi-Model BSC H100 Workload Profiling — Live Experiment Tracker",
        "",
        "> [!NOTE]",
        f"> **Last refreshed:** `{now_str}` (updated every 60 s by the live Experiment run).  ",
        f"> **Overall status:** **{n_comp}/10 completed** · **{n_run} running** · **{n_pend} queued on `acc_ehpc`** · **{n_stage} staging to BSC**.",
        "",
        "## 1. Live Pipeline Status (7 Dense Target LLMs + 3 H100 Profilers)",
        "",
        "| Model / Profiler | Role | Family (Size) | Allocation | Slurm Job | Status | Elapsed | Measured Progress |",
        "|---|---|---|---|---|---|---|---|",
        *rows_md,
        "",
        "## 2. Pre-Execution Benchmark Scoring (Completed, $N = 1,735$ Across 18 Datasets)",
        "",
        "All **1,735 prompts** (100/dataset across 17 datasets + 35 unique `qmsum` meetings) are scored in [`benchmark_prompts_scored.jsonl`](benchmark_prompts_scored.jsonl): **Decider 8-Axis 95.7% Macro-F1** (Set C: **99.2%**, Set B OOD: **95.1%**) vs. **NVIDIA DeBERTa-v3 85.2% Macro-F1** (Set C: **91.1%**, Set B OOD: **72.2%**).",
        "",
        "## 3. Cross-Model H100 Hardware Separation (Auto-Populated as Models Complete)",
        "",
    ]
    if summary and summary.get("per_model_summary"):
        lines.extend([
            "| Model | Params | B=1 Med Energy (J) | B=1 Med mJ/tok | B=1 Med Power (W) | B=1 Med TPOT (ms) | Decider Length $\\rho$ (Within-DS) | $\\eta^2$ Energy (True / Decider / DeBERTa) |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for m, inf in summary["per_model_summary"].items():
            sep = inf.get("workload_separation_eta2") or {}
            sep_s = (
                f"`{sep['true_category']['eta2_log_energy_j']:.3f}` / "
                f"`{sep['decider_8axis_zs']['eta2_log_energy_j']:.3f}` / "
                f"`{sep['nvidia_deberta_zs']['eta2_log_energy_j']:.3f}`"
                if sep
                else "*(B=1 pending)*"
            )
            lines.append(
                f"| `{m}` | {inf['param_count_b']}B | {inf.get('b1_median_energy_j', '—')} | "
                f"{inf.get('b1_median_mj_per_tok', '—')} | {inf.get('b1_median_power_w', '—')} | "
                f"{inf.get('b1_median_tpot_ms', '—')} | {inf.get('decider_len_spearman_within_ds_mean', '—')} | {sep_s} |"
            )
        lines.append("")
        lines.append("Deliverables: [`multi_model_per_prompt_batched.csv`](multi_model_per_prompt_batched.csv), [`multi_model_per_prompt_b1.csv`](multi_model_per_prompt_b1.csv), [`multi_model_per_dataset_batched.csv`](multi_model_per_dataset_batched.csv), [`analysis_summary.json`](analysis_summary.json).")
        lines.append("")
    else:
        lines.append("*Waiting for the first full model to complete and sync.*")
        lines.append("")

    if summary and summary.get("h100_profilers"):
        lines.extend([
            "## 4. H100 Profiler Latency & Profiling Energy Overhead",
            "",
            "| Profiler (on MN5 H100) | Params | All-18 Macro-F1 (Acc) | B=1 Med Latency (ms) | B=1 Med Energy (mJ) | Batched ms/prompt | Batched mJ/prompt |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for p_name, pinf in summary["h100_profilers"].items():
            lines.append(
                f"| `{p_name}` | {pinf['param_count_b']}B | {pinf['all18_macro_f1']}% ({pinf['all18_acc']}%) | "
                f"{pinf['b1_median_latency_ms']} | {pinf['b1_median_energy_mj']} | "
                f"{pinf.get('batched_mean_ms_per_prompt', '—')} | {pinf.get('batched_mean_mj_per_prompt', '—')} |"
            )
        lines.append("")

    llm_ds_models = [rdir for _, rdir, role, *_ in JOBS_SPEC if role == "Target LLM" and ds_rows.get(rdir)]
    if llm_ds_models:
        lines.extend(["## 5. Live Batched H100 Measurements (`B = 32`, Hardware NVML Counters)", ""])
        for m in llm_ds_models:
            mrows = sorted(ds_rows[m], key=lambda x: (x.get("true_category", ""), x.get("dataset", "")))
            lines.extend([
                f"### `{m}` ({len(mrows)}/18 datasets measured)",
                "",
                "| Task Class | Dataset | $N$ | Mean $L_{\\text{in}}$ | Mean $L_{\\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for r in mrows:
                lines.append(
                    f"| `{r['true_category']}` | `{r['dataset']}` | {r['num_prompts']} | "
                    f"{r['mean_input_tokens']:.0f} | {r['mean_output_tokens']:.0f} | "
                    f"{r['duration_s']:.1f} | {r['throughput_out_tok_s']:.0f} | "
                    f"{r['gpu_avg_power_w']:.0f} ({r['gpu_peak_power_w']:.0f}) | "
                    f"**{r['gpu_mj_per_output_token']:.1f}** | {r['gpu_j_per_request']:.1f} |"
                )
            lines.append("")

    tmp = TRACKER_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(TRACKER_MD)


def main() -> None:
    orx.plan(
        [
            {"phase": "collect_bsc_h100", "of": 1000, "unit": "units"},
            {"phase": "merge_and_analyze", "of": 1, "unit": "report"},
        ]
    )

    scored_rows = load_jsonl(SCORED_PATH)
    scored = {r["item_id"]: r for r in scored_rows}
    print(f"[init] Loaded {len(scored)} pre-scored 18-dataset prompts from {SCORED_PATH}", flush=True)

    # Precompute baseline 18-dataset zero-shot F1 for headline context
    yt_all = [r["true_category"] for r in scored_rows]
    dec_f1_all18 = round(float(f1_score(yt_all, [r["zs_decider_8axis_pred"] for r in scored_rows], average="macro", labels=CATEGORIES)) * 100.0, 2)
    nv_f1_all18 = round(float(f1_score(yt_all, [r["zs_nvidia_pred"] for r in scored_rows], average="macro", labels=CATEGORIES)) * 100.0, 2)
    print(f"[init] N={len(scored_rows)} All-18 Zero-Shot Macro-F1: Decider={dec_f1_all18}%, NVIDIA={nv_f1_all18}%", flush=True)

    seen_ds_keys: set[tuple[str, str]] = set()
    emitted_completed_models: set[str] = set()
    summary: dict[str, Any] | None = None
    best_units = 0

    run = orx.progress(total=1000, unit="units", phase="collect_bsc_h100")

    while True:
        try:
            data = probe_bsc()
        except Exception as exc:
            print(f"[poll] Transient SSH error: {exc}; retrying in {POLL_INTERVAL_S}s", flush=True)
            time.sleep(POLL_INTERVAL_S)
            continue

        sq, sa, mb, pr, ds_rows = data["squeue"], data["sacct"], data["models_bytes"], data["progress"], data["ds_rows"]

        # Emit newly observed batched dataset rows (once per model x dataset)
        for _, rdir, role, *_ in JOBS_SPEC:
            if role != "Target LLM":
                continue
            for r in sorted(ds_rows.get(rdir, []), key=lambda x: x.get("dataset", "")):
                key = (rdir, str(r["dataset"]))
                if key not in seen_ds_keys:
                    seen_ds_keys.add(key)
                    run.row(
                        "batched_datasets",
                        model=rdir,
                        dataset=str(r["dataset"]),
                        true_class=str(r["true_category"]),
                        mean_out_tok=round(float(r["mean_output_tokens"]), 1),
                        avg_power_w=round(float(r["gpu_avg_power_w"]), 1),
                        mj_per_tok=round(float(r["gpu_mj_per_output_token"]), 2),
                        j_per_req=round(float(r["gpu_j_per_request"]), 2),
                    )

        # Compute live progress units (0..1000 across 10 jobs) and sync completed jobs
        n_completed = 0
        n_running = 0
        n_failed = 0
        tot_batched_ds = 0
        tot_b1 = 0
        units_acc = 0.0
        newly_synced = False

        for jname, rdir, role, _, params_b, _, sdir, exp_gb, b1_target in JOBS_SPEC:
            sq_info = sq.get(jname)
            sa_info = sa.get(jname)
            ds_n, _, b1_n = pr.get(rdir, (0, 0, 0))
            tot_batched_ds += min(18, ds_n)
            tot_b1 += min(b1_target, b1_n)

            if sa_info and sa_info["state"] == "COMPLETED" and not sq_info:
                n_completed += 1
                units_acc += 100.0
                try:
                    if sync_completed_result(rdir):
                        newly_synced = True
                        print(f"[sync] Pulled completed BSC results for {rdir}", flush=True)
                except Exception as exc:
                    print(f"[sync] Retryable rsync error for {rdir}: {exc}", flush=True)
            else:
                if sq_info:
                    if sq_info["state"] == "RUNNING":
                        n_running += 1
                    units_acc += 10.0  # staged & submitted
                elif sdir and sdir in mb and exp_gb > 0:
                    units_acc += min(9.0, 9.0 * (mb[sdir] / (exp_gb * 1e9)))
                elif sa_info and sa_info["state"] in ("FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL"):
                    n_failed += 1
                units_acc += 45.0 * min(1.0, ds_n / 18.0) + 45.0 * min(1.0, b1_n / float(b1_target))

        if newly_synced or (summary is None and any((RAW_CACHE_DIR / rdir / "run_meta.json").exists() for _, rdir, *_ in JOBS_SPEC)):
            summary = merge_and_analyze(scored)

        # Emit completed_models rows once per newly merged completed model/profiler
        if summary:
            for m, inf in summary.get("per_model_summary", {}).items():
                if m not in emitted_completed_models:
                    emitted_completed_models.add(m)
                    sep = inf.get("workload_separation_eta2") or {}
                    run.row(
                        "completed_models",
                        model=m,
                        params_b=float(inf["param_count_b"]),
                        med_energy_j=float(inf.get("b1_median_energy_j") or 0.0),
                        med_mj_tok=float(inf.get("b1_median_mj_per_tok") or 0.0),
                        decider_len_rho=float(inf.get("decider_len_spearman_within_ds_mean") or 0.0),
                        eta2_decider=float((sep.get("decider_8axis_zs") or {}).get("eta2_log_energy_j") or 0.0),
                        eta2_deberta=float((sep.get("nvidia_deberta_zs") or {}).get("eta2_log_energy_j") or 0.0),
                    )
            for pname, pinf in summary.get("h100_profilers", {}).items():
                if pname not in emitted_completed_models:
                    emitted_completed_models.add(pname)
                    run.row(
                        "completed_models",
                        model=pname,
                        params_b=float(pinf["param_count_b"]),
                        med_energy_j=round(float(pinf["b1_median_energy_mj"]) / 1000.0, 4),
                        med_mj_tok=float(pinf["b1_median_energy_mj"]),
                        decider_len_rho=0.0,
                        eta2_decider=round(float(pinf["all18_macro_f1"]) / 100.0, 4),
                        eta2_deberta=round(float(pinf["all18_acc"]) / 100.0, 4),
                    )

        write_tracker_md(data, summary)

        # Aggregate live cross-model separation metrics across completed LLMs
        step_metrics: dict[str, Any] = {
            "models_completed": n_completed,
            "models_running": n_running,
            "batched_ds_done": tot_batched_ds,
            "b1_prompts_done": tot_b1,
            "decider_all18_f1": dec_f1_all18,
            "deberta_all18_f1": nv_f1_all18,
        }
        if summary and summary.get("per_model_summary"):
            e_dec, e_nv, e_true, l_rhos = [], [], [], []
            for inf in summary["per_model_summary"].values():
                sep = inf.get("workload_separation_eta2") or {}
                if sep:
                    e_dec.append(sep["decider_8axis_zs"]["eta2_log_energy_j"])
                    e_nv.append(sep["nvidia_deberta_zs"]["eta2_log_energy_j"])
                    e_true.append(sep["true_category"]["eta2_log_energy_j"])
                if inf.get("decider_len_spearman_within_ds_mean") is not None:
                    l_rhos.append(inf["decider_len_spearman_within_ds_mean"])
            if e_dec:
                step_metrics["decider_eta2_energy"] = round(float(np.mean(e_dec)), 4)
                step_metrics["deberta_eta2_energy"] = round(float(np.mean(e_nv)), 4)
                step_metrics["true_eta2_energy"] = round(float(np.mean(e_true)), 4)
            if l_rhos:
                step_metrics["decider_len_rho"] = round(float(np.mean(l_rhos)), 4)

        best_units = max(best_units, min(1000, int(round(units_acc))))
        run.step(best_units, **step_metrics)
        print(
            f"[poll] units={best_units}/1000 | done={n_completed}/10 run={n_running} fail={n_failed} | "
            f"batched_ds={tot_batched_ds}/180 b1={tot_b1}",
            flush=True,
        )

        if n_completed >= len(JOBS_SPEC):
            break
        time.sleep(POLL_INTERVAL_S)

    # Final merge & report stage
    with run.phase("merge_and_analyze", total=1, unit="report") as p:
        final_summary = merge_and_analyze(scored)
        final_data = probe_bsc()
        write_tracker_md(final_data, final_summary)
        final_metrics: dict[str, Any] = {
            "models_completed": len(JOBS_SPEC),
            "decider_all18_f1": dec_f1_all18,
            "deberta_all18_f1": nv_f1_all18,
        }
        e_dec = [inf["workload_separation_eta2"]["decider_8axis_zs"]["eta2_log_energy_j"] for inf in final_summary["per_model_summary"].values() if inf.get("workload_separation_eta2")]
        e_nv = [inf["workload_separation_eta2"]["nvidia_deberta_zs"]["eta2_log_energy_j"] for inf in final_summary["per_model_summary"].values() if inf.get("workload_separation_eta2")]
        e_true = [inf["workload_separation_eta2"]["true_category"]["eta2_log_energy_j"] for inf in final_summary["per_model_summary"].values() if inf.get("workload_separation_eta2")]
        l_rhos = [inf["decider_len_spearman_within_ds_mean"] for inf in final_summary["per_model_summary"].values() if inf.get("decider_len_spearman_within_ds_mean") is not None]
        if e_dec:
            final_metrics["decider_eta2_energy"] = round(float(np.mean(e_dec)), 4)
            final_metrics["deberta_eta2_energy"] = round(float(np.mean(e_nv)), 4)
            final_metrics["true_eta2_energy"] = round(float(np.mean(e_true)), 4)
        if l_rhos:
            final_metrics["decider_len_rho"] = round(float(np.mean(l_rhos)), 4)
        p.step(1, **final_metrics)
        print("[FINAL SUMMARY]", flush=True)
        print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
