#!/usr/bin/env python3
"""Stage 1 Qwen3-14B (1x H100 64GB) BSC MareNostrum 5 Orchestrator, Monitor, Accuracy Scorer & Merger.

4-phase resumable pipeline executed via `orx exp run`:
  1. build_and_probe:
     - Builds local 14-dataset ground-truth JSONL + Workload #9 (qmsum_shared_prefix, 70 KB gz).
     - Uploads lightweight scripts & Workload #9 (<150 KB total) to /gpfs/scratch/YOUR_BSC_PROJECT/stage1_qwen3_14b/.
     - Tests Slurm --gpu-freq permission and submits 1 short acc_debug 1xH100 probe job verifying every
       Stage 1 vLLM/compiler/precision/scheduler knob and scoring Workload #9 with DeBERTa-v3 + Decider-4B.
  2. generate_doe_and_submit:
     - Reads verified capability_matrix.json, generates legal Stage 1 DOE (96 train + 24 blind + 16 stability),
       uploads stage1_configs.json (~30 KB), and submits 11 parallel fast-backfill 1xH100 jobs on acc_ehpc.
  3. collect_bsc_stage1:
     - Monitors all 11 BSC jobs every 60s (resilient to temporary mobile-data SSH drops), syncs tiny
       shard result JSONLs live, streams progress/rows/metrics, and updates experiment-tracker.md.
  4. score_accuracy_and_export:
     - Syncs compressed generated outputs via rsync -az, runs deterministic offline CPU Layer 1 + Layer 2
       accuracy & BF16-drift evaluation, joins reused mf_*/tok_*/deb_*/dec4b_* features, and writes final
       durable CSV/JSON/Markdown artifacts to artifacts/stage1-qwen3-14b-knobs/.
"""

from __future__ import annotations

import collections
import csv
import datetime
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orx_run as orx
from decider_eval.stage1_accuracy import (
    load_ground_truth_map,
    load_prompt_outputs,
    score_dataset_outputs,
)
from decider_eval.stage1_assets import (
    ALL_STAGE1_DATASETS,
    BLIND_HOLDOUT_DATASETS,
    DATASET_GROUP_MAP,
    PREV_ARTIFACT_DIR,
    STAGE1_ARTIFACT_DIR,
    TRAIN_DATASETS,
    build_stage1_assets,
)
from decider_eval.stage1_doe import KNOB_ORDER, generate_stage1_doe, write_doe_files

BSC_HOST = "bsc-gpp"
REMOTE_ROOT = "/gpfs/scratch/YOUR_BSC_PROJECT/stage1_qwen3_14b"
PREV_REMOTE_ROOT = "/gpfs/scratch/YOUR_BSC_PROJECT/multi_model_bench"
QWEN14_REMOTE_MODEL = "/gpfs/projects/YOUR_BSC_PROJECT/my_volume/lm-evaluation-harness/Qwen3-14B"
VLLM_SIF = "/gpfs/scratch/shared/ai-hub/singularity_images/vllm/vllm-v0.28.0-cu130-official-ray-support.sif"

LOCAL_SYNC_DIR = Path.home() / ".cache" / "thesis_bsc_stage1"
TRACKER_MD = STAGE1_ARTIFACT_DIR / "experiment-tracker.md"
POLL_INTERVAL_S = 60

SBATCH_HEADER_COMMON = """set -uo pipefail
module load singularity/4.1.5

# Clear GPP login-node Intel/UCX compiler env inherited via sbatch --export=ALL
unset CC CXX FC F77 F90 CFLAGS CXXFLAGS LDFLAGS CPLUS_INCLUDE_PATH C_INCLUDE_PATH LD_LIBRARY_PATH
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export NCCL_CUMEM_ENABLE=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LC_ALL=C
export LANG=C.UTF-8
"""


def ssh_run(cmd: str, timeout_s: int = 45, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=15",
            BSC_HOST,
            cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=check,
    )


def rsync_push(local_path: Path, remote_dest: str, timeout_s: int = 90) -> None:
    subprocess.run(
        ["rsync", "-az", str(local_path), f"{BSC_HOST}:{remote_dest}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def rsync_pull(remote_src: str, local_dest: Path, timeout_s: int = 300) -> None:
    local_dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", f"{BSC_HOST}:{remote_src}", str(local_dest) + "/"],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def ssh_retry(fn, label: str, max_attempts: int = 999999):
    """Retry transient SSH/rsync drops (e.g. brief mobile-data disconnect) without aborting."""
    backoff = 20
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as e:
            if attempt >= max_attempts:
                raise
            print(f"[SSH retry {attempt}] {label}: {e} — sleeping {backoff}s", flush=True)
            time.sleep(backoff)
            backoff = min(120, int(backoff * 1.5))


def test_slurm_gpu_freq() -> tuple[bool, str]:
    """Quick 1s Slurm --test-only check for --gpu-freq permission on acc."""
    cmd = (
        "sbatch --test-only --account=YOUR_BSC_PROJECT --partition=acc --qos=acc_debug "
        "--nodes=1 --ntasks=1 --cpus-per-task=20 --gres=gpu:1 --time=00:05:00 "
        "--gpu-freq=1200 --wrap='hostname' 2>&1"
    )
    proc = ssh_run(cmd, timeout_s=30, check=False)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    ok = proc.returncode == 0 and ("to start at" in out.lower() or "allocation" in out.lower())
    return ok, out[-300:]


def build_probe_sbatch(qos: str = "acc_debug") -> str:
    return f"""#!/bin/bash
#SBATCH --job-name=s1_probe
#SBATCH --account=YOUR_BSC_PROJECT
#SBATCH --partition=acc
#SBATCH --qos={qos}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output={REMOTE_ROOT}/logs/s1_probe_%j.log
#SBATCH --error={REMOTE_ROOT}/logs/s1_probe_%j.log

{SBATCH_HEADER_COMMON}
export VLLM_CACHE_ROOT={REMOTE_ROOT}/vllm_cache/probe
export TORCHINDUCTOR_CACHE_DIR={REMOTE_ROOT}/inductor_cache/probe
export TRITON_CACHE_DIR={REMOTE_ROOT}/triton_cache/probe

echo "=== START s1_probe host=$(hostname) gpus=$(nvidia-smi -L | wc -l) time=$(date -Is) ==="
singularity exec --nv \\
  -B /gpfs/projects/YOUR_BSC_PROJECT:/gpfs/projects/YOUR_BSC_PROJECT \\
  -B /gpfs/scratch/YOUR_BSC_PROJECT:/gpfs/scratch/YOUR_BSC_PROJECT \\
  "{VLLM_SIF}" \\
  python3 "{REMOTE_ROOT}/bsc_stage1_probe.py" \\
    --model "{QWEN14_REMOTE_MODEL}" \\
    --sp-prompts-gz "{REMOTE_ROOT}/data/qmsum_shared_prefix_100.jsonl.gz" \\
    --output-dir "{REMOTE_ROOT}/probe" \\
    --profilers-script "{PREV_REMOTE_ROOT}/collect_bsc_profilers.py" \\
    --models-root "{PREV_REMOTE_ROOT}/models"
rc=$?
echo "=== END s1_probe exit=$rc time=$(date -Is) ==="
exit $rc
"""


def build_worker_sbatch(job_name: str, pool: str, shard_idx: int, walltime: str) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account=YOUR_BSC_PROJECT
#SBATCH --partition=acc
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time={walltime}
#SBATCH --output={REMOTE_ROOT}/logs/{job_name}_%j.log
#SBATCH --error={REMOTE_ROOT}/logs/{job_name}_%j.log

{SBATCH_HEADER_COMMON}

echo "=== START {job_name} host=$(hostname) gpus=$(nvidia-smi -L | wc -l) time=$(date -Is) ==="
singularity exec --nv \\
  -B /gpfs/projects/YOUR_BSC_PROJECT:/gpfs/projects/YOUR_BSC_PROJECT \\
  -B /gpfs/scratch/YOUR_BSC_PROJECT:/gpfs/scratch/YOUR_BSC_PROJECT \\
  "{VLLM_SIF}" \\
  python3 "{REMOTE_ROOT}/bsc_stage1_worker.py" \\
    --pool "{pool}" \\
    --shard-idx "{shard_idx}" \\
    --configs-json "{REMOTE_ROOT}/stage1_configs.json" \\
    --cap-json "{REMOTE_ROOT}/probe/capability_matrix.json" \\
    --model "{QWEN14_REMOTE_MODEL}" \\
    --base-prompts-gz "{PREV_REMOTE_ROOT}/data/bsc_prompts_1735.jsonl.gz" \\
    --sp-prompts-gz "{REMOTE_ROOT}/data/qmsum_shared_prefix_100.jsonl.gz" \\
    --output-dir "{REMOTE_ROOT}"
rc=$?
echo "=== END {job_name} exit=$rc time=$(date -Is) ==="
exit $rc
"""


def query_bsc_jobs(prefix: str = "s1_") -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    cmd = f"""
echo "===SQUEUE==="
squeue -u YOUR_BSC_USER -h -o "%i|%j|%T|%M|%l|%N|%r" 2>/dev/null
echo "===SACCT==="
sacct -u YOUR_BSC_USER --starttime=$(date -d '4 days ago' +%Y-%m-%d 2>/dev/null || date +%Y-%m-%d) -n -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList 2>/dev/null | grep "|{prefix}" | grep -v "\\.batch\\|\\.extern"
echo "===COUNTS==="
for f in {REMOTE_ROOT}/results/*.jsonl; do
  [ -f "$f" ] || continue
  echo "$(basename "$f")|$(wc -l < "$f")"
done
"""
    raw = ssh_run(cmd, timeout_s=35, check=True).stdout
    sec: dict[str, list[str]] = collections.defaultdict(list)
    cur = None
    for ln in raw.splitlines():
        if ln.startswith("===") and ln.endswith("==="):
            cur = ln.strip("=")
        elif cur:
            sec[cur].append(ln)

    sq: dict[str, dict[str, str]] = {}
    for ln in sec["SQUEUE"]:
        parts = ln.split("|")
        if len(parts) >= 7 and parts[1].startswith(prefix):
            sq[parts[1]] = {
                "job_id": parts[0],
                "state": parts[2],
                "elapsed": parts[3],
                "limit": parts[4],
                "node": parts[5] or "-",
                "reason": parts[6],
            }

    sa: dict[str, dict[str, str]] = {}
    for ln in sec["SACCT"]:
        parts = ln.split("|")
        if len(parts) >= 6 and parts[1].startswith(prefix):
            sa[parts[1]] = {
                "job_id": parts[0],
                "state": parts[2],
                "exit_code": parts[3],
                "elapsed": parts[4],
                "node": parts[5] or "-",
            }
    return sq, sa


def aggregate_qmsum_sp_features(
    sp_prompts_gz: Path,
    probe_local_dir: Path,
) -> dict[str, Any]:
    """Compute dataset-level reused feature dict for qmsum_shared_prefix matching dataset_master_table.csv."""
    import gzip

    prompts = []
    with gzip.open(sp_prompts_gz, "rt", encoding="utf-8") as gz:
        for ln in gz:
            if ln.strip():
                prompts.append(json.loads(ln))

    def _agg(vals: list[float]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return None, None
        return round(statistics.mean(clean), 4), round(statistics.median(clean), 4)

    feats: dict[str, Any] = {
        "group": "Shared Prefix",
        "true_category": "long_context",
        "n_total": len(prompts),
    }
    chars = [p["original_chars"] for p in prompts]
    feats["prompt_chars_mean"], feats["prompt_chars_med"] = _agg(chars)
    for k in ("n_words", "n_lines", "chars_per_word", "newline_per_word", "shannon_byte_entropy", "zlib_compression_ratio"):
        vals = [p["model_free"][k] for p in prompts]
        feats[f"mf_{k}_mean"], feats[f"mf_{k}_med"] = _agg(vals)

    # DeBERTa-v3 H100 profiler results
    deb_b1 = probe_local_dir / "qmsum_shared_prefix_profilers" / "nvidia_deberta" / "per_prompt_b1.jsonl"
    deb_ds = probe_local_dir / "qmsum_shared_prefix_profilers" / "nvidia_deberta" / "per_dataset_batched.jsonl"
    if deb_b1.exists():
        rows = [json.loads(ln) for ln in open(deb_b1, encoding="utf-8") if ln.strip()]
        for ck in ("reasoning", "creativity_scope", "contextual_knowledge", "domain_knowledge", "constraint_ct", "number_of_few_shots"):
            vals = [r.get("nvidia_complexity", {}).get(ck) for r in rows]
            feats[f"deb_comp_{ck}_mean"], feats[f"deb_comp_{ck}_med"] = _agg(vals)
        task_keys = set()
        for r in rows:
            task_keys.update((r.get("nvidia_task_probs") or {}).keys())
        for tk in sorted(task_keys):
            slug = tk.lower().replace(" ", "_").replace("-", "_")
            vals = [r.get("nvidia_task_probs", {}).get(tk) for r in rows]
            feats[f"deb_task_{slug}_mean"], feats[f"deb_task_{slug}_med"] = _agg(vals)
        feats["prof_deb_b1_ms_mean"], feats["prof_deb_b1_ms_med"] = _agg([r.get("latency_ms") for r in rows])
        feats["prof_deb_b1_j_mean"], feats["prof_deb_b1_j_med"] = _agg([r.get("gpu_energy_j") for r in rows])
    if deb_ds.exists():
        drows = [json.loads(ln) for ln in open(deb_ds, encoding="utf-8") if ln.strip()]
        if drows:
            feats["prof_deb_batched_ms"] = drows[0].get("ms_per_prompt")
            feats["prof_deb_batched_j"] = round(float(drows[0].get("mj_per_prompt", 0.0)) / 1000.0, 4)

    # Decider-Flash 4B H100 profiler results
    d4_b1 = probe_local_dir / "qmsum_shared_prefix_profilers" / "decider_flash_4b" / "per_prompt_b1.jsonl"
    d4_ds = probe_local_dir / "qmsum_shared_prefix_profilers" / "decider_flash_4b" / "per_dataset_batched.jsonl"
    if d4_b1.exists():
        rows = [json.loads(ln) for ln in open(d4_b1, encoding="utf-8") if ln.strip()]
        for ax in (
            "exactness_sensitivity",
            "reasoning_complexity",
            "long_context_dependency",
            "executable_formal_output",
            "quantitative_calculation",
            "context_grounded_synthesis",
            "open_ended_creativity",
        ):
            vals = [r.get("decider_8axis", {}).get(ax) for r in rows]
            feats[f"dec4b_{ax}_mean"], feats[f"dec4b_{ax}_med"] = _agg(vals)
        feats["dec4b_pred_tok_mean"], feats["dec4b_pred_tok_med"] = _agg([r.get("decider_pred_out_arith") for r in rows])
        feats["prof_dec4b_b1_ms_mean"], feats["prof_dec4b_b1_ms_med"] = _agg([r.get("latency_ms") for r in rows])
        feats["prof_dec4b_b1_j_mean"], feats["prof_dec4b_b1_j_med"] = _agg([r.get("gpu_energy_j") for r in rows])
    if d4_ds.exists():
        drows = [json.loads(ln) for ln in open(d4_ds, encoding="utf-8") if ln.strip()]
        if drows:
            feats["prof_dec4b_batched_ms"] = drows[0].get("ms_per_prompt")
            feats["prof_dec4b_batched_j"] = round(float(drows[0].get("mj_per_prompt", 0.0)) / 1000.0, 4)

    return feats


def load_reused_dataset_features(sp_prompts_gz: Path, probe_local_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load reused pre-execution feature columns for all 14 datasets (no re-running DeBERTa/Decider on old 13)."""
    master_csv = PREV_ARTIFACT_DIR / "dataset_master_table.csv"
    feat_cols: list[str] = []
    by_ds: dict[str, dict[str, Any]] = {}
    with open(master_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for col in reader.fieldnames or []:
            if col in ("group", "true_category", "n_total") or col.startswith(
                ("prompt_chars_", "mf_", "deb_", "prof_deb_", "dec4b_", "prof_dec4b_")
            ):
                feat_cols.append(col)
        for row in reader:
            ds = row["dataset"]
            if ds in ALL_STAGE1_DATASETS:
                by_ds[ds] = {c: row.get(c, "") for c in feat_cols}

    # Add Workload #9 qmsum_shared_prefix features
    sp_feats = aggregate_qmsum_sp_features(sp_prompts_gz, probe_local_dir)
    by_ds["qmsum_shared_prefix"] = {c: sp_feats.get(c, "") for c in feat_cols}
    return by_ds, feat_cols


def write_tracker(
    cap: dict[str, Any] | None,
    doe: dict[str, Any] | None,
    job_specs: list[tuple[str, str, int, int]],
    sq: dict[str, dict[str, str]],
    sa: dict[str, dict[str, str]],
    rows: list[dict[str, Any]],
    phase_label: str,
) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    err_rows = [r for r in rows if r.get("status") != "ok"]
    lines = [
        "# Stage 1 — Qwen3-14B (1× H100 64 GB) vLLM & Compiler Knob Sweep Tracker",
        "",
        f"> **Last refreshed:** `{now}` · **Phase:** `{phase_label}`  ",
        f"> **Collected rows:** `{len(ok_rows)}` ok · `{len(err_rows)}` oom/error · `{len(rows)}` total",
        "",
    ]
    if cap:
        lines.append("## 1. Verified MN5 H100 Capability Matrix (Phase 1 Probe)")
        lines.append("")
        lines.append(f"- **vLLM:** `{cap.get('env', {}).get('ver_vllm')}` · **PyTorch:** `{cap.get('env', {}).get('ver_torch')}` · **Engine Mode:** `{cap.get('engine_mode')}` · **NVML HW Energy:** `{cap.get('env', {}).get('nvml_hw_energy_counter')}` · **Slurm `--gpu-freq`:** `{cap.get('slurm_gpu_freq_supported')}`")
        for k, vals in (cap.get("supported_values") or {}).items():
            lines.append(f"- `{k}`: `{vals}`")
        if cap.get("blocked_attn_kv_pairs"):
            lines.append(f"- Blocked `(attention_backend, kv_cache_dtype)` pairs: `{cap['blocked_attn_kv_pairs']}`")
        lines.append("")

    if job_specs:
        lines.append("## 2. Parallel 1× H100 Slurm Shard Status (`acc_ehpc`)")
        lines.append("")
        lines.append("| Job Name | Pool | Target Rows | Slurm Job | State | Elapsed | Node | Collected |")
        lines.append("|---|---|---:|---|---|---|---|---:|")
        by_job_cnt = collections.Counter()
        for r in rows:
            pool_key = "train" if (r.get("eval_split") == "train_lodo" and int(r.get("rep_id", 1)) == 1) else ("stability" if int(r.get("rep_id", 1)) > 1 else "blind")
            by_job_cnt[pool_key] += 1
        for jname, pool, sidx, target_n in job_specs:
            info = sq.get(jname) or sa.get(jname) or {}
            jid = info.get("job_id", "-")
            st = info.get("state", "PENDING_SUBMIT")
            el = info.get("elapsed", "-")
            nd = info.get("node", "-")
            shard_file = LOCAL_SYNC_DIR / "results" / f"{pool}_shard_{sidx}.jsonl"
            n_have = sum(1 for ln in open(shard_file, encoding="utf-8") if ln.strip()) if shard_file.exists() else 0
            lines.append(f"| `{jname}` | `{pool}` | {target_n} | `{jid}` | **{st}** | `{el}` | `{nd}` | {n_have}/{target_n} |")
        lines.append("")

    if ok_rows:
        lines.append("## 3. Snapshot of Top / Baseline Measured Configurations (Latest)")
        lines.append("")
        lines.append("| Config | Dataset | Attn | Comp/CG | Quant/KV | PC | Chunk | B | tok/s | mJ/tok | J/req | TTFT p50 | Hit% | Acc |")
        lines.append("|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in ok_rows[-20:]:
            lines.append(
                f"| `{r['config_id']}` | `{r['dataset']}` | `{r['attention_backend']}` | "
                f"`m{r['compilation_mode']}/{r['cudagraph_mode'][:4]}` | `{r['quantization']}/{r['kv_cache_dtype']}` | "
                f"`{int(bool(r['enable_prefix_caching']))}` | `{r['chunked_prefill_budget']}` | `{r['max_num_seqs']}` | "
                f"{r.get('q14_out_tok_s', '-')} | {r.get('q14_mj_per_out_tok', '-')} | {r.get('q14_j_per_req', '-')} | "
                f"{r.get('q14_ttft_p50_ms', '-')} | {r.get('q14_prefix_cache_hit_rate', '-')} | {r.get('q14_task_accuracy', '-')} |"
            )

    STAGE1_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    TRACKER_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    STAGE1_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_SYNC_DIR.mkdir(parents=True, exist_ok=True)

    # Declare full 4-stage plan up front
    orx.plan(
        [
            {"phase": "build_and_probe", "of": 24, "unit": "probes"},
            {"phase": "generate_doe_and_submit", "of": 11, "unit": "jobs"},
            {"phase": "collect_bsc_stage1", "of": 1128, "unit": "rows"},
            {"phase": "score_accuracy_and_export", "of": 1128, "unit": "rows"},
        ]
    )
    run = orx.progress(total=24, unit="probes", phase="build_and_probe")

    # ==================== PHASE 1: Build Assets & Run MN5 Pre-Flight Probe ====================
    print("[Phase 1] Building 14-dataset ground truth + Workload #9 (qmsum_shared_prefix)...", flush=True)
    assets_info = build_stage1_assets(STAGE1_ARTIFACT_DIR)
    sp_gz = Path(assets_info["qmsum_shared_prefix_gz"])
    gt_jsonl = Path(assets_info["ground_truth_jsonl"])
    print(f"  Built {assets_info['n_total_gt_items']} GT items + {sp_gz.name} ({assets_info['qmsum_shared_prefix_gz_bytes']} B)", flush=True)
    run.step(1)

    # Upload lightweight scripts & 70 KB Workload #9 to BSC
    ssh_retry(
        lambda: ssh_run(f"mkdir -p {REMOTE_ROOT}/data {REMOTE_ROOT}/jobs {REMOTE_ROOT}/logs {REMOTE_ROOT}/results {REMOTE_ROOT}/outputs {REMOTE_ROOT}/probe"),
        "mkdir remote root",
    )
    for local_f, remote_f in [
        (sp_gz, f"{REMOTE_ROOT}/data/{sp_gz.name}"),
        (SCRIPT_DIR / "bsc_stage1_probe.py", f"{REMOTE_ROOT}/bsc_stage1_probe.py"),
        (SCRIPT_DIR / "bsc_stage1_worker.py", f"{REMOTE_ROOT}/bsc_stage1_worker.py"),
    ]:
        ssh_retry(lambda lf=local_f, rf=remote_f: rsync_push(lf, rf), f"push {local_f.name}")
    print("[Phase 1] Uploaded scripts + qmsum_shared_prefix_100.jsonl.gz (<150 KB total)", flush=True)

    gpu_freq_ok, gpu_freq_msg = ssh_retry(test_slurm_gpu_freq, "test_slurm_gpu_freq")
    print(f"[Phase 1] Slurm --gpu-freq test: supported={gpu_freq_ok} ({gpu_freq_msg[:120]})", flush=True)
    run.step(2)

    # Check if probe capability_matrix.json already exists remotely (full resumability!)
    cap_local = STAGE1_ARTIFACT_DIR / "stage1_capability_matrix.json"
    probe_local_dir = LOCAL_SYNC_DIR / "probe"
    has_remote_cap = ssh_retry(
        lambda: ssh_run(f"test -f {REMOTE_ROOT}/probe/capability_matrix.json && echo YES || echo NO"),
        "check remote capability_matrix",
    ).stdout.strip() == "YES"

    if not has_remote_cap:
        sq, sa = ssh_retry(lambda: query_bsc_jobs("s1_probe"), "check s1_probe queue")
        if "s1_probe" not in sq:
            # Submit to acc_debug first, fallback to acc_ehpc if acc_debug rejects
            probe_sbatch_local = LOCAL_SYNC_DIR / "s1_probe.sbatch"
            probe_sbatch_local.write_text(build_probe_sbatch("acc_debug"), encoding="utf-8")
            ssh_retry(lambda: rsync_push(probe_sbatch_local, f"{REMOTE_ROOT}/jobs/s1_probe.sbatch"), "push probe sbatch")
            sub = ssh_retry(lambda: ssh_run(f"sbatch {REMOTE_ROOT}/jobs/s1_probe.sbatch", check=False), "submit s1_probe acc_debug")
            if sub.returncode != 0:
                print(f"  acc_debug submit failed ({sub.stderr.strip()}); falling back to acc_ehpc", flush=True)
                probe_sbatch_local.write_text(build_probe_sbatch("acc_ehpc"), encoding="utf-8")
                ssh_retry(lambda: rsync_push(probe_sbatch_local, f"{REMOTE_ROOT}/jobs/s1_probe.sbatch"), "push probe ehpc sbatch")
                sub = ssh_retry(lambda: ssh_run(f"sbatch {REMOTE_ROOT}/jobs/s1_probe.sbatch", check=True), "submit s1_probe acc_ehpc")
            print(f"[Phase 1] Submitted s1_probe: {sub.stdout.strip()}", flush=True)
        run.step(3)

        # Wait for s1_probe completion (report probe lines completed so progress advances cleanly!)
        probe_step = 3
        while True:
            sq, sa = ssh_retry(lambda: query_bsc_jobs("s1_probe"), "poll s1_probe")
            has_remote_cap = ssh_retry(
                lambda: ssh_run(f"test -f {REMOTE_ROOT}/probe/capability_matrix.json && echo YES || echo NO"),
                "check capability_matrix",
            ).stdout.strip() == "YES"
            if has_remote_cap:
                print("[Phase 1] s1_probe finished and wrote capability_matrix.json!", flush=True)
                break
            st_info = sq.get("s1_probe") or sa.get("s1_probe") or {}
            st = st_info.get("state", "UNKNOWN")
            # Count completed [PROBE ...] and [Profiler ...] lines in newest remote probe log
            raw_cnt = ssh_retry(
                lambda: ssh_run(
                    f"f=$(ls -t {REMOTE_ROOT}/logs/s1_probe_*.log 2>/dev/null | head -n 1); "
                    "[ -n \"$f\" ] && (grep -cE '^  \\[(PROBE|Profiler) ' \"$f\" || true) || echo 0",
                    check=False,
                ),
                "count probe lines",
            ).stdout.strip().splitlines()
            n_done_probes = int(raw_cnt[-1]) if (raw_cnt and raw_cnt[-1].isdigit()) else 0
            probe_step = max(probe_step, min(23, 3 + n_done_probes))
            run.step(probe_step, active_bsc_jobs=len(sq))
            print(f"  [s1_probe] state={st} elapsed={st_info.get('elapsed', '-')} node={st_info.get('node', '-')} probes_done={n_done_probes}/20", flush=True)
            if "s1_probe" not in sq and st in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "COMPLETED"):
                tail = ssh_run(f"tail -n 40 {REMOTE_ROOT}/logs/s1_probe_*.log 2>/dev/null || true", check=False).stdout
                raise RuntimeError(f"s1_probe ended with state={st} without capability_matrix.json:\n{tail}")
            time.sleep(35)
    else:
        print("[Phase 1] Reusing existing remote capability_matrix.json", flush=True)
        run.step(3)

    # Pull probe directory (capability_matrix.json + qmsum_shared_prefix profiler JSONLs)
    ssh_retry(lambda: rsync_pull(f"{REMOTE_ROOT}/probe/", probe_local_dir), "pull probe dir")
    cap = json.loads((probe_local_dir / "capability_matrix.json").read_text(encoding="utf-8"))
    cap["slurm_gpu_freq_supported"] = gpu_freq_ok
    cap["slurm_gpu_freq_msg"] = gpu_freq_msg
    cap_local.write_text(json.dumps(cap, indent=2), encoding="utf-8")
    print(f"[Phase 1] Verified supported domains: {json.dumps(cap['supported_values'])}", flush=True)
    run.step(24)

    # Guardrail: fail loudly if probe collapsed (prevents submitting a tiny broken DOE!)
    n_active_knobs = sum(1 for vals in (cap.get("supported_values") or {}).values() if len(vals) >= 2)
    if n_active_knobs < 4:
        raise RuntimeError(
            f"Capability probe only verified {n_active_knobs} multi-value knobs: {cap.get('supported_values')}. "
            "Inspect stage1_capability_matrix.json before submitting DOE."
        )

    # ==================== PHASE 2: Generate Verified DOE & Submit 11 Parallel 1xH100 Jobs ====================
    doe_json_local = STAGE1_ARTIFACT_DIR / "stage1_configs.json"
    if doe_json_local.exists():
        doe = json.loads(doe_json_local.read_text(encoding="utf-8"))
        print("[Phase 2] Reusing existing frozen stage1_configs.json", flush=True)
    else:
        doe = generate_stage1_doe(cap, n_train_configs=96, n_blind_seen=11, n_blind_unseen=12, n_train_shards=8, n_blind_shards=2, seed=42)
        write_doe_files(doe, STAGE1_ARTIFACT_DIR)
        print(
            f"[Phase 2] Generated verified DOE: legal_space={doe['total_legal_space_size']}, "
            f"train={doe['n_train_configs']}, blind={doe['n_blind_configs']}, stability={doe['n_stability_runs']}",
            flush=True,
        )

    ssh_retry(lambda: rsync_push(doe_json_local, f"{REMOTE_ROOT}/stage1_configs.json"), "push stage1_configs.json")

    job_specs: list[tuple[str, str, int, int]] = []
    for sidx in range(doe["n_train_shards"]):
        n_cfg = sum(1 for c in doe["train_configs"] if int(c["shard_idx"]) == sidx)
        job_specs.append((f"s1_train_{sidx}", "train", sidx, n_cfg * len(TRAIN_DATASETS)))
    for sidx in range(doe["n_blind_shards"]):
        n_cfg = sum(1 for c in doe["blind_configs"] if int(c["shard_idx"]) == sidx)
        job_specs.append((f"s1_blind_{sidx}", "blind", sidx, n_cfg * len(BLIND_HOLDOUT_DATASETS)))
    n_stab = len(doe["stability_configs"])
    job_specs.append(("s1_stab_0", "stability", 0, n_stab * len(TRAIN_DATASETS)))

    total_target_rows = sum(x[3] for x in job_specs)
    with run.phase("generate_doe_and_submit", total=len(job_specs), unit="jobs") as p2:
        sq, sa = ssh_retry(lambda: query_bsc_jobs("s1_"), "check existing s1 jobs")
        for idx, (jname, pool, sidx, target_n) in enumerate(job_specs, 1):
            wall = "02:30:00" if pool == "blind" else "04:00:00"
            sb_local = LOCAL_SYNC_DIR / f"{jname}.sbatch"
            sb_local.write_text(build_worker_sbatch(jname, pool, sidx, wall), encoding="utf-8")
            ssh_retry(lambda lf=sb_local, jn=jname: rsync_push(lf, f"{REMOTE_ROOT}/jobs/{jn}.sbatch"), f"push {jname}.sbatch")

            # Check if shard is already complete remotely or actively queued/running
            remote_cnt = int(
                ssh_retry(
                    lambda pl=pool, si=sidx: ssh_run(f"[ -f {REMOTE_ROOT}/results/{pl}_shard_{si}.jsonl ] && wc -l < {REMOTE_ROOT}/results/{pl}_shard_{si}.jsonl || echo 0"),
                    f"count {jname}",
                ).stdout.strip()
                or 0
            )
            if remote_cnt >= target_n:
                print(f"  [{jname}] Already complete ({remote_cnt}/{target_n} rows) — skipping submit", flush=True)
            elif jname in sq:
                print(f"  [{jname}] Already in queue ({sq[jname]['state']} job={sq[jname]['job_id']})", flush=True)
            else:
                sub = ssh_retry(lambda jn=jname: ssh_run(f"sbatch {REMOTE_ROOT}/jobs/{jn}.sbatch"), f"submit {jname}")
                print(f"  [{jname}] Submitted ({target_n} target rows, {wall}): {sub.stdout.strip()}", flush=True)
            p2.step(idx)

    # ==================== PHASE 3: Monitor All 11 BSC Jobs & Sync Shard Results ====================
    emitted_keys: set[tuple[str, int, str]] = set()
    resubmissions: dict[str, int] = collections.Counter()

    with run.phase("collect_bsc_stage1", total=total_target_rows, unit="rows") as p3:
        while True:
            sq, sa = ssh_retry(lambda: query_bsc_jobs("s1_"), "poll s1 shards")
            ssh_retry(lambda: rsync_pull(f"{REMOTE_ROOT}/results/", LOCAL_SYNC_DIR / "results"), "sync shard jsonls")

            all_rows: list[dict[str, Any]] = []
            for rf in sorted((LOCAL_SYNC_DIR / "results").glob("*.jsonl")):
                with open(rf, encoding="utf-8") as f:
                    for ln in f:
                        if ln.strip():
                            try:
                                all_rows.append(json.loads(ln))
                            except Exception:
                                pass

            # Deduplicate by (config_id, rep_id, eval_split, dataset)
            dedup: dict[tuple[str, int, str, str], dict[str, Any]] = {}
            for r in all_rows:
                k = (r["config_id"], int(r.get("rep_id", 1)), r["eval_split"], r["dataset"])
                dedup[k] = r
            unique_rows = list(dedup.values())

            # Emit newly completed rows & summary metrics to run card
            for r in unique_rows:
                ek = (r["config_id"], int(r.get("rep_id", 1)), r["dataset"])
                if ek not in emitted_keys and r.get("status") == "ok":
                    emitted_keys.add(ek)
                    p3.row(
                        "config_rows",
                        config_id=r["config_id"],
                        dataset=r["dataset"],
                        attention_backend=r["attention_backend"],
                        quantization=r["quantization"],
                        kv_cache_dtype=r["kv_cache_dtype"],
                        max_num_seqs=int(r["max_num_seqs"]),
                        out_tok_s=float(r.get("q14_out_tok_s") or 0.0),
                        mj_per_out_tok=float(r.get("q14_mj_per_out_tok") or 0.0),
                        j_per_req=float(r.get("q14_j_per_req") or 0.0),
                        ttft_p50_ms=float(r.get("q14_ttft_p50_ms") or 0.0),
                    )

            ok_rows = [r for r in unique_rows if r.get("status") == "ok"]
            err_rows = [r for r in unique_rows if r.get("status") != "ok"]
            med_mj = statistics.median([float(r["q14_mj_per_out_tok"]) for r in ok_rows if r.get("q14_mj_per_out_tok")]) if ok_rows else None
            med_toks = statistics.median([float(r["q14_out_tok_s"]) for r in ok_rows if r.get("q14_out_tok_s")]) if ok_rows else None
            p3.step(
                len(unique_rows),
                collected_rows=len(unique_rows),
                ok_rows=len(ok_rows),
                error_rows=len(err_rows),
                active_bsc_jobs=len(sq),
                median_mj_per_tok=med_mj,
                median_out_tok_s=med_toks,
            )
            write_tracker(cap, doe, job_specs, sq, sa, unique_rows, "collect_bsc_stage1")

            # Auto-resume any timed-out shard that still has remaining work (up to 2 auto-resubmits/shard)
            still_incomplete = False
            for jname, pool, sidx, target_n in job_specs:
                sf = LOCAL_SYNC_DIR / "results" / f"{pool}_shard_{sidx}.jsonl"
                n_have = sum(1 for ln in open(sf, encoding="utf-8") if ln.strip()) if sf.exists() else 0
                if n_have < target_n:
                    still_incomplete = True
                    if jname not in sq:
                        last_st = (sa.get(jname) or {}).get("state", "")
                        if last_st in ("TIMEOUT", "NODE_FAIL", "PREEMPTED") and resubmissions[jname] < 2:
                            resubmissions[jname] += 1
                            sub = ssh_retry(lambda jn=jname: ssh_run(f"sbatch {REMOTE_ROOT}/jobs/{jn}.sbatch"), f"resubmit {jname}")
                            print(f"  [Auto-Resume {jname}] {last_st} at {n_have}/{target_n} -> {sub.stdout.strip()}", flush=True)

            if not sq and not still_incomplete:
                print(f"[Phase 3] All 11 BSC jobs finished! Total unique rows={len(unique_rows)}", flush=True)
                break
            if not sq and still_incomplete:
                # All jobs stopped and none are eligible for auto-resume; proceed to score what succeeded
                print(f"[Phase 3] All BSC jobs terminal with {len(unique_rows)}/{total_target_rows} rows; proceeding to Phase 4.", flush=True)
                break

            time.sleep(POLL_INTERVAL_S)

    # ==================== PHASE 4: Sync Outputs, Offline CPU Accuracy Scoring & Merge ====================
    print("[Phase 4] Syncing compressed prompt outputs via rsync -az for offline CPU accuracy scoring...", flush=True)
    local_outputs_dir = LOCAL_SYNC_DIR / "outputs"
    ssh_retry(lambda: rsync_pull(f"{REMOTE_ROOT}/outputs/", local_outputs_dir, timeout_s=900), "sync outputs dir")

    gt_map = load_ground_truth_map(gt_jsonl)
    reused_feats, reused_cols = load_reused_dataset_features(sp_gz, probe_local_dir)

    # Reload deduplicated rows
    dedup_final: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for rf in sorted((LOCAL_SYNC_DIR / "results").glob("*.jsonl")):
        with open(rf, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    dedup_final[(r["config_id"], int(r.get("rep_id", 1)), r["eval_split"], r["dataset"])] = r
    final_rows = sorted(dedup_final.values(), key=lambda r: (r["eval_split"], r["config_id"], int(r.get("rep_id", 1)), r["dataset"]))

    # First score BF16 baseline (s1_cfg_001, rep 1) for every dataset so Layer 2 drift has its reference
    bf16_outputs_cache: dict[str, dict[str, str]] = {}
    bf16_acc_cache: dict[str, float | None] = {}
    for r in final_rows:
        if r["config_id"] == "s1_cfg_001" and int(r.get("rep_id", 1)) == 1 and r.get("status") == "ok":
            of = local_outputs_dir / str(r.get("outputs_file") or "")
            if of.exists():
                outs = load_prompt_outputs(of)
                bf16_outputs_cache[r["dataset"]] = outs
                sc = score_dataset_outputs(outs, gt_map)
                bf16_acc_cache[r["dataset"]] = sc["q14_task_accuracy"]

    enriched_rows: list[dict[str, Any]] = []
    with run.phase("score_accuracy_and_export", total=max(1, len(final_rows)), unit="rows") as p4:
        for idx, r in enumerate(final_rows, 1):
            ds = r["dataset"]
            grp, tcat, _ = DATASET_GROUP_MAP.get(ds, ("Other", "other", r.get("eval_split", "")))
            acc_fields: dict[str, Any] = {
                "q14_task_metric_name": "",
                "q14_n_scored": 0,
                "q14_task_accuracy": None,
                "q14_acc_delta_vs_bf16": None,
                "q14_output_match_vs_bf16_pct": None,
                "q14_rougeL_vs_bf16": None,
            }
            if r.get("status") == "ok" and r.get("outputs_file"):
                of = local_outputs_dir / str(r["outputs_file"])
                if of.exists():
                    outs = load_prompt_outputs(of)
                    acc_fields = score_dataset_outputs(
                        outs,
                        gt_map,
                        bf16_outputs_by_id=bf16_outputs_cache.get(ds),
                        bf16_accuracy=bf16_acc_cache.get(ds),
                    )
            merged = {
                "run_stage": r.get("run_stage", "stage1_1xH100"),
                "config_id": r["config_id"],
                "eval_split": r["eval_split"],
                "rep_id": int(r.get("rep_id", 1)),
                "config_role": r.get("config_role", ""),
                "dataset": ds,
                "group": grp,
                "true_category": tcat,
                "model": r.get("model", "Qwen3-14B"),
                "tp_size": 1,
                **{k: r.get(k) for k in KNOB_ORDER},
                "gpu_freq_mhz": r.get("gpu_freq_mhz", "default"),
                **{c: reused_feats.get(ds, {}).get(c, "") for c in reused_cols if c not in ("group", "true_category")},
                "status": r.get("status", ""),
                "error_msg": r.get("error_msg", ""),
                "compile_warmup_s": r.get("compile_warmup_s"),
                "compile_warmup_j": r.get("compile_warmup_j"),
                "n_prompts": r.get("n_prompts"),
                "q14_in_tok_mean": r.get("q14_in_tok_mean"),
                "q14_out_tok_mean": r.get("q14_out_tok_mean"),
                "q14_num_length_capped": r.get("q14_num_length_capped"),
                "q14_dur_s": r.get("q14_dur_s"),
                "q14_out_tok_s": r.get("q14_out_tok_s"),
                "q14_total_tok_s": r.get("q14_total_tok_s"),
                "q14_ttft_p50_ms": r.get("q14_ttft_p50_ms"),
                "q14_ttft_p95_ms": r.get("q14_ttft_p95_ms"),
                "q14_tpot_p50_ms": r.get("q14_tpot_p50_ms"),
                "q14_tpot_p95_ms": r.get("q14_tpot_p95_ms"),
                "q14_e2e_p50_s": r.get("q14_e2e_p50_s"),
                "q14_e2e_p95_s": r.get("q14_e2e_p95_s"),
                "q14_gpu_energy_j": r.get("q14_gpu_energy_j"),
                "q14_j_per_req": r.get("q14_j_per_req"),
                "q14_mj_per_out_tok": r.get("q14_mj_per_out_tok"),
                "q14_mj_per_total_tok": r.get("q14_mj_per_total_tok"),
                "q14_avg_pwr_w": r.get("q14_avg_pwr_w"),
                "q14_peak_pwr_w": r.get("q14_peak_pwr_w"),
                "q14_peak_mem_mb": r.get("q14_peak_mem_mb"),
                "q14_avg_util_pct": r.get("q14_avg_util_pct"),
                "q14_energy_source": r.get("q14_energy_source"),
                "q14_prefix_cache_hit_rate": r.get("q14_prefix_cache_hit_rate"),
                **acc_fields,
            }
            enriched_rows.append(merged)
            if idx % 20 == 0 or idx == len(final_rows):
                p4.step(idx)

    # Write final durable CSV & summary JSON
    master_csv_out = STAGE1_ARTIFACT_DIR / "stage1_master_table.csv"
    if enriched_rows:
        cols = list(enriched_rows[0].keys())
        with open(master_csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in enriched_rows:
                w.writerow(r)

    ok_enriched = [r for r in enriched_rows if r["status"] == "ok"]
    summary = {
        "completed_at": datetime.datetime.now().isoformat(),
        "total_rows": len(enriched_rows),
        "ok_rows": len(ok_enriched),
        "error_rows": len(enriched_rows) - len(ok_enriched),
        "unique_configs_ok": len({r["config_id"] for r in ok_enriched}),
        "datasets_covered": sorted({r["dataset"] for r in ok_enriched}),
        "bf16_baseline_accuracy": bf16_acc_cache,
        "median_mj_per_out_tok": round(statistics.median([float(r["q14_mj_per_out_tok"]) for r in ok_enriched if r["q14_mj_per_out_tok"]]), 2) if ok_enriched else None,
        "min_mj_per_out_tok": round(min([float(r["q14_mj_per_out_tok"]) for r in ok_enriched if r["q14_mj_per_out_tok"]]), 2) if ok_enriched else None,
        "max_out_tok_s": round(max([float(r["q14_out_tok_s"]) for r in ok_enriched if r["q14_out_tok_s"]]), 2) if ok_enriched else None,
        "mean_abs_acc_delta_vs_bf16": round(statistics.mean([abs(float(r["q14_acc_delta_vs_bf16"])) for r in ok_enriched if r["q14_acc_delta_vs_bf16"] is not None]), 5) if any(r["q14_acc_delta_vs_bf16"] is not None for r in ok_enriched) else None,
        "master_csv": str(master_csv_out),
    }
    (STAGE1_ARTIFACT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run.step(
        len(final_rows),
        collected_rows=len(enriched_rows),
        ok_rows=len(ok_enriched),
        error_rows=len(enriched_rows) - len(ok_enriched),
        median_mj_per_tok=summary["median_mj_per_out_tok"],
        min_mj_per_tok=summary["min_mj_per_out_tok"],
        max_out_tok_s=summary["max_out_tok_s"],
        mean_abs_acc_delta=summary["mean_abs_acc_delta_vs_bf16"],
    )
    run.flush()
    write_tracker(cap, doe, job_specs, {}, {}, enriched_rows, "COMPLETED")
    print(f"[DONE] Stage 1 complete! Wrote {master_csv_out} ({len(ok_enriched)} ok rows)", flush=True)


if __name__ == "__main__":
    main()
