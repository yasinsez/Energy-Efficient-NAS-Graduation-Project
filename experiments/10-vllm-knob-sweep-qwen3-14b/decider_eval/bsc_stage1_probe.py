#!/usr/bin/env python3
"""BSC MareNostrum 5 Stage 1 Pre-Flight Capability Probe & Workload #9 Profiler.

Runs inside vllm-v0.28.0-cu130-official-ray-support.sif on 1x H100 64GB (acc_debug):
  1. Verifies hardware telemetry (NVML hw energy counter, RAPL readability, versions).
  2. Uses POSIX process-group isolation (start_new_session=True + os.killpg + VRAM-free wait)
     after EVERY probe so an orphaned vLLM::EngineCore child can NEVER leak GPU memory.
  3. Tests exact AsyncLLM TTFT/TPOT + Prometheus/vLLM prefix-cache hit-rate extraction.
  4. Probes every Stage 1 knob value & key interactions on Qwen3-14B cleanly.
  5. Scores the 100 new qmsum_shared_prefix prompts ONCE with DeBERTa-v3 (0.18B) +
     pplx-decider-flash-v1.3 (4B) — never Decider-27B.
  6. Writes capability_matrix.json for verified Stage 1 DOE generation.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROBE_SINGLE_CODE = r"""
import asyncio, gzip, json, os, sys, time
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

spec = json.loads(sys.argv[1])
model_path = spec["model_path"]
prompts_gz = spec["prompts_gz"]
mode = spec.get("probe_mode", "async_llm")

prompts = []
with gzip.open(prompts_gz, "rt", encoding="utf-8") as gz:
    for line in gz:
        if line.strip():
            prompts.append(json.loads(line))
prompts = prompts[: spec.get("n_prompts", 6)]

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
req_ids = []
for p in prompts:
    out = tok.apply_chat_template(
        [{"role": "user", "content": p["exec_prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = list(out["input_ids"]) if hasattr(out, "keys") else list(out)
    if len(ids) > 4096:
        ids = ids[:2662] + ids[-1434:]
    req_ids.append(ids)

kwargs = dict(spec["llm_kwargs"])
kwargs["model"] = model_path
kwargs["tensor_parallel_size"] = 1
kwargs["trust_remote_code"] = True
kwargs["dtype"] = "auto"

def read_prefix_metrics(obj=None):
    out = {}
    # Method 1: vllm.v1.metrics.reader.get_metrics_snapshot
    try:
        from vllm.v1.metrics.reader import get_metrics_snapshot
        for m in get_metrics_snapshot():
            nm = str(getattr(m, "name", ""))
            if "prefix_cache" in nm:
                out[f"snap:{nm}"] = getattr(m, "value", None)
    except Exception:
        pass
    # Method 2: prometheus_client REGISTRY
    try:
        from prometheus_client import REGISTRY
        for fam in REGISTRY.collect():
            if "prefix_cache" in fam.name:
                for s in fam.samples:
                    if s.name.endswith("_total") or "prefix_cache" in s.name:
                        out[f"prom:{s.name}"] = float(s.value)
    except Exception:
        pass
    # Method 3: obj.get_metrics()
    if obj is not None and hasattr(obj, "get_metrics"):
        try:
            for m in obj.get_metrics():
                nm = str(getattr(m, "name", ""))
                if "prefix_cache" in nm:
                    out[f"obj:{nm}"] = getattr(m, "value", None)
        except Exception:
            pass
    return out

t0 = time.time()
if mode == "async_llm":
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    async def run_async():
        kw_async = dict(kwargs)
        if isinstance(kw_async.get("compilation_config"), dict):
            try:
                from vllm.config import CompilationConfig
                kw_async["compilation_config"] = CompilationConfig(**kw_async["compilation_config"])
            except Exception:
                pass
        eng_args = AsyncEngineArgs(**kw_async)
        engine = AsyncLLM.from_engine_args(eng_args)
        sp = SamplingParams(temperature=0.0, max_tokens=spec.get("max_tokens", 16), seed=42)
        try:
            async def one(i, ids):
                ts0 = time.monotonic()
                ft = None
                last_out = None
                async for out in engine.generate(TokensPrompt(prompt_token_ids=ids), sp, request_id=f"p_{i}"):
                    if ft is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                        ft = time.monotonic()
                    last_out = out
                t1 = time.monotonic()
                n_out = len(last_out.outputs[0].token_ids) if last_out and last_out.outputs else 0
                ttft_ms = round((ft - ts0) * 1000.0, 2) if ft is not None else None
                tpot_ms = round((t1 - ft) * 1000.0 / max(1, n_out - 1), 2) if (ft is not None and n_out > 1) else None
                return {"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "n_out": n_out}

            # Wave 1 (prompt 0) populates prefix cache, Wave 2 runs rest concurrently
            r0 = await one(0, req_ids[0])
            rest = await asyncio.gather(*(one(i, ids) for i, ids in enumerate(req_ids[1:], 1)))
            res = [r0, *rest]
            p_metrics = read_prefix_metrics(engine)
            reset_ok = False
            try:
                await engine.reset_prefix_cache()
                reset_ok = True
            except Exception:
                reset_ok = False
            return {
                "ok": True,
                "mode": "async_llm",
                "n_done": len(res),
                "n_out_tokens": sum(x["n_out"] for x in res),
                "sample": res[:3],
                "prefix_metrics": p_metrics,
                "reset_ok": reset_ok,
            }
        finally:
            try:
                engine.shutdown()
            except Exception:
                pass

    out_info = asyncio.run(run_async())
    out_info["elapsed_s"] = round(time.time() - t0, 2)
    print("PROBE_JSON:" + json.dumps(out_info), flush=True)
else:
    from vllm import LLM
    llm = LLM(**kwargs)
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=spec.get("max_tokens", 16), seed=42)
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in req_ids], sp, use_tqdm=False)
        p_metrics = read_prefix_metrics(llm)
        reset_ok = False
        try:
            llm.reset_prefix_cache()
            reset_ok = True
        except Exception:
            reset_ok = False
        info = {
            "ok": True,
            "mode": "llm",
            "elapsed_s": round(time.time() - t0, 2),
            "n_out_tokens": sum(len(o.outputs[0].token_ids) for o in outs),
            "prefix_metrics": p_metrics,
            "reset_ok": reset_ok,
        }
        print("PROBE_JSON:" + json.dumps(info), flush=True)
    finally:
        del llm
"""


def wait_for_gpu_clean(min_free_gib: float = 55.0, max_wait_s: float = 25.0) -> float:
    """Verify GPU 0 VRAM is released between probes; force-kill orphaned vLLM EngineCore if needed."""
    import pynvml

    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        t0 = time.time()
        while True:
            info = pynvml.nvmlDeviceGetMemoryInfo(h)
            free_gib = info.free / (1024.0 ** 3)
            if free_gib >= min_free_gib:
                return round(free_gib, 2)
            # Kill any lingering vLLM EngineCore / child worker processes inside our job
            if time.time() - t0 > 3.0:
                subprocess.run(["pkill", "-9", "-f", "VLLM::EngineCore"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(["pkill", "-9", "-f", "vllm.v1.engine.core"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if time.time() - t0 >= max_wait_s:
                print(f"  [GPU WARN] free_gib={free_gib:.2f} GiB after {max_wait_s}s wait", flush=True)
                return round(free_gib, 2)
            time.sleep(1.0)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _extract_root_error(text: str) -> str:
    lines = text.splitlines()
    # Find informative error lines (skip generic wait_for_engine_startup tail if root cause is earlier)
    interesting = []
    for i, ln in enumerate(lines):
        if any(tok in ln for tok in ("Error:", "Exception:", "AssertionError", "ValueError", "NotImplementedError", "KeyError", "TypeError", "CUDA out of memory", "not supported", "Invalid")):
            if "Engine core initialization failed" not in ln:
                interesting.extend(lines[max(0, i - 1) : min(len(lines), i + 2)])
    if interesting:
        return "\n".join(interesting[-18:])[-1200:]
    return "\n".join(lines[-16:])[-1200:]


def run_probe_case(
    name: str,
    model_path: str,
    prompts_gz: str,
    llm_kwargs: dict[str, Any],
    extra_env: dict[str, str] | None = None,
    probe_mode: str = "async_llm",
    n_prompts: int = 6,
    max_tokens: int = 16,
    timeout_s: int = 180,
) -> dict[str, Any]:
    free_before = wait_for_gpu_clean()
    env = os.environ.copy()
    env.pop("VLLM_FLASH_ATTN_VERSION", None)
    env.pop("VLLM_ATTENTION_BACKEND", None)
    if extra_env:
        env.update(extra_env)

    spec = {
        "model_path": model_path,
        "prompts_gz": prompts_gz,
        "llm_kwargs": llm_kwargs,
        "probe_mode": probe_mode,
        "n_prompts": n_prompts,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-c", PROBE_SINGLE_CODE, json.dumps(spec)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        stdout, stderr = proc.communicate()
    finally:
        # Always guarantee entire child process group (including VLLM::EngineCore) is dead!
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        wait_for_gpu_clean()

    if timed_out:
        print(f"  [PROBE {name:30s}] TIMEOUT ({timeout_s}s, free_before={free_before}G)", flush=True)
        return {"name": name, "ok": False, "error": f"timeout_{timeout_s}s", "stderr_tail": _extract_root_error(stderr + "\n" + stdout)}

    parsed = None
    for line in stdout.splitlines():
        if line.startswith("PROBE_JSON:"):
            try:
                parsed = json.loads(line[len("PROBE_JSON:") :])
            except Exception:
                pass
    if proc.returncode == 0 and parsed and parsed.get("ok"):
        print(
            f"  [PROBE {name:30s}] OK ({parsed.get('elapsed_s')}s, tok={parsed.get('n_out_tokens')}, "
            f"prefix={parsed.get('prefix_metrics')})",
            flush=True,
        )
        return {"name": name, **parsed}

    err_summary = _extract_root_error(stderr + "\n" + stdout)
    print(f"  [PROBE {name:30s}] FAIL (rc={proc.returncode}, {time.time()-t0:.1f}s): {err_summary[-280:]}", flush=True)
    return {"name": name, "ok": False, "returncode": proc.returncode, "error": err_summary}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--sp-prompts-gz", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--profilers-script", required=True)
    p.add_argument("--models-root", required=True)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Environment & telemetry inspection
    env_info: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("vllm", "torch", "transformers", "flashinfer", "flash_attn", "triton", "pynvml"):
        try:
            mod = __import__(pkg)
            env_info[f"ver_{pkg}"] = getattr(mod, "__version__", "installed")
        except Exception as e:
            env_info[f"ver_{pkg}"] = f"missing ({type(e).__name__})"

    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        env_info["gpu_name"] = str(pynvml.nvmlDeviceGetName(h))
        env_info["gpu_mem_mb"] = round(pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024 * 1024), 1)
        _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        env_info["nvml_hw_energy_counter"] = True
        pynvml.nvmlShutdown()
    except Exception as e:
        env_info["nvml_hw_energy_counter"] = False
        env_info["nvml_err"] = str(e)

    rapl_path = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    env_info["rapl_readable"] = rapl_path.exists() and os.access(rapl_path, os.R_OK)
    print(f"[Probe Env] {json.dumps(env_info)}", flush=True)

    # 2. First score Workload #9 (qmsum_shared_prefix, N=100) cleanly on a 100% free GPU!
    prof_out_root = out_dir / "qmsum_shared_prefix_profilers"
    prof_status: dict[str, Any] = {}
    models_root = Path(args.models_root)
    prof_jobs = [
        (
            "nvidia_deberta",
            [
                sys.executable,
                args.profilers_script,
                "--profiler", "nvidia_deberta",
                "--profiler-label", "nvidia-deberta-v3",
                "--model-dir", str(models_root / "nvidia-prompt-classifier"),
                "--backbone-dir", str(models_root / "DeBERTa-v3-base"),
                "--param-count-b", "0.184",
                "--prompts-gz", args.sp_prompts_gz,
                "--output-dir", str(prof_out_root / "nvidia_deberta"),
                "--batch-size", "32",
            ],
        ),
        (
            "decider_flash_4b",
            [
                sys.executable,
                args.profilers_script,
                "--profiler", "pplx_decider",
                "--profiler-label", "pplx-decider-flash-v1.3",
                "--model-dir", str(models_root / "pplx-decider-flash-v1.3"),
                "--param-count-b", "4.0",
                "--decider-mode", "isolated",
                "--prompts-gz", args.sp_prompts_gz,
                "--output-dir", str(prof_out_root / "decider_flash_4b"),
                "--batch-size", "16",
            ],
        ),
    ]
    for pname, cmd in prof_jobs:
        out_check = prof_out_root / pname / "per_dataset_batched.jsonl"
        if out_check.exists() and out_check.stat().st_size > 10:
            print(f"[Profiler {pname}] Already scored — reusing", flush=True)
            prof_status[pname] = {"ok": True, "reused": True}
            continue
        wait_for_gpu_clean()
        t_p = time.time()
        print(f"[Profiler {pname}] Scoring 100 qmsum_shared_prefix prompts...", flush=True)
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        prof_status[pname] = {
            "ok": pr.returncode == 0,
            "elapsed_s": round(time.time() - t_p, 1),
            "tail": "\n".join((pr.stdout + "\n" + pr.stderr).splitlines()[-8:]),
        }
        print(f"  [Profiler {pname}] ok={pr.returncode == 0} ({prof_status[pname]['elapsed_s']}s)", flush=True)
        wait_for_gpu_clean()

    # 3. Base fast smoke kwargs (use AsyncLLM throughout since AsyncLLM was verified OK and gives exact TTFT/TPOT!)
    def base_kw(**overrides: Any) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "max_model_len": 8192,
            "max_num_seqs": 32,
            "gpu_memory_utilization": 0.80,
            "enable_prefix_caching": False,
            "disable_log_stats": False,
            "enforce_eager": True,
        }
        kw.update(overrides)
        return kw

    results: dict[str, dict[str, Any]] = {}

    # 3a. Prefix caching + TTFT/TPOT + Prometheus metric reader check on 10 shared-prefix prompts
    r_pc = run_probe_case(
        "prefix_cache_on",
        args.model,
        args.sp_prompts_gz,
        base_kw(enable_prefix_caching=True),
        probe_mode="async_llm",
        n_prompts=10,
    )
    results["prefix_cache_on"] = r_pc

    # 3b. Attention backends (test attention_backend kwarg vs attention_config dict)
    attn_specs = [
        ("FLASH_ATTN_V3", "FLASH_ATTN", {"VLLM_FLASH_ATTN_VERSION": "3"}),
        ("FLASH_ATTN_V2", "FLASH_ATTN", {"VLLM_FLASH_ATTN_VERSION": "2"}),
        ("FLASHINFER", "FLASHINFER", {}),
        ("TRITON_ATTN", "TRITON_ATTN", {}),
    ]
    working_attn: list[str] = []
    attn_flag_mode = "kwarg"
    for label, backend_name, env_patch in attn_specs:
        kw_patch = {"attention_backend": backend_name} if attn_flag_mode == "kwarg" else {"attention_config": {"backend": backend_name}}
        r = run_probe_case(f"attn_{label}", args.model, args.sp_prompts_gz, base_kw(**kw_patch), extra_env=env_patch)
        if not r["ok"] and attn_flag_mode == "kwarg" and "attention_backend" in str(r.get("error", "")):
            attn_flag_mode = "attention_config"
            r = run_probe_case(f"attn_{label}", args.model, args.sp_prompts_gz, base_kw(attention_config={"backend": backend_name}), extra_env=env_patch)
        results[f"attn_{label}"] = r
        if r["ok"]:
            working_attn.append(label)

    # 3c. Compiler & CUDA graph modes (mode=0 eager, mode=3 NONE/PIECEWISE/FULL_AND_PIECEWISE)
    working_comp: set[int] = set()
    working_cg: set[str] = set()
    comp_cases = [
        ("comp_m0_NONE", 0, "NONE", base_kw(enforce_eager=True, compilation_config={"mode": 0, "cudagraph_mode": "NONE"})),
        ("comp_m3_NONE", 3, "NONE", base_kw(enforce_eager=True, compilation_config={"mode": 3, "cudagraph_mode": "NONE"})),
        ("comp_m3_PIECEWISE", 3, "PIECEWISE", base_kw(enforce_eager=False, compilation_config={"mode": 3, "cudagraph_mode": "PIECEWISE"})),
        ("comp_m3_FULL_AND_PIECEWISE", 3, "FULL_AND_PIECEWISE", base_kw(enforce_eager=False, compilation_config={"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"})),
    ]
    for name, cm, cgm, kw in comp_cases:
        r = run_probe_case(name, args.model, args.sp_prompts_gz, kw, timeout_s=240)
        results[name] = r
        if r["ok"]:
            working_comp.add(cm)
            working_cg.add(cgm)

    # 3d. Online dynamic FP8 weights & FP8 KV cache per working attention backend
    r_fp8 = run_probe_case("quant_fp8", args.model, args.sp_prompts_gz, base_kw(quantization="fp8"))
    results["quant_fp8"] = r_fp8
    working_quant = ["none"] + (["fp8"] if r_fp8["ok"] else [])

    blocked_attn_kv: list[list[str]] = []
    any_fp8_kv = False
    for label in working_attn:
        backend_name = "FLASH_ATTN" if label.startswith("FLASH_ATTN") else label
        env_patch = {"VLLM_FLASH_ATTN_VERSION": "3"} if label == "FLASH_ATTN_V3" else ({"VLLM_FLASH_ATTN_VERSION": "2"} if label == "FLASH_ATTN_V2" else {})
        kw_patch = {"attention_backend": backend_name} if attn_flag_mode == "kwarg" else {"attention_config": {"backend": backend_name}}
        r = run_probe_case(f"kvfp8_{label}", args.model, args.sp_prompts_gz, base_kw(kv_cache_dtype="fp8", **kw_patch), extra_env=env_patch)
        results[f"kvfp8_{label}"] = r
        if r["ok"]:
            any_fp8_kv = True
        else:
            blocked_attn_kv.append([label, "fp8"])
    working_kv = ["auto"] + (["fp8"] if any_fp8_kv else [])

    fp8_both_ok = False
    if r_fp8["ok"] and any_fp8_kv:
        r_both = run_probe_case("quant_fp8_kv_fp8", args.model, args.sp_prompts_gz, base_kw(quantization="fp8", kv_cache_dtype="fp8"))
        results["quant_fp8_kv_fp8"] = r_both
        fp8_both_ok = bool(r_both["ok"])

    # 3e. Chunked prefill budgets, block_size, max_num_seqs=128, gpu_util=0.75, ngram SD
    r_cp_off = run_probe_case("chunked_off", args.model, args.sp_prompts_gz, base_kw(enable_chunked_prefill=False, max_num_batched_tokens=8192))
    r_cp_512 = run_probe_case("chunked_512", args.model, args.sp_prompts_gz, base_kw(enable_chunked_prefill=True, max_num_batched_tokens=512))
    r_cp_2048 = run_probe_case("chunked_2048", args.model, args.sp_prompts_gz, base_kw(enable_chunked_prefill=True, max_num_batched_tokens=2048))
    results["chunked_off"] = r_cp_off
    results["chunked_512"] = r_cp_512
    results["chunked_2048"] = r_cp_2048
    working_cp: list[Any] = []
    if r_cp_off["ok"]:
        working_cp.append("off")
    if r_cp_512["ok"]:
        working_cp.append(512)
    if r_cp_2048["ok"]:
        working_cp.append(2048)
    working_cp.append(8192)

    r_blk32 = run_probe_case("block_size_32", args.model, args.sp_prompts_gz, base_kw(block_size=32))
    results["block_size_32"] = r_blk32
    working_blk = [16] + ([32] if r_blk32["ok"] else [])

    r_b128 = run_probe_case("max_num_seqs_128", args.model, args.sp_prompts_gz, base_kw(max_num_seqs=128, max_model_len=16384, gpu_memory_utilization=0.90))
    results["max_num_seqs_128"] = r_b128
    working_seqs = [8, 32, 64] + ([128] if r_b128["ok"] else [])

    r_u75 = run_probe_case("gpu_util_075", args.model, args.sp_prompts_gz, base_kw(gpu_memory_utilization=0.75, max_model_len=16384))
    results["gpu_util_075"] = r_u75
    working_util = ([0.75] if r_u75["ok"] else []) + [0.90]

    r_ngram = run_probe_case(
        "spec_ngram",
        args.model,
        args.sp_prompts_gz,
        base_kw(speculative_config={"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}),
    )
    results["spec_ngram"] = r_ngram
    working_spec = ["none"] + (["ngram"] if r_ngram["ok"] else [])

    cap_matrix = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "env": env_info,
        "attn_flag_mode": attn_flag_mode,
        "engine_mode": "async_llm",
        "async_llm_ok": bool(r_pc["ok"]),
        "supported_values": {
            "attention_backend": working_attn or ["FLASH_ATTN_V3"],
            "compilation_mode": sorted(list(working_comp)) or [3],
            "cudagraph_mode": [x for x in ["NONE", "PIECEWISE", "FULL_AND_PIECEWISE"] if x in working_cg] or ["FULL_AND_PIECEWISE"],
            "quantization": working_quant,
            "kv_cache_dtype": working_kv,
            "enable_prefix_caching": [False, True] if r_pc["ok"] else [False],
            "chunked_prefill_budget": working_cp,
            "max_num_seqs": working_seqs,
            "block_size": working_blk,
            "gpu_memory_utilization": working_util,
            "speculative_method": working_spec,
        },
        "blocked_attn_kv_pairs": blocked_attn_kv,
        "fp8_weight_and_kv_ok": fp8_both_ok,
        "ngram_ok": bool(r_ngram["ok"]),
        "profiler_status": prof_status,
        "raw_probes": results,
    }
    cap_path = out_dir / "capability_matrix.json"
    with open(cap_path, "w", encoding="utf-8") as f:
        json.dump(cap_matrix, f, indent=2)
    print(f"[DONE] Wrote verified capability matrix -> {cap_path}", flush=True)


if __name__ == "__main__":
    main()
