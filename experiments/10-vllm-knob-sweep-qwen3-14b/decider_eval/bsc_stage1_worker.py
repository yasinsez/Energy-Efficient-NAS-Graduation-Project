#!/usr/bin/env python3
"""BSC MareNostrum 5 Stage 1 Qwen3-14B Single-GPU (1x H100) Knob Sweep Worker.

Features:
  - Runs each config_id in a fresh isolated subprocess for clean VRAM teardown and per-config env vars.
  - Uses AsyncLLM streaming (when verified by probe) for exact per-request TTFT & TPOT percentiles
    (p50, p95) and continuous batching, falling back cleanly to offline LLM.generate if needed.
  - Measures compile/warmup time & hardware NVML energy separately from steady-state serving energy.
  - Resets vLLM prefix cache cleanly between datasets and records exact prefix_cache_hit_rate.
  - Saves compressed per-prompt output texts for 100% deterministic offline CPU accuracy scoring.
  - Fully resumable per (config_id, rep_id, dataset); OOMs/errors are logged cleanly without aborting.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pynvml

TRAIN_DATASETS = [
    "nq_open",
    "mmlu",
    "gsm8k",
    "hendrycks_math",
    "humaneval",
    "alpaca",
    "cnn_dailymail",
    "longbench_v2",
    "qmsum_shared_prefix",
]

BLIND_DATASETS = [
    "arc_challenge",
    "svamp",
    "bigcodebench",
    "dialogsum",
    "quality",
]


class NVMLMonitor:
    """50 ms NVML sampler + exact hardware cumulative energy counter (mJ)."""

    def __init__(self, sample_interval_s: float = 0.05) -> None:
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.gpu_name = str(pynvml.nvmlDeviceGetName(self.handle))
        self.sample_interval_s = sample_interval_s
        self.has_energy_counter = True
        try:
            _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except Exception:
            self.has_energy_counter = False
        self._lock = threading.Lock()
        self._active = False
        self._thread: threading.Thread | None = None
        self._t: list[float] = []
        self._power: list[float] = []
        self._mem: list[float] = []
        self._util: list[float] = []

    def start(self) -> None:
        self._active = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(0.15)

    def stop(self) -> None:
        self._active = False
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    def _loop(self) -> None:
        while self._active:
            now = time.monotonic()
            try:
                pw = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            except Exception:
                pw = 0.0
            try:
                mm = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / (1024.0 * 1024.0)
            except Exception:
                mm = 0.0
            try:
                ut = float(pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
            except Exception:
                ut = 0.0
            with self._lock:
                self._t.append(now)
                self._power.append(pw)
                self._mem.append(mm)
                self._util.append(ut)
            time.sleep(self.sample_interval_s)

    def read_energy_mj(self) -> int | None:
        if not self.has_energy_counter:
            return None
        try:
            return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except Exception:
            return None

    def mark(self) -> dict[str, Any]:
        with self._lock:
            idx = len(self._t)
        return {"t_mono": time.monotonic(), "idx": idx, "energy_mj": self.read_energy_mj()}

    def summarize(self, m0: dict[str, Any], m1: dict[str, Any]) -> dict[str, Any]:
        dur_s = max(1e-6, m1["t_mono"] - m0["t_mono"])
        with self._lock:
            i0 = max(0, m0["idx"] - 1)
            i1 = len(self._t) if m1["idx"] <= m0["idx"] else m1["idx"]
            ts = list(self._t[i0:i1])
            pw = list(self._power[i0:i1])
            mm = list(self._mem[i0:i1])
            ut = list(self._util[i0:i1])

        t0, t1 = m0["t_mono"], m1["t_mono"]
        filt = [(t, p, m, u) for (t, p, m, u) in zip(ts, pw, mm, ut) if t0 <= t <= t1]
        if filt:
            ts, pw, mm, ut = [list(x) for x in zip(*filt)]

        if pw:
            sampled_avg_pw = float(np.mean(pw))
            peak_pw = float(np.max(pw))
            peak_mem_mb = float(np.max(mm))
            avg_util_pct = float(np.mean(ut))
        else:
            sampled_avg_pw = peak_pw = peak_mem_mb = avg_util_pct = 0.0

        hw_energy_j = None
        if m0["energy_mj"] is not None and m1["energy_mj"] is not None:
            d_mj = m1["energy_mj"] - m0["energy_mj"]
            if d_mj > 0:
                hw_energy_j = d_mj / 1000.0

        if hw_energy_j is not None:
            energy_j = hw_energy_j
            avg_pw = energy_j / dur_s
            src = "nvml_hw_counter"
        else:
            energy_j = sampled_avg_pw * dur_s
            avg_pw = sampled_avg_pw
            src = "nvml_power_avg"

        return {
            "q14_dur_s": round(dur_s, 4),
            "q14_gpu_energy_j": round(energy_j, 4),
            "q14_avg_pwr_w": round(avg_pw, 2),
            "q14_peak_pwr_w": round(peak_pw, 2),
            "q14_peak_mem_mb": round(peak_mem_mb, 1),
            "q14_avg_util_pct": round(avg_util_pct, 2),
            "q14_energy_source": src,
            "q14_n_nvml_samples": len(pw),
        }


def load_prompts_for_datasets(
    base_prompts_gz: Path,
    sp_prompts_gz: Path,
    target_datasets: set[str],
) -> dict[str, list[dict[str, Any]]]:
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (base_prompts_gz, sp_prompts_gz):
        if not path.exists():
            continue
        with gzip.open(path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["dataset"] in target_datasets:
                    by_ds[r["dataset"]].append(r)
    # Keep deterministic order (crucial for qmsum_shared_prefix meeting grouping!)
    for ds_name in by_ds:
        by_ds[ds_name].sort(key=lambda x: x["item_id"])
    return by_ds


def read_prefix_cache_counters(engine_obj: Any) -> tuple[float | None, float | None]:
    hits, queries = None, None
    # 1. vLLM V1 metrics snapshot reader
    try:
        from vllm.v1.metrics.reader import get_metrics_snapshot

        for m in get_metrics_snapshot():
            nm = str(getattr(m, "name", ""))
            val = getattr(m, "value", None)
            if val is None:
                continue
            if "prefix_cache_hits" in nm:
                hits = float(val)
            elif "prefix_cache_queries" in nm:
                queries = float(val)
        if hits is not None and queries is not None:
            return hits, queries
    except Exception:
        pass
    # 2. Prometheus registry fallback
    try:
        from prometheus_client import REGISTRY

        for fam in REGISTRY.collect():
            if "prefix_cache_hits" in fam.name:
                for s in fam.samples:
                    if s.name.endswith("_total") or s.name == fam.name:
                        hits = float(s.value)
            elif "prefix_cache_queries" in fam.name:
                for s in fam.samples:
                    if s.name.endswith("_total") or s.name == fam.name:
                        queries = float(s.value)
        if hits is not None and queries is not None:
            return hits, queries
    except Exception:
        pass
    # 3. Direct engine_obj.get_metrics() fallback
    try:
        if hasattr(engine_obj, "get_metrics"):
            for m in engine_obj.get_metrics():
                nm = str(getattr(m, "name", ""))
                val = getattr(m, "value", None)
                if val is None:
                    continue
                if "prefix_cache_hits" in nm:
                    hits = float(val)
                elif "prefix_cache_queries" in nm:
                    queries = float(val)
    except Exception:
        pass
    return hits, queries


def wait_for_gpu_clean(min_free_gib: float = 55.0, max_wait_s: float = 25.0) -> None:
    """Guarantee orphaned VLLM::EngineCore processes are terminated and GPU VRAM is freed."""
    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        t0 = time.time()
        while True:
            free_gib = pynvml.nvmlDeviceGetMemoryInfo(h).free / (1024.0 ** 3)
            if free_gib >= min_free_gib:
                return
            if time.time() - t0 > 3.0:
                subprocess.run(["pkill", "-9", "-f", "VLLM::EngineCore"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(["pkill", "-9", "-f", "vllm.v1.engine.core"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if time.time() - t0 >= max_wait_s:
                print(f"  [GPU WARN] free_gib={free_gib:.2f} GiB after {max_wait_s}s wait", flush=True)
                return
            time.sleep(1.0)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def build_vllm_kwargs(cfg: dict[str, Any], model_path: str, attn_flag_mode: str) -> dict[str, Any]:
    attn = str(cfg["attention_backend"])
    backend_name = "FLASH_ATTN" if attn.startswith("FLASH_ATTN") else attn
    comp_mode = int(cfg["compilation_mode"])
    cg_mode = str(cfg["cudagraph_mode"])
    enforce_eager = (comp_mode == 0) or (cg_mode == "NONE")

    kw: dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": 1,
        "dtype": "auto",
        "trust_remote_code": True,
        "max_model_len": 16384,
        "max_num_seqs": int(cfg["max_num_seqs"]),
        "block_size": int(cfg["block_size"]),
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
        "enable_prefix_caching": bool(cfg["enable_prefix_caching"]),
        "enforce_eager": enforce_eager,
        "compilation_config": {"mode": comp_mode, "cudagraph_mode": cg_mode},
        "disable_log_stats": False,
    }
    if attn_flag_mode == "attention_config":
        kw["attention_config"] = {"backend": backend_name}
    else:
        kw["attention_backend"] = backend_name

    if str(cfg["quantization"]) != "none":
        kw["quantization"] = str(cfg["quantization"])
    if str(cfg["kv_cache_dtype"]) != "auto":
        kw["kv_cache_dtype"] = str(cfg["kv_cache_dtype"])

    cp_val = cfg["chunked_prefill_budget"]
    if str(cp_val) == "off":
        kw["enable_chunked_prefill"] = False
        kw["max_num_batched_tokens"] = 16384
    else:
        kw["enable_chunked_prefill"] = True
        kw["max_num_batched_tokens"] = int(cp_val)

    if str(cfg["speculative_method"]) == "ngram":
        kw["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": 4,
            "prompt_lookup_max": 4,
        }
    return kw


def tokenize_items(model_path: str, by_ds: dict[str, list[dict[str, Any]]], max_input_tokens: int = 14272) -> dict[str, list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tok_map: dict[str, list[int]] = {}
    for items in by_ds.values():
        for it in items:
            out = tok.apply_chat_template(
                [{"role": "user", "content": it["exec_prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = list(out["input_ids"]) if hasattr(out, "keys") else list(out)
            if len(ids) > max_input_tokens:
                head = int(max_input_tokens * 0.65)
                tail = max_input_tokens - head
                ids = ids[:head] + ids[-tail:]
            tok_map[it["item_id"]] = ids
    return tok_map


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return round(float(np.percentile(vals, q)), 3)


def run_single_config_subprocess(args: argparse.Namespace) -> None:
    """Execute one config_id across its pending datasets inside a clean Python process."""
    cfg = json.loads(args.single_config_json)
    pending_ds = json.loads(args.pending_datasets_json)
    config_id = cfg["config_id"]
    rep_id = int(cfg.get("rep_id", 1))
    eval_pool = cfg["eval_pool"]

    base_prompts = Path(args.base_prompts_gz)
    sp_prompts = Path(args.sp_prompts_gz)
    out_root = Path(args.output_dir)
    outputs_dir = out_root / "outputs"
    results_path = Path(args.results_jsonl)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    by_ds = load_prompts_for_datasets(base_prompts, sp_prompts, set(pending_ds))
    tok_map = tokenize_items(args.model, by_ds)
    llm_kwargs = build_vllm_kwargs(cfg, args.model, args.attn_flag_mode)

    monitor = NVMLMonitor(sample_interval_s=0.05)
    monitor.start()

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, seed=42)
    sp_main = SamplingParams(temperature=0.0, max_tokens=2048, seed=42)

    engine_mode = args.engine_mode

    try:
        m_init0 = monitor.mark()
        used_async = False
        if engine_mode == "async_llm":
            try:
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM

                kw_async = dict(llm_kwargs)
                if isinstance(kw_async.get("compilation_config"), dict):
                    try:
                        from vllm.config import CompilationConfig
                        kw_async["compilation_config"] = CompilationConfig(**kw_async["compilation_config"])
                    except Exception:
                        pass
                eng_args = AsyncEngineArgs(**kw_async)
                used_async = True
            except TypeError as te:
                print(f"[{config_id} r{rep_id}] AsyncEngineArgs fallback to LLM ({te})", flush=True)
                used_async = False

        if used_async:
            async def run_all_async() -> None:
                engine = AsyncLLM.from_engine_args(eng_args)
                try:
                    # Warmup 2 short prompts inside compile/warmup window
                    first_ids = next(iter(tok_map.values()))[:64]
                    async def _warm(k: int) -> None:
                        async for _ in engine.generate(TokensPrompt(prompt_token_ids=first_ids), sp_warm, request_id=f"warm_{k}"):
                            pass
                    await asyncio.gather(_warm(0), _warm(1))
                    m_init1 = monitor.mark()
                    nv_init = monitor.summarize(m_init0, m_init1)
                    compile_warmup_s = nv_init["q14_dur_s"]
                    compile_warmup_j = nv_init["q14_gpu_energy_j"]
                    print(f"[{config_id} r{rep_id}] AsyncLLM ready in {compile_warmup_s:.1f}s ({compile_warmup_j:.0f}J)", flush=True)

                    with open(results_path, "a", encoding="utf-8") as rf:
                        for ds_name in pending_ds:
                            items = by_ds.get(ds_name, [])
                            if not items:
                                continue
                            try:
                                await engine.reset_prefix_cache()
                            except Exception:
                                pass
                            h0, q0 = read_prefix_cache_counters(engine)

                            async def _run_item(idx: int, it: dict[str, Any]) -> dict[str, Any]:
                                ids = tok_map[it["item_id"]]
                                ts0 = time.monotonic()
                                ft = None
                                last_out = None
                                async for out in engine.generate(
                                    TokensPrompt(prompt_token_ids=ids),
                                    sp_main,
                                    request_id=f"{config_id}_r{rep_id}_{ds_name}_{idx}",
                                ):
                                    if ft is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                                        ft = time.monotonic()
                                    last_out = out
                                t_end = time.monotonic()
                                comp = last_out.outputs[0]
                                n_in = len(ids)
                                n_out = len(comp.token_ids)
                                ttft_ms = round((ft - ts0) * 1000.0, 3) if ft is not None else None
                                tpot_ms = round((t_end - ft) * 1000.0 / float(n_out - 1), 3) if (ft is not None and n_out > 1) else None
                                e2e_s = round(t_end - ts0, 4)
                                return {
                                    "item_id": it["item_id"],
                                    "prompt_tokens": n_in,
                                    "output_tokens": n_out,
                                    "finish_reason": str(comp.finish_reason),
                                    "ttft_ms": ttft_ms,
                                    "tpot_ms": tpot_ms,
                                    "e2e_s": e2e_s,
                                    "output_text": comp.text,
                                }

                            m0 = monitor.mark()
                            if ds_name == "qmsum_shared_prefix":
                                # Wave 1: first query of each meeting populates shared prefix KV blocks cleanly;
                                # Wave 2: remaining 90 follow-up queries run concurrently inside the same timed window.
                                seen_grp: set[str] = set()
                                wave1, wave2 = [], []
                                for i, it in enumerate(items):
                                    gid = it.get("prefix_group_id") or it["item_id"].split("_q")[0]
                                    if gid not in seen_grp:
                                        seen_grp.add(gid)
                                        wave1.append((i, it))
                                    else:
                                        wave2.append((i, it))
                                r_w1 = await asyncio.gather(*(_run_item(i, it) for i, it in wave1))
                                r_w2 = await asyncio.gather(*(_run_item(i, it) for i, it in wave2))
                                item_recs = list(r_w1) + list(r_w2)
                            else:
                                item_recs = await asyncio.gather(*(_run_item(i, it) for i, it in enumerate(items)))
                            m1 = monitor.mark()
                            nv = monitor.summarize(m0, m1)
                            h1, q1 = read_prefix_cache_counters(engine)

                            hit_rate = None
                            if h0 is not None and h1 is not None and q0 is not None and q1 is not None and (q1 - q0) > 0:
                                hit_rate = round((h1 - h0) / (q1 - q0), 4)

                            _write_dataset_outputs_and_row(
                                rf, outputs_dir, cfg, ds_name, item_recs, nv,
                                compile_warmup_s, compile_warmup_j, hit_rate,
                            )
                finally:
                    engine.shutdown()

            asyncio.run(run_all_async())
        else:
            from vllm import LLM

            llm = LLM(**llm_kwargs)
            first_ids = next(iter(tok_map.values()))[:64]
            _ = llm.generate([TokensPrompt(prompt_token_ids=first_ids)] * 2, sp_warm, use_tqdm=False)
            m_init1 = monitor.mark()
            nv_init = monitor.summarize(m_init0, m_init1)
            compile_warmup_s = nv_init["q14_dur_s"]
            compile_warmup_j = nv_init["q14_gpu_energy_j"]
            print(f"[{config_id} r{rep_id}] LLM ready in {compile_warmup_s:.1f}s ({compile_warmup_j:.0f}J)", flush=True)

            with open(results_path, "a", encoding="utf-8") as rf:
                for ds_name in pending_ds:
                    items = by_ds.get(ds_name, [])
                    if not items:
                        continue
                    try:
                        llm.reset_prefix_cache()
                    except Exception:
                        pass
                    h0, q0 = read_prefix_cache_counters(llm)
                    reqs = [TokensPrompt(prompt_token_ids=tok_map[it["item_id"]]) for it in items]
                    m0 = monitor.mark()
                    if ds_name == "qmsum_shared_prefix":
                        seen_grp: set[str] = set()
                        w1_idx, w2_idx = [], []
                        for i, it in enumerate(items):
                            gid = it.get("prefix_group_id") or it["item_id"].split("_q")[0]
                            if gid not in seen_grp:
                                seen_grp.add(gid)
                                w1_idx.append(i)
                            else:
                                w2_idx.append(i)
                        outs_w1 = llm.generate([reqs[i] for i in w1_idx], sp_main, use_tqdm=False)
                        outs_w2 = llm.generate([reqs[i] for i in w2_idx], sp_main, use_tqdm=False)
                        ordered_pairs = list(zip([items[i] for i in w1_idx], outs_w1)) + list(zip([items[i] for i in w2_idx], outs_w2))
                    else:
                        outs = llm.generate(reqs, sp_main, use_tqdm=False)
                        ordered_pairs = list(zip(items, outs))
                    m1 = monitor.mark()
                    nv = monitor.summarize(m0, m1)
                    h1, q1 = read_prefix_cache_counters(llm)
                    hit_rate = None
                    if h0 is not None and h1 is not None and q0 is not None and q1 is not None and (q1 - q0) > 0:
                        hit_rate = round((h1 - h0) / (q1 - q0), 4)

                    item_recs = []
                    for it, out in ordered_pairs:
                        comp = out.outputs[0]
                        n_in = len(out.prompt_token_ids) if out.prompt_token_ids else len(tok_map[it["item_id"]])
                        n_out = len(comp.token_ids)
                        m = getattr(out, "metrics", None)
                        ttft_ms = tpot_ms = e2e_s = None
                        if m is not None:
                            base_t = getattr(m, "first_scheduled_time", None) or getattr(m, "arrival_time", None)
                            ft = getattr(m, "first_token_time", None)
                            fin = getattr(m, "finished_time", None)
                            if ft is not None and base_t is not None and ft >= base_t:
                                ttft_ms = round((ft - base_t) * 1000.0, 3)
                            if fin is not None and ft is not None and fin >= ft and n_out > 1:
                                tpot_ms = round((fin - ft) * 1000.0 / float(n_out - 1), 3)
                            if fin is not None and base_t is not None and fin >= base_t:
                                e2e_s = round(fin - base_t, 4)
                        item_recs.append(
                            {
                                "item_id": it["item_id"],
                                "prompt_tokens": n_in,
                                "output_tokens": n_out,
                                "finish_reason": str(comp.finish_reason),
                                "ttft_ms": ttft_ms,
                                "tpot_ms": tpot_ms,
                                "e2e_s": e2e_s,
                                "output_text": comp.text,
                            }
                        )
                    _write_dataset_outputs_and_row(
                        rf, outputs_dir, cfg, ds_name, item_recs, nv,
                        compile_warmup_s, compile_warmup_j, hit_rate,
                    )
    finally:
        monitor.stop()


def _write_dataset_outputs_and_row(
    rf: Any,
    outputs_dir: Path,
    cfg: dict[str, Any],
    ds_name: str,
    item_recs: list[dict[str, Any]],
    nv: dict[str, Any],
    compile_warmup_s: float,
    compile_warmup_j: float,
    hit_rate: float | None,
) -> None:
    config_id = cfg["config_id"]
    rep_id = int(cfg.get("rep_id", 1))
    out_gz = outputs_dir / f"{config_id}_r{rep_id}_{ds_name}.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        for r in item_recs:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(item_recs)
    tot_in = sum(r["prompt_tokens"] for r in item_recs)
    tot_out = sum(r["output_tokens"] for r in item_recs)
    n_cap = sum(1 for r in item_recs if r["finish_reason"] == "length")
    ttfts = [r["ttft_ms"] for r in item_recs if r["ttft_ms"] is not None]
    tpots = [r["tpot_ms"] for r in item_recs if r["tpot_ms"] is not None]
    e2es = [r["e2e_s"] for r in item_recs if r["e2e_s"] is not None]

    dur = nv["q14_dur_s"]
    ej = nv["q14_gpu_energy_j"]
    row = {
        "run_stage": "stage1_1xH100",
        "config_id": config_id,
        "eval_split": cfg["eval_pool"],
        "rep_id": rep_id,
        "config_role": cfg.get("config_role", ""),
        "dataset": ds_name,
        "model": "Qwen3-14B",
        "tp_size": 1,
        "attention_backend": cfg["attention_backend"],
        "compilation_mode": cfg["compilation_mode"],
        "cudagraph_mode": cfg["cudagraph_mode"],
        "quantization": cfg["quantization"],
        "kv_cache_dtype": cfg["kv_cache_dtype"],
        "enable_prefix_caching": cfg["enable_prefix_caching"],
        "chunked_prefill_budget": cfg["chunked_prefill_budget"],
        "max_num_seqs": cfg["max_num_seqs"],
        "block_size": cfg["block_size"],
        "gpu_memory_utilization": cfg["gpu_memory_utilization"],
        "speculative_method": cfg["speculative_method"],
        "gpu_freq_mhz": "default",
        "status": "ok",
        "error_msg": "",
        "compile_warmup_s": compile_warmup_s,
        "compile_warmup_j": compile_warmup_j,
        "n_prompts": n,
        "q14_in_tok_mean": round(tot_in / max(1, n), 2),
        "q14_out_tok_mean": round(tot_out / max(1, n), 2),
        "q14_num_length_capped": n_cap,
        "q14_out_tok_s": round(tot_out / max(1e-6, dur), 2),
        "q14_total_tok_s": round((tot_in + tot_out) / max(1e-6, dur), 2),
        "q14_ttft_p50_ms": _percentile(ttfts, 50),
        "q14_ttft_p95_ms": _percentile(ttfts, 95),
        "q14_tpot_p50_ms": _percentile(tpots, 50),
        "q14_tpot_p95_ms": _percentile(tpots, 95),
        "q14_e2e_p50_s": _percentile(e2es, 50),
        "q14_e2e_p95_s": _percentile(e2es, 95),
        "q14_j_per_req": round(ej / max(1, n), 4),
        "q14_mj_per_out_tok": round((ej * 1000.0) / max(1, tot_out), 3),
        "q14_mj_per_total_tok": round((ej * 1000.0) / max(1, tot_in + tot_out), 3),
        "q14_prefix_cache_hit_rate": hit_rate,
        "outputs_file": out_gz.name,
        **nv,
    }
    rf.write(json.dumps(row) + "\n")
    rf.flush()
    print(
        f"  [{config_id} r{rep_id}] {ds_name:20s} | {row['q14_out_tok_s']:6.0f} tok/s | "
        f"{row['q14_mj_per_out_tok']:6.1f} mJ/tok | {row['q14_j_per_req']:5.1f} J/req | "
        f"TTFTp50={row['q14_ttft_p50_ms']}ms | hit={hit_rate} | {row['q14_avg_pwr_w']:.0f}W",
        flush=True,
    )


def run_shard_supervisor(args: argparse.Namespace) -> None:
    """Iterate configs in this shard, spawning a fresh subprocess per config with full resumability."""
    with open(args.configs_json, encoding="utf-8") as f:
        doe = json.load(f)
    with open(args.cap_json, encoding="utf-8") as f:
        cap = json.load(f)

    pool_key = {"train": "train_configs", "blind": "blind_configs", "stability": "stability_configs"}[args.pool]
    configs = [c for c in doe[pool_key] if int(c["shard_idx"]) == int(args.shard_idx)]
    datasets = TRAIN_DATASETS if args.pool in ("train", "stability") else BLIND_DATASETS

    out_root = Path(args.output_dir)
    results_path = out_root / "results" / f"{args.pool}_shard_{args.shard_idx}.jsonl"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, int, str]] = set()
    if results_path.exists():
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    done_keys.add((r["config_id"], int(r.get("rep_id", 1)), r["dataset"]))
                except Exception:
                    pass

    print(
        f"[Shard {args.pool}_{args.shard_idx}] assigned={len(configs)} configs x {len(datasets)} datasets "
        f"(already_done={len(done_keys)} rows, engine_mode={cap.get('engine_mode')})",
        flush=True,
    )

    for idx, cfg in enumerate(configs, 1):
        cid = cfg["config_id"]
        rep = int(cfg.get("rep_id", 1))
        pending = [d for d in datasets if (cid, rep, d) not in done_keys]
        if not pending:
            print(f"[{idx}/{len(configs)}] SKIP {cid} r{rep} (all {len(datasets)} datasets done)", flush=True)
            continue

        print(f"[{idx}/{len(configs)}] START {cid} r{rep} ({len(pending)} datasets) cfg={cfg}", flush=True)
        env = os.environ.copy()
        env.pop("VLLM_FLASH_ATTN_VERSION", None)
        shard_tag = f"{args.pool}_shard_{args.shard_idx}"
        env["VLLM_CACHE_ROOT"] = str(out_root / "vllm_cache" / shard_tag)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(out_root / "inductor_cache" / shard_tag)
        env["TRITON_CACHE_DIR"] = str(out_root / "triton_cache" / shard_tag)
        if cfg["attention_backend"] == "FLASH_ATTN_V3":
            env["VLLM_FLASH_ATTN_VERSION"] = "3"
        elif cfg["attention_backend"] == "FLASH_ATTN_V2":
            env["VLLM_FLASH_ATTN_VERSION"] = "2"

        cmd = [
            sys.executable,
            __file__,
            "--single-config-json", json.dumps(cfg),
            "--pending-datasets-json", json.dumps(pending),
            "--model", args.model,
            "--base-prompts-gz", args.base_prompts_gz,
            "--sp-prompts-gz", args.sp_prompts_gz,
            "--output-dir", args.output_dir,
            "--results-jsonl", str(results_path),
            "--attn-flag-mode", str(cap.get("attn_flag_mode", "kwarg")),
            "--engine-mode", str(cap.get("engine_mode", "async_llm")),
        ]
        wait_for_gpu_clean()
        proc = subprocess.Popen(cmd, env=env, text=True, start_new_session=True)
        try:
            rc = proc.wait(timeout=2400)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()
            rc = -9
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            wait_for_gpu_clean()

        # Reload done_keys and mark any uncompleted datasets as oom/error so we don't spin forever
        now_done: set[tuple[str, int, str]] = set()
        if results_path.exists():
            with open(results_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            r = json.loads(line)
                            now_done.add((r["config_id"], int(r.get("rep_id", 1)), r["dataset"]))
                        except Exception:
                            pass
        missing = [d for d in pending if (cid, rep, d) not in now_done]
        if missing and rc != 0:
            status_str = "timeout" if rc == -9 else "error_or_oom"
            print(f"  [WARN] {cid} r{rep} exited rc={rc}; recording {status_str} for {len(missing)} datasets", flush=True)
            with open(results_path, "a", encoding="utf-8") as rf:
                for ds_name in missing:
                    err_row = {
                        "run_stage": "stage1_1xH100",
                        "config_id": cid,
                        "eval_split": cfg["eval_pool"],
                        "rep_id": rep,
                        "config_role": cfg.get("config_role", ""),
                        "dataset": ds_name,
                        "model": "Qwen3-14B",
                        "tp_size": 1,
                        **{k: cfg[k] for k in ["attention_backend", "compilation_mode", "cudagraph_mode", "quantization", "kv_cache_dtype", "enable_prefix_caching", "chunked_prefill_budget", "max_num_seqs", "block_size", "gpu_memory_utilization", "speculative_method"]},
                        "gpu_freq_mhz": "default",
                        "status": status_str,
                        "error_msg": f"subprocess_rc={rc}",
                    }
                    rf.write(json.dumps(err_row) + "\n")
        done_keys = now_done

    print(f"[DONE Shard {args.pool}_{args.shard_idx}] finished cleanly", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", choices=["train", "blind", "stability"], default="train")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--configs-json", default="")
    p.add_argument("--cap-json", default="")
    p.add_argument("--model", required=True)
    p.add_argument("--base-prompts-gz", required=True)
    p.add_argument("--sp-prompts-gz", required=True)
    p.add_argument("--output-dir", required=True)
    # Internal subprocess mode args
    p.add_argument("--single-config-json", default="")
    p.add_argument("--pending-datasets-json", default="")
    p.add_argument("--results-jsonl", default="")
    p.add_argument("--attn-flag-mode", default="kwarg")
    p.add_argument("--engine-mode", default="async_llm")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.single_config_json:
        run_single_config_subprocess(a)
    else:
        run_shard_supervisor(a)
