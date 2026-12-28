#!/usr/bin/env python3
"""Multi-model H100 execution & NVML energy collector for BSC MareNostrum 5 (vLLM).

Runs two complementary passes over the 18-dataset benchmark:
  1. Batched per-dataset pass (continuous batching at max_num_seqs=batch_size):
     - All prompts grouped by dataset (18 datasets, N=1,735)
     - Captures per-prompt L_in, L_out, tokenizer geometry, finish_reason, latency/TTFT (if exposed),
       output text, AND per-dataset NVML hardware energy (J), power (W), mJ/token, throughput,
       peak VRAM, utilization, and 100 ms traces.
  2. Isolated B=1 per-prompt pass (on core_612 subset, or all prompts if requested):
     - Captures isolated per-prompt NVML hardware energy (nvmlDeviceGetTotalEnergyConsumption),
       power (avg & peak W), peak VRAM, avg util, latency, and mJ/token for every individual item_id.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


class NVMLMonitor:
    """Continuous 50 ms NVML sampler + exact hardware cumulative energy counter (mJ)."""

    def __init__(self, num_gpus: int, sample_interval_s: float = 0.05) -> None:
        pynvml.nvmlInit()
        total = pynvml.nvmlDeviceGetCount()
        self.gpu_indices = list(range(min(num_gpus, total)))
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices]
        self.gpu_names = [str(pynvml.nvmlDeviceGetName(h)) for h in self.handles]
        self.sample_interval_s = sample_interval_s

        # Test hardware cumulative millijoule counter support
        self.has_energy_counter = True
        try:
            _ = [pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]
        except Exception as e:
            print(f"[NVML] Hardware total energy counter unavailable ({e}); falling back to power integration", flush=True)
            self.has_energy_counter = False

        print(
            f"[NVML] Active GPUs={self.gpu_indices} ({self.gpu_names[0] if self.gpu_names else 'none'}) "
            f"hw_energy_counter={self.has_energy_counter}",
            flush=True,
        )

        self._lock = threading.Lock()
        self._active = False
        self._thread: threading.Thread | None = None
        self._t: list[float] = []
        self._power: list[list[float]] = []
        self._mem: list[list[float]] = []
        self._util: list[list[float]] = []

    def start(self) -> None:
        self._active = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(0.25)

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
            pw, mm, ut = [], [], []
            for h in self.handles:
                try:
                    pw.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
                except Exception:
                    pw.append(0.0)
                try:
                    mm.append(pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024.0 * 1024.0))
                except Exception:
                    mm.append(0.0)
                try:
                    ut.append(float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu))
                except Exception:
                    ut.append(0.0)
            with self._lock:
                self._t.append(now)
                self._power.append(pw)
                self._mem.append(mm)
                self._util.append(ut)
            time.sleep(self.sample_interval_s)

    def read_energy_mj(self) -> list[int] | None:
        if not self.has_energy_counter:
            return None
        try:
            return [int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h)) for h in self.handles]
        except Exception:
            return None

    def mark(self) -> dict[str, Any]:
        with self._lock:
            idx = len(self._t)
        return {
            "t_mono": time.monotonic(),
            "idx": idx,
            "energy_mj": self.read_energy_mj(),
        }

    def summarize(self, m0: dict[str, Any], m1: dict[str, Any], include_trace: bool = False) -> dict[str, Any]:
        dur_s = max(1e-6, m1["t_mono"] - m0["t_mono"])
        with self._lock:
            i0 = max(0, m0["idx"] - 1)
            i1 = len(self._t) if m1["idx"] <= m0["idx"] else m1["idx"]
            ts = list(self._t[i0:i1])
            pw = list(self._power[i0:i1])
            mm = list(self._mem[i0:i1])
            ut = list(self._util[i0:i1])

        # Filter strictly inside [t0, t1] if we have multiple samples
        t0, t1 = m0["t_mono"], m1["t_mono"]
        filt = [(t, p, m, u) for (t, p, m, u) in zip(ts, pw, mm, ut) if t0 <= t <= t1]
        if filt:
            ts, pw, mm, ut = [list(x) for x in zip(*filt)]

        if pw:
            pw_arr = np.asarray(pw, dtype=np.float64)  # (S, G)
            mm_arr = np.asarray(mm, dtype=np.float64)
            ut_arr = np.asarray(ut, dtype=np.float64)
            per_gpu_pw = pw_arr.mean(axis=0)
            sum_pw_series = pw_arr.sum(axis=1)
            sampled_avg_pw = float(sum_pw_series.mean())
            peak_pw = float(sum_pw_series.max())
            peak_mem_mb = float(mm_arr.max())
            avg_util_pct = float(ut_arr.mean())
            per_gpu_dict = {str(g): round(float(per_gpu_pw[j]), 2) for j, g in enumerate(self.gpu_indices)}
        else:
            sampled_avg_pw = 0.0
            peak_pw = 0.0
            peak_mem_mb = 0.0
            avg_util_pct = 0.0
            per_gpu_dict = {}

        hw_energy_j = None
        hw_per_gpu_j = {}
        if m0["energy_mj"] is not None and m1["energy_mj"] is not None:
            deltas = []
            valid = True
            for j, (e0, e1) in enumerate(zip(m0["energy_mj"], m1["energy_mj"])):
                d_mj = e1 - e0
                if d_mj < 0:
                    valid = False
                    break
                deltas.append(d_mj / 1000.0)
                hw_per_gpu_j[str(self.gpu_indices[j])] = round(d_mj / 1000.0, 4)
            if valid:
                hw_energy_j = float(sum(deltas))

        if hw_energy_j is not None and hw_energy_j > 0.0:
            energy_j = hw_energy_j
            avg_power_w = energy_j / dur_s
            energy_source = "nvml_hw_counter"
        else:
            energy_j = sampled_avg_pw * dur_s
            avg_power_w = sampled_avg_pw
            energy_source = "nvml_power_avg"

        res: dict[str, Any] = {
            "duration_s": round(dur_s, 6),
            "gpu_energy_j": round(energy_j, 4),
            "gpu_avg_power_w": round(avg_power_w, 2),
            "gpu_sampled_avg_power_w": round(sampled_avg_pw, 2),
            "gpu_peak_power_w": round(peak_pw, 2),
            "gpu_peak_mem_mb": round(peak_mem_mb, 1),
            "gpu_avg_util_pct": round(avg_util_pct, 2),
            "per_gpu_avg_power_w": per_gpu_dict,
            "per_gpu_hw_energy_j": hw_per_gpu_j,
            "energy_source": energy_source,
            "n_nvml_samples": len(pw),
        }
        if include_trace:
            # Downsample to ~100 ms (every 2nd sample at 50 ms) for compact traces
            step = 2 if len(ts) > 20 else 1
            trace = []
            for k in range(0, len(ts), step):
                trace.append(
                    {
                        "t_s": round(ts[k] - t0, 3),
                        "power_w": [round(x, 1) for x in pw[k]],
                        "mem_mb": [round(x, 1) for x in mm[k]],
                        "util_pct": [round(x, 1) for x in ut[k]],
                    }
                )
            res["trace"] = trace
        return res


def detect_max_model_len(model_path: str, cli_max_len: int) -> int:
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    model_max = getattr(tc, "max_position_embeddings", None) or getattr(cfg, "max_position_embeddings", None)
    if model_max is not None and int(model_max) > 0:
        eff = min(int(cli_max_len), int(model_max))
        print(f"[Config] model max_position_embeddings={model_max}, effective max_model_len={eff}", flush=True)
        return eff
    return int(cli_max_len)


def format_and_tokenize(
    tokenizer: Any,
    prompt_text: str,
    max_input_tokens: int,
    disable_thinking: bool,
) -> tuple[list[int], dict[str, Any]]:
    """Apply chat template (single user message), disable thinking if supported, and head+tail truncate token IDs."""
    # Raw prompt tokenizer geometry (without chat template overhead)
    raw_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    n_raw = max(1, len(raw_ids))
    tok_geom = {
        "raw_prompt_tokens": len(raw_ids),
        "chars_per_token": round(len(prompt_text) / float(n_raw), 4),
        "unique_token_ratio": round(len(set(raw_ids)) / float(n_raw), 5),
    }

    messages = [{"role": "user", "content": prompt_text}]
    ids: list[int] | None = None
    if getattr(tokenizer, "chat_template", None):
        if disable_thinking:
            try:
                out = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
                ids = list(out["input_ids"]) if hasattr(out, "keys") else list(out)
            except TypeError:
                ids = None
            except Exception:
                ids = None
        if ids is None:
            try:
                out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                ids = list(out["input_ids"]) if hasattr(out, "keys") else list(out)
            except Exception:
                ids = None
    if ids is None:
        ids = tokenizer.encode(prompt_text, add_special_tokens=True)

    was_truncated = False
    if len(ids) > max_input_tokens:
        was_truncated = True
        head_n = int(max_input_tokens * 0.65)
        tail_n = max_input_tokens - head_n
        ids = ids[:head_n] + ids[-tail_n:]

    tok_geom["chat_prompt_tokens"] = len(ids)
    tok_geom["was_token_truncated"] = was_truncated
    return ids, tok_geom


def extract_vllm_metrics(req_out: Any) -> dict[str, Any]:
    m = getattr(req_out, "metrics", None)
    if m is None:
        return {"vllm_ttft_ms": None, "vllm_decode_ms": None, "vllm_e2e_ms": None}
    arr = getattr(m, "arrival_time", None)
    sched = getattr(m, "first_scheduled_time", None)
    ft = getattr(m, "first_token_time", None)
    fin = getattr(m, "finished_time", None)
    base = sched if sched is not None else arr
    ttft_ms = round((ft - base) * 1000.0, 3) if (ft is not None and base is not None and ft >= base) else None
    decode_ms = round((fin - ft) * 1000.0, 3) if (fin is not None and ft is not None and fin >= ft) else None
    e2e_ms = round((fin - base) * 1000.0, 3) if (fin is not None and base is not None and fin >= base) else None
    return {"vllm_ttft_ms": ttft_ms, "vllm_decode_ms": decode_ms, "vllm_e2e_ms": e2e_ms}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--param-count-b", type=float, required=True)
    p.add_argument("--prompts-gz", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--language-model-only", action="store_true")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--skip-batched", action="store_true")
    p.add_argument("--skip-b1", action="store_true")
    p.add_argument("--b1-all", action="store_true", help="Run B=1 on all prompts instead of only core_612")
    p.add_argument("--smoke-n", type=int, default=0, help="If >0, run quick smoke test on first N prompts")
    return p.parse_args()


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["item_id"])
                except Exception:
                    pass
    return done


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    prompts: list[dict[str, Any]] = []
    with gzip.open(args.prompts_gz, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    if args.smoke_n > 0:
        prompts = prompts[: args.smoke_n]
    print(f"[Init] Loaded {len(prompts)} prompts for {args.model_label} (TP={args.tp})", flush=True)

    eff_max_len = detect_max_model_len(args.model, args.max_model_len)
    max_input_tokens = max(512, eff_max_len - args.max_output_tokens - 64)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenized: dict[str, tuple[list[int], dict[str, Any]]] = {}
    t_tok = time.time()
    for p in prompts:
        tokenized[p["item_id"]] = format_and_tokenize(
            tokenizer, p["exec_prompt"], max_input_tokens, args.disable_thinking
        )
    n_trunc = sum(1 for _, (_, g) in tokenized.items() if g["was_token_truncated"])
    print(
        f"[Tokenize] Done {len(prompts)} prompts in {time.time() - t_tok:.1f}s "
        f"(max_input_tokens={max_input_tokens}, token_truncated={n_trunc})",
        flush=True,
    )

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "max_model_len": eff_max_len,
        "max_num_seqs": args.batch_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": "auto",
        "trust_remote_code": True,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": False,
        "disable_log_stats": True,
    }
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True

    t_load = time.time()
    print(f"[vLLM] Loading {args.model_label} with {llm_kwargs}", flush=True)
    llm = LLM(**llm_kwargs)
    load_s = round(time.time() - t_load, 2)
    print(f"[vLLM] Loaded {args.model_label} in {load_s}s", flush=True)

    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_output_tokens)

    # Warmup 2 short prompts outside timing
    warm_ids = [tokenized[prompts[0]["item_id"]][0][:64]] * 2
    _ = llm.generate([TokensPrompt(prompt_token_ids=w) for w in warm_ids], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    print("[vLLM] Warmup complete", flush=True)

    monitor = NVMLMonitor(num_gpus=args.tp, sample_interval_s=0.05)
    monitor.start()

    meta_common = {
        "model_label": args.model_label,
        "model_path": args.model,
        "family": args.family,
        "param_count_b": args.param_count_b,
        "tp_size": args.tp,
        "num_gpus": args.tp,
        "max_model_len": eff_max_len,
        "max_output_tokens": args.max_output_tokens,
        "batch_size": args.batch_size,
        "gpu_names": monitor.gpu_names,
        "load_time_s": load_s,
    }
    with open(out_dir / "run_meta.json", "w") as mf:
        json.dump(meta_common, mf, indent=2)

    try:
        # ==================== PASS 1: BATCHED PER-DATASET (ALL PROMPTS) ====================
        if not args.skip_batched:
            by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for p in prompts:
                by_ds[p["dataset"]].append(p)

            batched_prompt_path = out_dir / "per_prompt_batched.jsonl"
            batched_ds_path = out_dir / "per_dataset_batched.jsonl"
            done_ds: set[str] = set()
            if batched_ds_path.exists():
                with open(batched_ds_path) as f:
                    for line in f:
                        if line.strip():
                            done_ds.add(json.loads(line)["dataset"])

            print(f"[Pass 1: Batched] {len(by_ds)} datasets ({len(done_ds)} already done), B={args.batch_size}", flush=True)
            with open(batched_prompt_path, "a", encoding="utf-8") as bpf, open(batched_ds_path, "a", encoding="utf-8") as bdf:
                for ds_name in sorted(by_ds.keys()):
                    if ds_name in done_ds:
                        print(f"  [Batched SKIP] {ds_name}", flush=True)
                        continue
                    ds_items = by_ds[ds_name]
                    req_inputs = [TokensPrompt(prompt_token_ids=tokenized[it["item_id"]][0]) for it in ds_items]
                    m0 = monitor.mark()
                    outputs = llm.generate(req_inputs, sampling, use_tqdm=False)
                    m1 = monitor.mark()
                    nv = monitor.summarize(m0, m1, include_trace=True)

                    trace = nv.pop("trace", [])
                    trace_path = traces_dir / f"{ds_name}_bs{args.batch_size}_gpu_trace.json"
                    with open(trace_path, "w") as tf:
                        json.dump({"model_label": args.model_label, "dataset": ds_name, "batch_size": args.batch_size, "samples": trace}, tf)

                    tot_in = 0
                    tot_out = 0
                    n_len_cap = 0
                    for it, out in zip(ds_items, outputs):
                        comp = out.outputs[0]
                        n_in = len(out.prompt_token_ids) if out.prompt_token_ids else tokenized[it["item_id"]][1]["chat_prompt_tokens"]
                        n_out = len(comp.token_ids)
                        fin = str(comp.finish_reason)
                        if fin == "length":
                            n_len_cap += 1
                        tot_in += n_in
                        tot_out += n_out
                        vm = extract_vllm_metrics(out)
                        rec = {
                            "mode": "batched",
                            "model_label": args.model_label,
                            "family": args.family,
                            "param_count_b": args.param_count_b,
                            "tp_size": args.tp,
                            "batch_size": args.batch_size,
                            "item_id": it["item_id"],
                            "split_group": it["split_group"],
                            "dataset": ds_name,
                            "true_category": it["true_category"],
                            "is_core_612": it["is_core_612"],
                            "original_chars": it["original_chars"],
                            **tokenized[it["item_id"]][1],
                            "prompt_tokens": n_in,
                            "output_tokens": n_out,
                            "finish_reason": fin,
                            **vm,
                            "output_text": comp.text,
                        }
                        bpf.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    dur = nv["duration_s"]
                    ds_summary = {
                        "mode": "batched",
                        "model_label": args.model_label,
                        "family": args.family,
                        "param_count_b": args.param_count_b,
                        "tp_size": args.tp,
                        "batch_size": args.batch_size,
                        "dataset": ds_name,
                        "split_group": ds_items[0]["split_group"],
                        "true_category": ds_items[0]["true_category"],
                        "num_prompts": len(ds_items),
                        "total_input_tokens": tot_in,
                        "total_output_tokens": tot_out,
                        "mean_input_tokens": round(tot_in / max(1, len(ds_items)), 2),
                        "mean_output_tokens": round(tot_out / max(1, len(ds_items)), 2),
                        "num_length_capped": n_len_cap,
                        "throughput_out_tok_s": round(tot_out / max(1e-6, dur), 2),
                        "throughput_total_tok_s": round((tot_in + tot_out) / max(1e-6, dur), 2),
                        "gpu_mj_per_output_token": round((nv["gpu_energy_j"] * 1000.0) / max(1, tot_out), 3),
                        "gpu_j_per_request": round(nv["gpu_energy_j"] / max(1, len(ds_items)), 4),
                        "trace_file": str(trace_path),
                        **nv,
                    }
                    bdf.write(json.dumps(ds_summary) + "\n")
                    bpf.flush()
                    bdf.flush()
                    print(
                        f"  [Batched] {ds_name:16s} n={len(ds_items):3d} | L_in={ds_summary['mean_input_tokens']:6.0f} "
                        f"L_out={ds_summary['mean_output_tokens']:5.0f} | dur={dur:5.1f}s | {ds_summary['throughput_out_tok_s']:6.0f} tok/s | "
                        f"{nv['gpu_avg_power_w']:5.0f}W | {ds_summary['gpu_mj_per_output_token']:6.1f} mJ/tok ({nv['energy_source']})",
                        flush=True,
                    )

        # ==================== PASS 2: ISOLATED B=1 PER-PROMPT NVML ====================
        if not args.skip_b1:
            b1_items = prompts if (args.b1_all or args.smoke_n > 0) else [p for p in prompts if p.get("is_core_612")]
            if args.smoke_n > 0:
                b1_items = prompts[: min(4, len(prompts))]
            b1_path = out_dir / "per_prompt_b1.jsonl"
            done_b1 = load_done_ids(b1_path)
            todo_b1 = [p for p in b1_items if p["item_id"] not in done_b1]
            print(f"[Pass 2: B=1] total={len(b1_items)}, already_done={len(done_b1)}, todo={len(todo_b1)}", flush=True)

            t_b1_start = time.time()
            with open(b1_path, "a", encoding="utf-8") as f1:
                for idx, it in enumerate(todo_b1, 1):
                    req = [TokensPrompt(prompt_token_ids=tokenized[it["item_id"]][0])]
                    m0 = monitor.mark()
                    out = llm.generate(req, sampling, use_tqdm=False)[0]
                    m1 = monitor.mark()
                    nv = monitor.summarize(m0, m1, include_trace=False)

                    comp = out.outputs[0]
                    n_in = len(out.prompt_token_ids) if out.prompt_token_ids else tokenized[it["item_id"]][1]["chat_prompt_tokens"]
                    n_out = len(comp.token_ids)
                    vm = extract_vllm_metrics(out)
                    lat_ms = round(nv["duration_s"] * 1000.0, 3)
                    tpot_ms = round(lat_ms / max(1, n_out), 3)
                    if vm["vllm_decode_ms"] is not None and n_out > 1:
                        tpot_ms = round(vm["vllm_decode_ms"] / float(n_out - 1), 3)

                    rec = {
                        "mode": "b1",
                        "model_label": args.model_label,
                        "family": args.family,
                        "param_count_b": args.param_count_b,
                        "tp_size": args.tp,
                        "batch_size": 1,
                        "item_id": it["item_id"],
                        "split_group": it["split_group"],
                        "dataset": it["dataset"],
                        "true_category": it["true_category"],
                        "is_core_612": it["is_core_612"],
                        "original_chars": it["original_chars"],
                        **tokenized[it["item_id"]][1],
                        "prompt_tokens": n_in,
                        "output_tokens": n_out,
                        "finish_reason": str(comp.finish_reason),
                        "total_latency_ms": lat_ms,
                        "tpot_ms": tpot_ms,
                        **vm,
                        "gpu_mj_per_output_token": round((nv["gpu_energy_j"] * 1000.0) / max(1, n_out), 3),
                        **nv,
                    }
                    f1.write(json.dumps(rec) + "\n")
                    if idx % 25 == 0 or idx == len(todo_b1):
                        f1.flush()
                        elapsed = time.time() - t_b1_start
                        rate = idx / max(0.1, elapsed)
                        eta_min = (len(todo_b1) - idx) / max(1e-4, rate) / 60.0
                        print(
                            f"  [B=1] {idx}/{len(todo_b1)} | last={it['item_id']} ({n_in}->{n_out} tok, "
                            f"{lat_ms:.0f}ms, {nv['gpu_energy_j']:.2f}J, {nv['gpu_avg_power_w']:.0f}W) | "
                            f"elapsed={elapsed/60:.1f}m ETA={eta_min:.1f}m",
                            flush=True,
                        )
    finally:
        monitor.stop()

    print(f"[DONE] {args.model_label} finished cleanly -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
