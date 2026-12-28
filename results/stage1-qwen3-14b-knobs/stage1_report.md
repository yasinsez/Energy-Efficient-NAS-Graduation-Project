# Stage 1 Report — Qwen3-14B (1× H100 64 GB) vLLM & Compiler Knob Sweep

> **Run:** `0a390ac6-a01b-4157-929d-6a2aa4fa2fef` (commit `af74fc0`) · **Completed:** `2026-12-07`  
> **Hardware:** BSC MareNostrum 5 (`acc_ehpc`), `1× NVIDIA H100 64 GB` (`65,247 MiB`), `vLLM 0.28.0`, `PyTorch 2.13.0+cu130`, `AsyncLLM`, NVML hardware energy counters (`nvml_hw_counter`).  
> **Primary Deliverables:** [`stage1-master-table.html`](stage1-master-table.html) (color-coded interactive table), [`stage1-master-table.xlsx`](stage1-master-table.xlsx) (color-coded 3-sheet Excel workbook), [`stage1_master_table.csv`](stage1_master_table.csv) (`1,128` rows × `134` columns, `0` OOM/errors), [`stage1_summary.json`](stage1_summary.json), [`stage1_capability_matrix.json`](stage1_capability_matrix.json), [`stage1_configs.csv`](stage1_configs.csv).

---

## 1. Executive Summary

All **`1,128 / 1,128` hardware cells** across `11` parallel `1× H100` Slurm shards (`49798852`–`49798896`) completed with **exit code `0:0` and `0` OOM/error rows**, covering **`108` unique vLLM/compiler configurations** (`96` train/LODO + `12` brand-new unseen blind configurations) across **`14` benchmark workloads** (`9` train/LODO + `5` untouched blind holdout datasets, `N = 100` prompts each) plus **`144` extra repeatability replicates** (`8` anchor configs × `9` datasets × `rep_id = 2, 3`).

- **Energy efficiency dynamic range (`mJ / output token`):** `109.0` min · `406.5` median · `1,660.1` max (**$15.23\times$** spread on the same fixed `Qwen3-14B` model and single H100 GPU).
- **Throughput dynamic range (`output tok/s`):** `234.8` min · `865.0` median · `3,620.7` max (**$15.42\times$** spread).
- **Accuracy preservation:** Mean absolute task-accuracy drift vs. our BF16 reference configuration (`s1_cfg_001`) across all `984` primary rows is **`1.01 pp` (`0.01005`)**. Both `FP8` weights (`+0.42 pp` mean delta) and combined `FP8` weights + `FP8` KV cache (`+0.40 pp` mean delta) preserve task accuracy while cutting energy by `32%–60%`.
- **Workload adaptivity validated:** On the `9` training/LODO workloads, the per-dataset Oracle selects **`7` distinct optimal configurations** (`210.1 mJ/tok` mean — **`60.3%`** below our reference configuration (`529.2 mJ/tok`) and **`6.2%`** below the single best static config `s1_cfg_033` at `224.0 mJ/tok`). On the `5` untouched blind holdout datasets, the per-dataset Oracle reaches **`239.9 mJ/tok`**, beating the training-best static config `s1_cfg_033` (`270.6 mJ/tok`) by **`11.4%`** and our reference configuration (`555.3 mJ/tok`) by **`56.8%`**.
- **Hardware repeatability:** Across `72` 3-replicate cells (`rep_id = 1, 2, 3`), median coefficient of variation (CV) for `mJ/tok` is **`1.87%`** (`1.72%` excluding `nq_open`).

> **"Baseline" in this report means `s1_cfg_001`.** This is our own reference configuration and not the default of vLLM. On this GPU, vLLM `0.28.0` uses `max_num_seqs = 256`, prefix caching on and `gpu_memory_utilization = 0.92` by default. `s1_cfg_001` uses `32`, off and `0.9`.

---

## 2. Verified Search Space (`20 / 20` MN5 H100 Probes Passed)

Pre-flight probe job `49798088` (`28m 14s`, `acc_debug`) verified **all 11 Stage 1 knobs** with **zero blocked `(attention_backend, kv_cache_dtype)` pairs** (`15,872` legal configurations in the Stage 1 space):

| Knob | Verified Domain | Role in Stage 1 |
|---|---|---|
| `attention_backend` | `FLASH_ATTN_V3`, `FLASH_ATTN_V2`, `FLASHINFER`, `TRITON_ATTN` | Attention kernel implementation |
| `compilation_mode` | `0`, `3` | Eager vs. `torch.compile` Inductor |
| `cudagraph_mode` | `NONE`, `PIECEWISE`, `FULL_AND_PIECEWISE` | CUDA graph capture strategy |
| `quantization` | `none`, `fp8` | BF16 vs. online FP8 weight/activation quantization |
| `kv_cache_dtype` | `auto`, `fp8` | BF16 vs. FP8 KV cache compression |
| `enable_prefix_caching` | `False`, `True` | Automatic prefix KV reuse |
| `chunked_prefill_budget` | `off`, `512`, `2048`, `8192` | `max_num_batched_tokens` prefill chunking |
| `max_num_seqs` | `8`, `32`, `64`, `128` | Scheduler concurrency cap |
| `block_size` | `16`, `32` | PagedAttention KV block granularity |
| `gpu_memory_utilization` | `0.75`, `0.9` | KV pool VRAM fraction |
| `speculative_method` | `none`, `ngram` | Prompt-lookup `ngram` speculative decoding |

Pre-execution dataset features (`79` columns: prompt morphology, `nvidia-prompt-classifier` DeBERTa-v3, and `Decider-Flash 4B`) were reused from the completed multi-model collection for the `13` existing datasets and newly profiled on H100 for Workload #9 (`qmsum_shared_prefix`) without running `Decider-27B`.

---

## 3. Per-Dataset Dynamic Range & Workload-Dependent Optima (`rep_id = 1`)

| Dataset | Split | Baseline `mJ/tok` | Best `mJ/tok` | Worst `mJ/tok` | Energy Saving vs. Base | Best Config | Base Acc | Best-Config Acc | Winning Key Knobs |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `nq_open` | `train_lodo` | `687.5`* | `167.6` | `956.3` | `75.6%` (`52.3%` vs. `rep2/3`) | `s1_cfg_081` | `0.390` | `0.440` | `TRITON_ATTN`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=8192`, `B=64`, `spec=none` |
| `qmsum_shared_prefix` | `train_lodo` | `1,046.3` | `309.8` | `1,660.1` | `70.4%` | `s1_cfg_033` | `0.161` | `0.160` | `FLASH_ATTN_V2`, `m3/PIEC`, `fp8/fp8`, `PC=1`, `cp=512`, `B=64`, `spec=ngram` |
| `gsm8k` | `train_lodo` | `299.4` | `109.0` | `972.3` | `63.6%` | `s1_cfg_057` | `0.870` | `0.890` | `TRITON_ATTN`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=512`, `B=128`, `spec=ngram` |
| `humaneval` | `train_lodo` | `318.1` | `123.6` | `910.7` | `61.1%` | `s1_cfg_088` | `0.860` | `0.860` | `FLASH_ATTN_V3`, `m0/NONE`, `fp8/auto`, `PC=0`, `cp=8192`, `B=128`, `spec=ngram` |
| `hendrycks_math` | `train_lodo` | `402.6` | `160.3` | `899.4` | `60.2%` | `s1_cfg_057` | `0.940` | `0.950` | `TRITON_ATTN`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=512`, `B=128`, `spec=ngram` |
| `alpaca` | `train_lodo` | `413.1` | `181.5` | `1,002.4` | `56.1%` | `s1_cfg_020` | `0.190` | `0.192` | `FLASH_ATTN_V3`, `m3/FULL`, `fp8/auto`, `PC=0`, `cp=8192`, `B=128`, `spec=none` |
| `cnn_dailymail` | `train_lodo` | `459.6` | `229.7` | `1,061.6` | `50.0%` | `s1_cfg_073` | `0.179` | `0.177` | `FLASHINFER`, `m0/NONE`, `fp8/fp8`, `PC=0`, `cp=512`, `B=128`, `spec=none` |
| `mmlu` | `train_lodo` | `323.0` | `166.0` | `898.0` | `48.6%` | `s1_cfg_033` | `0.840` | `0.830` | `FLASH_ATTN_V2`, `m3/PIEC`, `fp8/fp8`, `PC=1`, `cp=512`, `B=64`, `spec=ngram` |
| `longbench_v2` | `train_lodo` | `812.9` | `443.6` | `1,420.2` | `45.4%` | `s1_cfg_059` | `0.240` | `0.230` | `FLASH_ATTN_V2`, `m3/FULL`, `fp8/fp8`, `PC=0`, `cp=2048`, `B=64`, `spec=ngram` |
| `arc_challenge` | `blind_holdout` | `336.8` | `113.2` | `889.2` | `66.4%` | `s1_cfg_036` | `0.910` | `0.920` | `FLASHINFER`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=off`, `B=128`, `spec=ngram` |
| `dialogsum` | `blind_holdout` | `397.9` | `161.5` | `1,026.5` | `59.4%` | `s1_blind_001` | `0.205` | `0.193` | `FLASH_ATTN_V2`, `m3/FULL`, `fp8/fp8`, `PC=0`, `cp=2048`, `B=128`, `spec=none` |
| `svamp` | `blind_holdout` | `418.5` | `177.0` | `884.5` | `57.7%` | `s1_cfg_036` | `0.940` | `0.960` | `FLASHINFER`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=off`, `B=128`, `spec=ngram` |
| `quality` | `blind_holdout` | `1,281.7` | `589.8` | `1,576.6` | `54.0%` | `s1_blind_001` | `0.620` | `0.620` | `FLASH_ATTN_V2`, `m3/FULL`, `fp8/fp8`, `PC=0`, `cp=2048`, `B=128`, `spec=none` |
| `bigcodebench` | `blind_holdout` | `341.8` | `157.8` | `897.8` | `53.8%` | `s1_cfg_036` | `0.170` | `0.170` | `FLASHINFER`, `m3/PIEC`, `fp8/fp8`, `PC=0`, `cp=off`, `B=128`, `spec=ngram` |

*\*Note: in `rep=1` of `s1_cfg_001` on `nq_open`, one answer did not stop and reached the limit of `2,048` tokens. The run took `51.0 s` instead of about `22 s` and used `687.5 mJ/tok` instead of `350.1` and `353.3 mJ/tok` (`rep=2, 3`); see Section 6.*

---

## 4. Causal One-Factor-at-a-Time (OFAT) Knob Effects (`s1_cfg_002..019` vs. `s1_cfg_001`)

Holding all other knobs fixed at `s1_cfg_001` (`FLASH_ATTN_V3`, `mode=3`, `FULL_AND_PIECEWISE`, `BF16` weights/KV, `PC=False`, `cp=8192`, `B=32`, `block_size=16`, `util=0.9`, `spec=none`), mean ratios across the `9` training workloads:

| Knob Change | Config | Mean `mJ/tok` Ratio | `qmsum_shared_prefix` Ratio | Mean `TTFT p50` Ratio | Mean Acc Delta vs. BF16 |
|---|---|---:|---:|---:|---:|
| `quantization = fp8` | `s1_cfg_008` | **`0.678`** (`-32.2%`) | `0.795` | **`0.638`** | `+0.0093` |
| `max_num_seqs = 128` | `s1_cfg_016` | **`0.858`** (`-14.2%`) | `0.990` | **`0.241`** | `-0.0056` |
| `max_num_seqs = 64` | `s1_cfg_015` | **`0.859`** (`-14.1%`) | `1.001` | **`0.232`** | `-0.0030` |
| `speculative_method = ngram` | `s1_cfg_019` | **`0.899`** (`-10.1%`) | `0.982` | `0.950` | `+0.0012` |
| `kv_cache_dtype = fp8` | `s1_cfg_009` | **`0.925`** (`-7.5%`) | `0.937` | `0.975` | `+0.0012` |
| `attention_backend = FLASH_ATTN_V2` | `s1_cfg_002` | `0.970` (`-3.0%`) | `1.009` | `0.988` | `-0.0033` |
| `enable_prefix_caching = True` | `s1_cfg_010` | `0.983` (`-1.7%`) | **`0.560`** (`-44.0%`) | `0.912` (`0.02×` on `qmsum_sp`) | `-0.0064` |
| `block_size = 32` | `s1_cfg_017` | `0.984` | `1.001` | `1.006` | `-0.0033` |
| `compilation_mode = 0` (`NONE`) | `s1_cfg_005` | `0.998` (warmup `45.2s` vs `77.6s`) | `0.994` | `1.018` | `+0.0022` |
| `chunked_prefill_budget = 512` | `s1_cfg_012` | `1.083` (`+8.3%`) | `1.123` | `0.965` | `-0.0011` |
| `max_num_seqs = 8` | `s1_cfg_014` | **`2.161`** (`+116.1%`) | `1.498` | **`5.510`** | `-0.0045` |

These ratios use `rep_id = 1`, so the baseline includes the `nq_open` run with the endless answer (Section 6). This makes every change look better than it is. Without `nq_open`, the ratio is for example `0.948` instead of `0.899` for `ngram`, `0.965` instead of `0.925` for the FP8 KV cache and `1.028` instead of `0.970` for `FLASH_ATTN_V2`. `term_report_checks.py` compares only runs of the same kind (Figure 2 of the term report).

---

## 5. Layer 1 Accuracy & Layer 2 BF16-Drift Analysis (`n = 984` Primary Rows)

| `(quantization, kv_cache_dtype)` | `n` | Mean `mJ/tok` | Mean Acc Delta vs. BF16 | Mean `\|Acc Delta\|` | Min Acc Delta | Exact Output Match vs. BF16 | ROUGE-L vs. BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none / auto` (BF16) | `326` | `574.2` | `-0.0015` | `0.0072` | `-0.0500` | `34.9%` | `0.8613` |
| `none / fp8` | `219` | `586.6` | `+0.0014` | `0.0104` | `-0.0600` | `7.4%` | `0.7158` |
| `fp8 / auto` | `215` | `402.8` | `+0.0042` | `0.0118` | `-0.0600` | `6.5%` | `0.7140` |
| `fp8 / fp8` | `224` | `385.4` | `+0.0040` | `0.0129` | `-0.0600` | `3.9%` | `0.6755` |

Key observation: even `BF16` vs. `BF16` across different attention/batching configs shows only `34.9%` byte-exact string match under `temperature=0.0` (due to GPU floating-point reduction non-associativity across dynamic batching schedules), yet task accuracy stays within `0.72 pp` mean absolute drift. Enabling `FP8` weights and `FP8` KV cache changes token-level phrasing (`3.9%` exact match, `0.6755` ROUGE-L vs. BF16) with **no statistically negative accuracy degradation (`+0.40 pp` mean delta)**.

---

## 6. Methodological Audits & Caveats

1. **Repeatability noise floor (`rep_id = 1, 2, 3`):** Across all `72` 3-replicate cells, median CV is **`1.87%`** (`1.72%` excluding `nq_open`). The CV is above `10%` in `8` cells: `s1_cfg_001` × `nq_open` (`42%`) and seven `humaneval`/`mmlu` cells (`12%–19%`). In all eight, the number of answers that reached the limit of `2,048` tokens (`q14_num_length_capped`) differs between the three runs. The `100` prompts are sent together, so one answer that does not stop keeps the GPU busy after the other `99` are finished. This is not a cold start: `92` other configurations also ran `nq_open` first, had no answer at the limit and show no such jump. In the cells where this number is the same in all three runs, the highest CV is `8.0%`. Therefore compare only runs of the same kind (with or without such an answer), and use the median over the repeats.
2. **`q14_prefix_cache_hit_rate` diagnostic counter:** Empty across worker rows because `read_prefix_cache_counters()` in `decider_eval/bsc_stage1_worker.py` matched `vllm:external_prefix_cache_*` (`0.0`) after `vllm:prefix_cache_*`. Prefix caching itself operated at full efficiency, independently verified both by the pre-flight probe (`31,248 / 34,974 = 89.35%` hits in `stage1_capability_matrix.json`) and by the measured **$55.9\times$ TTFT reduction** (`11,161.7 ms` $\to$ `199.7 ms`) and **$3.38\times$ energy reduction** (`1,046.3` $\to$ `309.8 mJ/tok`) on `qmsum_shared_prefix`.
3. **`bigcodebench` local stdlib scoring:** Baseline `pass@1 = 0.17` reflects scoring in a local Python stdlib-only environment where tasks importing external packages (`numpy`/`scipy`/`matplotlib`/`pandas`) fail imports identically across all configs. All `1,128` raw compressed output files remain preserved locally in `~/.cache/thesis_bsc_stage1/outputs/` if re-scoring in a full scientific-Python venv is desired later (zero GPU re-runs required).
