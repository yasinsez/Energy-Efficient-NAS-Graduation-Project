# Stage 1 — Qwen3-14B (1× H100 64 GB) vLLM & Compiler Knob Sweep Tracker

> **Last refreshed:** `2026-12-07 13:49:28` · **Phase:** `COMPLETED`  
> **Collected rows:** `1128` ok · `0` oom/error · `1128` total

## 1. Verified MN5 H100 Capability Matrix (Phase 1 Probe)

- **vLLM:** `0.28.0` · **PyTorch:** `2.13.0+cu130` · **Engine Mode:** `async_llm` · **NVML HW Energy:** `True` · **Slurm `--gpu-freq`:** `True`
- `attention_backend`: `['FLASH_ATTN_V3', 'FLASH_ATTN_V2', 'FLASHINFER', 'TRITON_ATTN']`
- `compilation_mode`: `[0, 3]`
- `cudagraph_mode`: `['NONE', 'PIECEWISE', 'FULL_AND_PIECEWISE']`
- `quantization`: `['none', 'fp8']`
- `kv_cache_dtype`: `['auto', 'fp8']`
- `enable_prefix_caching`: `[False, True]`
- `chunked_prefill_budget`: `['off', 512, 2048, 8192]`
- `max_num_seqs`: `[8, 32, 64, 128]`
- `block_size`: `[16, 32]`
- `gpu_memory_utilization`: `[0.75, 0.9]`
- `speculative_method`: `['none', 'ngram']`

## 2. Parallel 1× H100 Slurm Shard Status (`acc_ehpc`)

| Job Name | Pool | Target Rows | Slurm Job | State | Elapsed | Node | Collected |
|---|---|---:|---|---|---|---|---:|
| `s1_train_0` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_1` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_2` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_3` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_4` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_5` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_6` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_train_7` | `train` | 108 | `-` | **PENDING_SUBMIT** | `-` | `-` | 108/108 |
| `s1_blind_0` | `blind` | 60 | `-` | **PENDING_SUBMIT** | `-` | `-` | 60/60 |
| `s1_blind_1` | `blind` | 60 | `-` | **PENDING_SUBMIT** | `-` | `-` | 60/60 |
| `s1_stab_0` | `stability` | 144 | `-` | **PENDING_SUBMIT** | `-` | `-` | 144/144 |

## 3. Snapshot of Top / Baseline Measured Configurations (Latest)

| Config | Dataset | Attn | Comp/CG | Quant/KV | PC | Chunk | B | tok/s | mJ/tok | J/req | TTFT p50 | Hit% | Acc |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_cfg_094` | `nq_open` | `FLASH_ATTN_V2` | `m3/PIEC` | `none/auto` | `0` | `512` | `8` | 346.26 | 895.342 | 196.277 | 23654.312 | None | 0.4 |
| `s1_cfg_094` | `qmsum_shared_prefix` | `FLASH_ATTN_V2` | `m3/PIEC` | `none/auto` | `0` | `512` | `8` | 273.89 | 1546.175 | 350.3169 | 35039.36 | None | 0.16149 |
| `s1_cfg_095` | `alpaca` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1376.07 | 248.277 | 88.4414 | 2036.877 | None | 0.19109 |
| `s1_cfg_095` | `cnn_dailymail` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1512.09 | 290.162 | 67.1522 | 4323.489 | None | 0.17236 |
| `s1_cfg_095` | `gsm8k` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1987.13 | 182.675 | 51.286 | 3755.261 | None | 0.9 |
| `s1_cfg_095` | `hendrycks_math` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1423.33 | 241.944 | 130.386 | 5679.03 | None | 0.95 |
| `s1_cfg_095` | `humaneval` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1832.34 | 198.52 | 85.6711 | 6305.976 | None | 0.85 |
| `s1_cfg_095` | `longbench_v2` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 804.83 | 575.477 | 366.8434 | 18727.346 | None | 0.27 |
| `s1_cfg_095` | `mmlu` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1461.38 | 237.958 | 91.095 | 3965.262 | None | 0.83 |
| `s1_cfg_095` | `nq_open` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 1459.94 | 232.256 | 53.9624 | 2017.443 | None | 0.4 |
| `s1_cfg_095` | `qmsum_shared_prefix` | `FLASH_ATTN_V2` | `m3/FULL` | `fp8/fp8` | `0` | `512` | `32` | 734.01 | 683.02 | 164.321 | 7891.281 | None | 0.15692 |
| `s1_cfg_096` | `alpaca` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 720.87 | 447.489 | 153.5961 | 3912.145 | None | 0.19391 |
| `s1_cfg_096` | `cnn_dailymail` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 856.16 | 465.482 | 106.2184 | 7203.488 | None | 0.17242 |
| `s1_cfg_096` | `gsm8k` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 1143.69 | 301.467 | 82.9215 | 6684.58 | None | 0.91 |
| `s1_cfg_096` | `hendrycks_math` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 982.48 | 344.217 | 182.0907 | 9101.061 | None | 0.96 |
| `s1_cfg_096` | `humaneval` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 1194.01 | 292.055 | 122.7128 | 9233.595 | None | 0.84 |
| `s1_cfg_096` | `longbench_v2` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 694.53 | 645.104 | 385.1464 | 25775.197 | None | 0.22 |
| `s1_cfg_096` | `mmlu` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 1010.37 | 335.452 | 128.2267 | 7219.725 | None | 0.83 |
| `s1_cfg_096` | `nq_open` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 798.0 | 404.648 | 89.3462 | 3600.222 | None | 0.39 |
| `s1_cfg_096` | `qmsum_shared_prefix` | `FLASH_ATTN_V2` | `m0/NONE` | `none/fp8` | `1` | `off` | `32` | 643.57 | 533.929 | 131.2397 | 4076.528 | None | 0.15676 |
