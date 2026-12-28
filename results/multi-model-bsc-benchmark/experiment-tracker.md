# Multi-Model BSC H100 Workload Profiling — Live Experiment Tracker

> [!NOTE]
> **Last refreshed:** `2026-12-02 16:52:25` (updated every 60 s by the live Experiment run).  
> **Overall status:** **10/10 completed** · **0 running** · **0 queued on `acc_ehpc`** · **0 staging to BSC**.

## 1. Live Pipeline Status (7 Dense Target LLMs + 3 H100 Profilers)

| Model / Profiler | Role | Family (Size) | Allocation | Slurm Job | Status | Elapsed | Measured Progress |
|---|---|---|---|---|---|---|---|
| `gemma-2-2b-it` | Target LLM | Gemma-2 (2.6B) | 1× H100 | `49545464` | **COMPLETED** | `00:19:03` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Llama-3.2-3B-Instruct` | Target LLM | Llama-3.2 (3.2B) | 1× H100 | `49546253` | **COMPLETED** | `00:19:38` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Mistral-7B-Instruct-v0.3` | Target LLM | Mistral (7.2B) | 1× H100 | `49549396` | **COMPLETED** | `00:31:27` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Qwen3.5-9B` | Target LLM | Qwen3.5 (9.0B) | 1× H100 | `49545410` | **COMPLETED** | `01:05:23` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Qwen3-14B` | Target LLM | Qwen3 (14.8B) | 1× H100 | `49545411` | **COMPLETED** | `01:24:03` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Qwen3.5-27B` | Target LLM | Qwen3.5 (27.0B) | 2× H100 | `49545412` | **COMPLETED** | `01:55:00` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `Qwen2.5-72B-Instruct` | Target LLM | Qwen2.5 (72.0B) | 4× H100 | `49545413` | **COMPLETED** | `01:46:13` | Batched: 18/18 ds (1735/1735) · B=1: 612/612 |
| `profiler_nvidia_deberta` | H100 Profiler | DeBERTa-v3 (0.18B) | 1× H100 | `49546306` | **COMPLETED** | `00:01:19` | B=1: 1735/1735 · Batched: 18/18 ds |
| `profiler_pplx_decider_flash_v1_3` | H100 Profiler | Decider-Flash (4.0B) | 1× H100 | `49547036` | **COMPLETED** | `00:27:38` | B=1: 1735/1735 · Batched: 18/18 ds |
| `profiler_pplx_decider_v1_3` | H100 Profiler | Decider-v1.3 (27.0B) | 1× H100 | `49550618` | **COMPLETED** | `00:56:24` | B=1: 1735/1735 · Batched: 18/18 ds |

## 2. Pre-Execution Benchmark Scoring (Completed, $N = 1,735$ Across 18 Datasets)

All **1,735 prompts** (100/dataset across 17 datasets + 35 unique `qmsum` meetings) are scored in [`benchmark_prompts_scored.jsonl`](benchmark_prompts_scored.jsonl): **Decider 8-Axis 95.7% Macro-F1** (Set C: **99.2%**, Set B OOD: **95.1%**) vs. **NVIDIA DeBERTa-v3 85.2% Macro-F1** (Set C: **91.1%**, Set B OOD: **72.2%**).

## 3. Cross-Model H100 Hardware Separation (Auto-Populated as Models Complete)

| Model | Params | B=1 Med Energy (J) | B=1 Med mJ/tok | B=1 Med Power (W) | B=1 Med TPOT (ms) | Decider Length $\rho$ (Within-DS) | $\eta^2$ Energy (True / Decider / DeBERTa) |
|---|---:|---:|---:|---:|---:|---:|---|
| `gemma-2-2b-it` | 2.6B | 288.17 | 1293.9 | 279.2 | 4.64 | 0.6036 | `0.365` / `0.372` / `0.319` |
| `Llama-3.2-3B-Instruct` | 3.2B | 297.47 | 1553.3 | 290.4 | 5.36 | 0.5825 | `0.237` / `0.252` / `0.219` |
| `Mistral-7B-Instruct-v0.3` | 7.2B | 599.12 | 3149.3 | 302.4 | 10.42 | 0.5531 | `0.249` / `0.254` / `0.179` |
| `Qwen3.5-9B` | 9.0B | 1173.76 | 3688.1 | 315.5 | 11.77 | 0.6294 | `0.173` / `0.178` / `0.175` |
| `Qwen3-14B` | 14.8B | 1542.55 | 6125.7 | 298.1 | 20.56 | 0.6658 | `0.174` / `0.178` / `0.170` |
| `Qwen3.5-27B` | 27.0B | 4251.93 | 12585.3 | 625.6 | 20.14 | 0.604 | `0.173` / `0.169` / `0.178` |
| `Qwen2.5-72B-Instruct` | 72.0B | 9122.64 | 36972.3 | 1353.8 | 27.36 | 0.6262 | `0.228` / `0.231` / `0.182` |

Deliverables: [`multi_model_per_prompt_batched.csv`](multi_model_per_prompt_batched.csv), [`multi_model_per_prompt_b1.csv`](multi_model_per_prompt_b1.csv), [`multi_model_per_dataset_batched.csv`](multi_model_per_dataset_batched.csv), [`analysis_summary.json`](analysis_summary.json).

## 4. H100 Profiler Latency & Profiling Energy Overhead

| Profiler (on MN5 H100) | Params | All-18 Macro-F1 (Acc) | B=1 Med Latency (ms) | B=1 Med Energy (mJ) | Batched ms/prompt | Batched mJ/prompt |
|---|---:|---:|---:|---:|---:|---:|
| `profiler_nvidia_deberta` | 0.18B | 85.27% (83.46%) | 13.99 | 2038.35 | 1.48 | 510.07 |
| `profiler_pplx_decider_flash_v1_3` | 4.0B | 90.87% (89.39%) | 284.19 | 81439.0 | 357.76 | 136586.38 |
| `profiler_pplx_decider_v1_3` | 27.0B | 95.52% (94.87%) | 637.16 | 243887.0 | 958.57 | 394693.95 |

## 5. Live Batched H100 Measurements (`B = 32`, Hardware NVML Counters)

### `gemma-2-2b-it` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 170 | 751 | 19.6 | 3829 | 339 (366) | **88.5** | 66.4 |
| `code_generation` | `humaneval` | 100 | 154 | 554 | 17.6 | 3141 | 321 (359) | **102.3** | 56.7 |
| `code_generation` | `mbpp` | 100 | 26 | 497 | 10.8 | 4613 | 327 (346) | **70.9** | 35.3 |
| `general_chat_summarization` | `alpaca` | 100 | 27 | 290 | 7.1 | 4081 | 312 (334) | **76.4** | 22.2 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 877 | 208 | 6.8 | 3067 | 391 (443) | **127.6** | 26.5 |
| `general_chat_summarization` | `dialogsum` | 100 | 234 | 81 | 2.1 | 3909 | 360 (386) | **92.2** | 7.5 |
| `general_chat_summarization` | `dolly_15k` | 100 | 89 | 370 | 8.6 | 4313 | 327 (348) | **75.9** | 28.1 |
| `general_chat_summarization` | `no_robots` | 100 | 131 | 330 | 7.5 | 4423 | 332 (355) | **75.1** | 24.8 |
| `long_context` | `longbench_v2` | 100 | 4764 | 279 | 19.4 | 1439 | 477 (681) | **331.3** | 92.6 |
| `long_context` | `qmsum` | 35 | 4175 | 463 | 10.8 | 1507 | 438 (677) | **291.0** | 134.8 |
| `long_context` | `quality` | 100 | 3662 | 188 | 17.9 | 1053 | 421 (679) | **399.6** | 75.3 |
| `math_reasoning` | `gsm8k` | 100 | 71 | 199 | 10.7 | 1860 | 296 (337) | **159.1** | 31.6 |
| `math_reasoning` | `hendrycks_math` | 100 | 62 | 320 | 13.8 | 2318 | 302 (339) | **130.5** | 41.8 |
| `math_reasoning` | `svamp` | 100 | 50 | 102 | 2.2 | 4642 | 319 (331) | **68.8** | 7.0 |
| `short_factual_qa` | `arc_challenge` | 100 | 70 | 197 | 4.2 | 4650 | 314 (329) | **67.6** | 13.3 |
| `short_factual_qa` | `mmlu` | 100 | 95 | 256 | 5.8 | 4413 | 325 (344) | **73.7** | 18.9 |
| `short_factual_qa` | `nq_open` | 100 | 19 | 149 | 9.8 | 1512 | 293 (329) | **193.6** | 28.8 |
| `short_factual_qa` | `trivia_qa` | 100 | 23 | 76 | 9.8 | 780 | 285 (319) | **365.1** | 27.8 |

### `Llama-3.2-3B-Instruct` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 183 | 520 | 15.9 | 3267 | 328 (360) | **100.4** | 52.2 |
| `code_generation` | `humaneval` | 100 | 166 | 385 | 14.2 | 2718 | 323 (366) | **118.9** | 45.8 |
| `code_generation` | `mbpp` | 100 | 52 | 355 | 11.9 | 2980 | 317 (343) | **106.4** | 37.7 |
| `general_chat_summarization` | `alpaca` | 100 | 53 | 276 | 7.9 | 3513 | 318 (341) | **90.7** | 25.1 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 900 | 241 | 8.2 | 2926 | 390 (443) | **133.4** | 32.2 |
| `general_chat_summarization` | `dialogsum` | 100 | 246 | 94 | 2.3 | 4057 | 382 (414) | **94.3** | 8.9 |
| `general_chat_summarization` | `dolly_15k` | 100 | 114 | 316 | 9.3 | 3401 | 325 (362) | **95.6** | 30.2 |
| `general_chat_summarization` | `no_robots` | 100 | 154 | 312 | 9.0 | 3484 | 334 (366) | **95.8** | 29.9 |
| `long_context` | `longbench_v2` | 100 | 4422 | 283 | 26.8 | 1057 | 434 (694) | **410.9** | 116.3 |
| `long_context` | `qmsum` | 35 | 4014 | 328 | 8.8 | 1301 | 434 (691) | **333.3** | 109.5 |
| `long_context` | `quality` | 100 | 3613 | 115 | 10.0 | 1160 | 525 (693) | **452.5** | 52.2 |
| `math_reasoning` | `gsm8k` | 100 | 96 | 199 | 14.0 | 1424 | 300 (354) | **210.4** | 41.9 |
| `math_reasoning` | `hendrycks_math` | 100 | 86 | 349 | 15.3 | 2278 | 319 (354) | **139.9** | 48.8 |
| `math_reasoning` | `svamp` | 100 | 74 | 107 | 2.6 | 4058 | 345 (357) | **85.0** | 9.1 |
| `short_factual_qa` | `arc_challenge` | 100 | 94 | 178 | 4.5 | 3945 | 327 (346) | **82.8** | 14.8 |
| `short_factual_qa` | `mmlu` | 100 | 119 | 258 | 12.9 | 1998 | 315 (358) | **157.5** | 40.7 |
| `short_factual_qa` | `nq_open` | 100 | 45 | 173 | 12.6 | 1378 | 302 (343) | **219.1** | 38.0 |
| `short_factual_qa` | `trivia_qa` | 100 | 49 | 35 | 1.7 | 2124 | 323 (330) | **151.9** | 5.4 |

### `Mistral-7B-Instruct-v0.3` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 183 | 421 | 19.3 | 2181 | 351 (390) | **161.0** | 67.8 |
| `code_generation` | `humaneval` | 100 | 157 | 312 | 14.3 | 2186 | 357 (386) | **163.2** | 50.8 |
| `code_generation` | `mbpp` | 100 | 21 | 267 | 13.1 | 2042 | 336 (351) | **164.6** | 43.9 |
| `general_chat_summarization` | `alpaca` | 100 | 23 | 300 | 28.2 | 1064 | 316 (348) | **296.7** | 88.9 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 968 | 243 | 14.3 | 1701 | 417 (607) | **245.0** | 59.4 |
| `general_chat_summarization` | `dialogsum` | 100 | 246 | 109 | 5.8 | 1899 | 386 (448) | **203.4** | 22.2 |
| `general_chat_summarization` | `dolly_15k` | 100 | 93 | 339 | 19.4 | 1749 | 334 (369) | **191.2** | 64.9 |
| `general_chat_summarization` | `no_robots` | 100 | 140 | 358 | 18.5 | 1935 | 345 (379) | **178.4** | 63.9 |
| `long_context` | `longbench_v2` | 100 | 5555 | 252 | 53.5 | 472 | 448 (700) | **949.0** | 239.4 |
| `long_context` | `qmsum` | 35 | 4599 | 216 | 13.4 | 563 | 456 (698) | **810.2** | 174.9 |
| `long_context` | `quality` | 100 | 4103 | 25 | 13.8 | 180 | 607 (700) | **3372.0** | 83.8 |
| `math_reasoning` | `gsm8k` | 100 | 69 | 259 | 22.5 | 1149 | 321 (363) | **279.4** | 72.3 |
| `math_reasoning` | `hendrycks_math` | 100 | 58 | 389 | 27.3 | 1421 | 327 (360) | **230.0** | 89.4 |
| `math_reasoning` | `svamp` | 100 | 47 | 160 | 9.4 | 1698 | 334 (362) | **196.8** | 31.5 |
| `short_factual_qa` | `arc_challenge` | 100 | 70 | 92 | 5.1 | 1803 | 342 (372) | **189.5** | 17.4 |
| `short_factual_qa` | `mmlu` | 100 | 100 | 141 | 8.5 | 1657 | 345 (384) | **208.3** | 29.3 |
| `short_factual_qa` | `nq_open` | 100 | 14 | 148 | 7.0 | 2108 | 336 (352) | **159.2** | 23.5 |
| `short_factual_qa` | `trivia_qa` | 100 | 19 | 96 | 5.9 | 1646 | 332 (354) | **201.5** | 19.4 |

### `Qwen3.5-9B` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 167 | 371 | 22.5 | 1646 | 346 (390) | **210.1** | 77.9 |
| `code_generation` | `humaneval` | 100 | 152 | 455 | 38.4 | 1183 | 336 (393) | **284.2** | 129.2 |
| `code_generation` | `mbpp` | 100 | 29 | 416 | 35.1 | 1184 | 334 (361) | **282.3** | 117.4 |
| `general_chat_summarization` | `alpaca` | 100 | 30 | 418 | 31.2 | 1342 | 319 (355) | **238.0** | 99.5 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 889 | 320 | 21.5 | 1490 | 388 (587) | **260.2** | 83.1 |
| `general_chat_summarization` | `dialogsum` | 100 | 232 | 98 | 6.8 | 1444 | 362 (415) | **250.8** | 24.5 |
| `general_chat_summarization` | `dolly_15k` | 100 | 94 | 572 | 35.2 | 1625 | 346 (378) | **212.9** | 121.9 |
| `general_chat_summarization` | `no_robots` | 100 | 136 | 433 | 37.5 | 1154 | 337 (376) | **291.8** | 126.3 |
| `long_context` | `longbench_v2` | 100 | 4939 | 951 | 83.2 | 1143 | 423 (700) | **370.5** | 352.2 |
| `long_context` | `qmsum` | 35 | 4131 | 704 | 23.5 | 1048 | 414 (695) | **394.6** | 278.0 |
| `long_context` | `quality` | 100 | 3670 | 439 | 48.7 | 901 | 420 (695) | **466.5** | 204.6 |
| `math_reasoning` | `gsm8k` | 100 | 75 | 393 | 39.9 | 985 | 329 (369) | **333.9** | 131.2 |
| `math_reasoning` | `hendrycks_math` | 100 | 65 | 753 | 51.5 | 1463 | 340 (370) | **232.7** | 175.3 |
| `math_reasoning` | `svamp` | 100 | 53 | 228 | 31.4 | 725 | 324 (363) | **447.1** | 101.9 |
| `short_factual_qa` | `arc_challenge` | 100 | 74 | 344 | 26.0 | 1323 | 335 (372) | **253.4** | 87.2 |
| `short_factual_qa` | `mmlu` | 100 | 100 | 501 | 33.2 | 1509 | 342 (378) | **226.9** | 113.8 |
| `short_factual_qa` | `nq_open` | 100 | 23 | 319 | 34.1 | 935 | 328 (357) | **350.4** | 111.9 |
| `short_factual_qa` | `trivia_qa` | 100 | 27 | 255 | 29.8 | 856 | 325 (358) | **379.3** | 96.7 |

### `Qwen3-14B` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 161 | 286 | 31.6 | 903 | 335 (415) | **371.2** | 106.0 |
| `code_generation` | `humaneval` | 100 | 145 | 426 | 39.0 | 1092 | 339 (409) | **310.1** | 132.2 |
| `code_generation` | `mbpp` | 100 | 29 | 306 | 27.2 | 1122 | 329 (347) | **293.0** | 89.6 |
| `general_chat_summarization` | `alpaca` | 100 | 30 | 373 | 44.9 | 831 | 321 (345) | **386.3** | 144.0 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 891 | 220 | 23.8 | 924 | 409 (699) | **443.1** | 97.6 |
| `general_chat_summarization` | `dialogsum` | 100 | 224 | 93 | 8.9 | 1039 | 392 (475) | **376.8** | 35.0 |
| `general_chat_summarization` | `dolly_15k` | 100 | 93 | 554 | 53.9 | 1026 | 331 (380) | **322.8** | 178.7 |
| `general_chat_summarization` | `no_robots` | 100 | 135 | 359 | 40.9 | 879 | 330 (405) | **375.7** | 135.0 |
| `long_context` | `longbench_v2` | 100 | 4807 | 598 | 120.3 | 497 | 421 (706) | **847.6** | 506.6 |
| `long_context` | `qmsum` | 35 | 3995 | 669 | 44.6 | 525 | 397 (697) | **757.3** | 506.4 |
| `long_context` | `quality` | 100 | 3601 | 241 | 49.5 | 487 | 472 (699) | **968.4** | 233.5 |
| `math_reasoning` | `gsm8k` | 100 | 75 | 273 | 25.4 | 1076 | 334 (379) | **310.7** | 84.7 |
| `math_reasoning` | `hendrycks_math` | 100 | 65 | 546 | 70.8 | 772 | 321 (363) | **416.5** | 227.5 |
| `math_reasoning` | `svamp` | 100 | 53 | 148 | 21.6 | 687 | 319 (363) | **464.6** | 68.9 |
| `short_factual_qa` | `arc_challenge` | 100 | 72 | 233 | 49.8 | 468 | 311 (369) | **664.4** | 154.7 |
| `short_factual_qa` | `mmlu` | 100 | 98 | 373 | 48.7 | 765 | 324 (374) | **423.9** | 158.1 |
| `short_factual_qa` | `nq_open` | 100 | 23 | 221 | 28.4 | 775 | 318 (343) | **409.7** | 90.4 |
| `short_factual_qa` | `trivia_qa` | 100 | 27 | 128 | 43.0 | 297 | 304 (350) | **1023.0** | 131.0 |

### `Qwen3.5-27B` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 167 | 375 | 42.3 | 887 | 692 (860) | **780.5** | 292.7 |
| `code_generation` | `humaneval` | 100 | 152 | 487 | 70.8 | 688 | 671 (814) | **975.6** | 475.1 |
| `code_generation` | `mbpp` | 100 | 29 | 432 | 49.8 | 866 | 675 (725) | **778.9** | 336.4 |
| `general_chat_summarization` | `alpaca` | 100 | 30 | 418 | 52.9 | 790 | 647 (701) | **818.8** | 342.3 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 889 | 305 | 36.5 | 836 | 771 (1215) | **922.1** | 281.3 |
| `general_chat_summarization` | `dialogsum` | 100 | 232 | 100 | 13.5 | 737 | 730 (900) | **990.6** | 98.8 |
| `general_chat_summarization` | `dolly_15k` | 100 | 94 | 604 | 66.0 | 915 | 684 (779) | **747.9** | 451.4 |
| `general_chat_summarization` | `no_robots` | 100 | 136 | 455 | 50.8 | 896 | 686 (787) | **765.3** | 348.4 |
| `long_context` | `longbench_v2` | 100 | 4939 | 1019 | 147.1 | 693 | 823 (1228) | **1188.1** | 1210.8 |
| `long_context` | `qmsum` | 35 | 4131 | 648 | 34.6 | 655 | 834 (1222) | **1274.1** | 826.0 |
| `long_context` | `quality` | 100 | 3670 | 391 | 86.8 | 451 | 815 (1219) | **1807.1** | 707.1 |
| `math_reasoning` | `gsm8k` | 100 | 75 | 368 | 41.1 | 896 | 683 (765) | **762.9** | 280.5 |
| `math_reasoning` | `hendrycks_math` | 100 | 65 | 730 | 88.5 | 825 | 673 (759) | **816.2** | 595.6 |
| `math_reasoning` | `svamp` | 100 | 53 | 223 | 54.7 | 409 | 647 (741) | **1582.8** | 353.7 |
| `short_factual_qa` | `arc_challenge` | 100 | 74 | 394 | 41.3 | 955 | 684 (767) | **716.7** | 282.3 |
| `short_factual_qa` | `mmlu` | 100 | 100 | 511 | 54.9 | 932 | 686 (775) | **736.4** | 376.6 |
| `short_factual_qa` | `nq_open` | 100 | 23 | 401 | 62.7 | 639 | 657 (721) | **1027.5** | 412.0 |
| `short_factual_qa` | `trivia_qa` | 100 | 27 | 242 | 52.9 | 457 | 645 (727) | **1412.6** | 341.5 |

### `Qwen2.5-72B-Instruct` (18/18 datasets measured)

| Task Class | Dataset | $N$ | Mean $L_{\text{in}}$ | Mean $L_{\text{out}}$ | Dur (s) | Out tok/s | Avg W (Peak W) | mJ/tok | J/req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_generation` | `bigcodebench` | 100 | 178 | 467 | 52.2 | 896 | 1520 (1973) | **1697.2** | 793.3 |
| `code_generation` | `humaneval` | 100 | 162 | 457 | 55.8 | 819 | 1504 (1919) | **1835.8** | 839.7 |
| `code_generation` | `mbpp` | 100 | 46 | 382 | 46.1 | 829 | 1480 (1621) | **1785.0** | 681.8 |
| `general_chat_summarization` | `alpaca` | 100 | 47 | 346 | 56.6 | 612 | 1442 (1630) | **2354.5** | 815.6 |
| `general_chat_summarization` | `cnn_dailymail` | 100 | 908 | 241 | 39.1 | 616 | 1684 (2565) | **2731.8** | 658.9 |
| `general_chat_summarization` | `dialogsum` | 100 | 241 | 113 | 13.9 | 810 | 1659 (2144) | **2048.2** | 231.2 |
| `general_chat_summarization` | `dolly_15k` | 100 | 110 | 423 | 55.1 | 767 | 1483 (1780) | **1933.3** | 818.1 |
| `general_chat_summarization` | `no_robots` | 100 | 152 | 369 | 50.9 | 724 | 1494 (1780) | **2064.3** | 760.9 |
| `long_context` | `longbench_v2` | 100 | 4824 | 380 | 101.8 | 374 | 1921 (2612) | **5140.7** | 1955.6 |
| `long_context` | `qmsum` | 35 | 4012 | 522 | 41.8 | 437 | 1783 (2600) | **4079.4** | 2130.4 |
| `long_context` | `quality` | 100 | 3618 | 113 | 42.6 | 265 | 2249 (2613) | **8497.9** | 957.6 |
| `math_reasoning` | `gsm8k` | 100 | 92 | 303 | 36.8 | 822 | 1498 (1710) | **1822.6** | 551.9 |
| `math_reasoning` | `hendrycks_math` | 100 | 82 | 518 | 89.7 | 578 | 1444 (1726) | **2499.0** | 1295.2 |
| `math_reasoning` | `svamp` | 100 | 70 | 149 | 17.6 | 845 | 1527 (1686) | **1806.7** | 268.7 |
| `short_factual_qa` | `arc_challenge` | 100 | 89 | 152 | 20.3 | 750 | 1507 (1719) | **2008.5** | 305.9 |
| `short_factual_qa` | `mmlu` | 100 | 115 | 256 | 38.7 | 662 | 1480 (1751) | **2236.9** | 571.9 |
| `short_factual_qa` | `nq_open` | 100 | 40 | 156 | 24.3 | 644 | 1461 (1599) | **2268.6** | 355.0 |
| `short_factual_qa` | `trivia_qa` | 100 | 44 | 93 | 17.9 | 517 | 1454 (1610) | **2811.0** | 260.1 |
