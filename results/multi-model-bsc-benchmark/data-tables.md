# Multi-Model BSC H100 Benchmark — Complete Organized Data Tables (10/10 Jobs Complete)

> **Data status:** **10/10 MareNostrum 5 H100 jobs completed and merged** (`7` dense target LLMs from `2.6B` to `72.0B` across 4 model families, zero MoE + `3` H100 profilers from `0.18B` to `27.0B`).
>
> **Format:** Plain **Mean / Median** descriptive statistics across all `18` datasets (`12,145` batched prompt executions, `4,284` isolated `B=1` target-LLM executions, `5,205` isolated `B=1` H100 profiler executions).

## 1. Target LLM Summary Across All 7 Dense Models (`2.6B → 72.0B`)

### Table 1A — Isolated Single-Request (`B = 1`, $N = 612$ prompts/model)

| Model | Family | Params (GPUs) | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | TPOT ms (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | Energy mJ/tok (Mean / Med) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma-2-2b-it` | gemma | 2.6B (1×H100) | 909 / 91 | 288 / 218 | 1.36 / 1.03 | 4.76 / 4.64 | 282.0 / 279.2 | 381.0 / 288.2 | 1346 / 1294 |
| `Llama-3.2-3B-Instruct` | llama | 3.2B (1×H100) | 884 / 114 | 259 / 190 | 1.41 / 1.03 | 5.49 / 5.36 | 292.4 / 290.4 | 410.7 / 297.5 | 1611 / 1553 |
| `Mistral-7B-Instruct-v0.3` | mistral | 7.2B (1×H100) | 1023 / 93 | 225 / 185 | 2.37 / 1.96 | 11.25 / 10.42 | 319.2 / 302.4 | 723.8 / 599.1 | 3730 / 3149 |
| `Qwen3.5-9B` | qwen | 9.0B (1×H100) | 926 / 94 | 435 / 318 | 5.11 / 3.74 | 11.81 / 11.77 | 315.7 / 315.5 | 1617.4 / 1173.8 | 3728 / 3688 |
| `Qwen3-14B` | qwen | 14.8B (1×H100) | 905 / 92 | 326 / 245 | 6.77 / 5.13 | 20.78 / 20.56 | 300.0 / 298.1 | 2030.9 / 1542.5 | 6239 / 6126 |
| `Qwen3.5-27B` | qwen | 27.0B (2×H100) | 926 / 94 | 453 / 337 | 9.13 / 6.78 | 20.28 / 20.14 | 627.9 / 625.6 | 5739.1 / 4251.9 | 12736 / 12585 |
| `Qwen2.5-72B-Instruct` | qwen | 72.0B (4×H100) | 922 / 110 | 304 / 242 | 8.37 / 6.75 | 27.73 / 27.36 | 1367.0 / 1353.8 | 11401.7 / 9122.6 | 37935 / 36972 |

### Table 1B — Batched Execution (`B = 32`, $N = 1,735$ prompts across 18 datasets/model)

| Model | Family | Params (GPUs) | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Throughput tok/s (Mean / Med across 18 ds) | Avg Power W (Mean / Med) | Peak Power W (Max) | Energy J/req (Mean / Med across 18 ds) | Energy mJ/tok (Mean / Med across 18 ds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma-2-2b-it` | gemma | 2.6B (1×H100) | 691 / 67 | 289 / 220 | 3086 / 3485 | 343.4 / 326.2 | 681 | 41.1 / 28.4 | 155.0 / 97.3 |
| `Llama-3.2-3B-Instruct` | llama | 3.2B (1×H100) | 684 / 92 | 249 / 192 | 2615 / 2822 | 352.2 / 325.8 | 694 | 41.0 / 37.8 | 171.0 / 126.2 |
| `Mistral-7B-Instruct-v0.3` | mistral | 7.2B (1×H100) | 777 / 66 | 230 / 184 | 1525 / 1699 | 371.6 / 343.4 | 700 | 69.0 / 61.6 | 455.5 / 202.5 |
| `Qwen3.5-9B` | qwen | 9.0B (1×H100) | 703 / 70 | 433 / 314 | 1220 / 1183 | 352.7 / 338.7 | 700 | 135.1 / 115.6 | 304.8 / 283.2 |
| `Qwen3-14B` | qwen | 14.8B (1×H100) | 687 / 70 | 323 / 245 | 787 / 803 | 350.5 / 330.8 | 706 | 171.1 / 133.6 | 509.2 / 413.1 |
| `Qwen3.5-27B` | qwen | 27.0B (2×H100) | 703 / 70 | 443 / 329 | 751 / 807 | 705.8 / 684.2 | 1228 | 445.1 / 351.0 | 1005.8 / 870.5 |
| `Qwen2.5-72B-Instruct` | qwen | 72.0B (4×H100) | 704 / 87 | 294 / 237 | 665 / 693 | 1588.4 / 1501.3 | 2613 | 791.8 / 721.4 | 2756.7 / 2150.6 |

## 2. All 3 Pre-Execution Profilers Measured on MareNostrum 5 H100 ($N = 1,735$ prompts)

| Profiler (1× H100) | Params | B=1 Latency ms (Mean / Med) | B=1 Power W (Mean / Med) | B=1 Energy J/req (Mean / Med) | Batched (B) Latency ms/req (Mean / Med) | Batched Energy J/req (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|
| `NVIDIA DeBERTa-v3` | 0.18B | 14.6 / 14.0 | 290.4 / 141.8 | 4.17 / 2.04 | B=32: 1.5 / 1.4 | 0.51 / 0.39 |
| `pplx-decider-flash-v1.3` | 4.0B | 384.2 / 284.2 | 283.4 / 288.2 | 114.44 / 81.44 | B=16: 357.8 / 278.9 | 136.59 / 104.89 |
| `pplx-decider-v1.3` | 27.0B | 950.8 / 637.2 | 362.0 / 354.9 | 356.10 / 243.89 | B=4: 958.6 / 722.6 | 394.69 / 291.86 |

## 3. Measured H100 Hardware Metrics by Task Category (All 7 Models, Mean / Median)

### Table 3A — Isolated `B = 1` per Task Category ($N = 612$ prompts/model)

#### `gemma-2-2b-it` (2.6B, 1× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 52 / 44 | 162 / 172 | 0.75 / 0.80 | 280.9 / 280.7 | 209.7 / 219.1 | 1317 / 1296 |
| Math Reasoning | 114 | 61 / 52 | 183 / 156 | 0.85 / 0.73 | 274.6 / 275.5 | 232.5 / 192.0 | 1275 / 1274 |
| Code Generation | 115 | 133 / 131 | 609 / 588 | 2.81 / 2.71 | 275.6 / 275.9 | 776.5 / 743.5 | 1274 / 1274 |
| Long Context | 115 | 4278 / 4123 | 278 / 247 | 1.41 / 1.25 | 302.9 / 297.7 | 421.0 / 384.9 | 1579 / 1507 |
| General Chat & Summ. | 154 | 234 / 132 | 227 / 153 | 1.06 / 0.72 | 277.6 / 277.6 | 292.7 / 195.9 | 1300 / 1289 |

#### `Llama-3.2-3B-Instruct` (3.2B, 1× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 77 / 69 | 168 / 146 | 0.90 / 0.78 | 283.0 / 284.9 | 258.2 / 228.5 | 1537 / 1522 |
| Math Reasoning | 114 | 86 / 78 | 231 / 149 | 1.24 / 0.80 | 288.8 / 288.4 | 357.1 / 229.5 | 1547 / 1540 |
| Code Generation | 115 | 147 / 142 | 431 / 416 | 2.30 / 2.22 | 287.5 / 288.2 | 661.1 / 659.1 | 1533 / 1534 |
| Long Context | 115 | 4055 / 3916 | 247 / 214 | 1.44 / 1.25 | 316.0 / 308.6 | 444.2 / 377.6 | 1905 / 1803 |
| General Chat & Summ. | 154 | 255 / 149 | 227 / 168 | 1.22 / 0.90 | 288.0 / 287.9 | 351.2 / 259.0 | 1552 / 1545 |

#### `Mistral-7B-Instruct-v0.3` (7.2B, 1× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 50 / 42 | 120 / 102 | 1.25 / 1.06 | 305.7 / 301.5 | 377.2 / 328.3 | 3216 / 3146 |
| Math Reasoning | 114 | 59 / 50 | 258 / 226 | 2.68 / 2.35 | 301.5 / 300.5 | 805.2 / 704.2 | 3136 / 3126 |
| Code Generation | 115 | 137 / 134 | 346 / 334 | 3.60 / 3.47 | 300.2 / 300.5 | 1082.0 / 1050.7 | 3122 / 3123 |
| Long Context | 115 | 4861 / 4631 | 141 / 101 | 1.64 / 1.21 | 391.8 / 345.5 | 551.9 / 450.8 | 6202 / 4183 |
| General Chat & Summ. | 154 | 252 / 132 | 249 / 190 | 2.59 / 1.99 | 302.2 / 300.9 | 781.0 / 600.4 | 3159 / 3135 |

#### `Qwen3.5-9B` (9.0B, 1× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 56 / 48 | 341 / 271 | 3.98 / 3.20 | 313.4 / 313.5 | 1251.6 / 1016.8 | 3672 / 3668 |
| Math Reasoning | 114 | 65 / 56 | 421 / 314 | 4.91 / 3.70 | 313.6 / 313.6 | 1543.0 / 1152.2 | 3672 / 3669 |
| Code Generation | 115 | 131 / 130 | 420 / 325 | 4.90 / 3.79 | 314.5 / 314.5 | 1542.2 / 1196.8 | 3683 / 3678 |
| Long Context | 115 | 4360 / 4044 | 693 / 568 | 8.26 / 6.85 | 324.2 / 322.3 | 2657.1 / 2216.0 | 3891 / 3846 |
| General Chat & Summ. | 154 | 238 / 133 | 332 / 194 | 3.88 / 2.27 | 313.6 / 314.9 | 1222.8 / 720.1 | 3723 / 3693 |

#### `Qwen3-14B` (14.8B, 1× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 54 / 47 | 239 / 198 | 4.90 / 4.08 | 297.2 / 297.0 | 1454.4 / 1217.7 | 6099 / 6093 |
| Math Reasoning | 114 | 65 / 56 | 284 / 240 | 5.84 / 4.90 | 297.0 / 296.8 | 1734.2 / 1454.3 | 6097 / 6094 |
| Code Generation | 115 | 125 / 124 | 355 / 342 | 7.29 / 7.03 | 296.8 / 297.1 | 2164.2 / 2077.6 | 6099 / 6106 |
| Long Context | 115 | 4257 / 3929 | 473 / 427 | 10.16 / 9.12 | 311.0 / 307.5 | 3114.9 / 2788.7 | 6751 / 6606 |
| General Chat & Summ. | 154 | 236 / 130 | 288 / 175 | 5.94 / 3.61 | 298.7 / 298.0 | 1768.2 / 1058.2 | 6170 / 6135 |

#### `Qwen3.5-27B` (27.0B, 2× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 56 / 48 | 420 / 329 | 8.42 / 6.60 | 622.9 / 623.5 | 5251.4 / 4125.2 | 12521 / 12509 |
| Math Reasoning | 114 | 65 / 56 | 385 / 336 | 7.72 / 6.75 | 623.9 / 623.8 | 4816.9 / 4206.9 | 12541 / 12513 |
| Code Generation | 115 | 131 / 130 | 453 / 356 | 9.09 / 7.16 | 624.3 / 624.6 | 5674.4 / 4498.6 | 12553 / 12532 |
| Long Context | 115 | 4360 / 4044 | 720 / 535 | 14.66 / 10.93 | 643.4 / 640.0 | 9344.8 / 7012.6 | 13255 / 13069 |
| General Chat & Summ. | 154 | 238 / 133 | 329 / 190 | 6.62 / 3.83 | 625.8 / 625.8 | 4138.7 / 2402.9 | 12789 / 12678 |

#### `Qwen2.5-72B-Instruct` (72.0B, 4× H100)

| Task Category | $N$ | Prompt Tok (Mean / Med) | Output Tok (Mean / Med) | Latency s (Mean / Med) | Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 114 | 71 / 64 | 171 / 120 | 4.68 / 3.30 | 1352.5 / 1352.1 | 6322.8 / 4477.8 | 37068 / 36960 |
| Math Reasoning | 114 | 82 / 74 | 294 / 268 | 8.01 / 7.30 | 1350.5 / 1351.5 | 10813.1 / 9850.1 | 36871 / 36847 |
| Code Generation | 115 | 142 / 141 | 446 / 451 | 12.17 / 12.29 | 1352.1 / 1351.7 | 16449.8 / 16615.8 | 36845 / 36841 |
| Long Context | 115 | 4274 / 3946 | 337 / 285 | 9.59 / 8.12 | 1427.9 / 1413.2 | 13398.4 / 11327.5 | 41858 / 40982 |
| General Chat & Summ. | 154 | 253 / 146 | 279 / 190 | 7.63 / 5.19 | 1355.5 / 1353.9 | 10336.4 / 7006.7 | 37247 / 37087 |

### Table 3B — Batched `B = 32` per Task Category ($N = 1,735$ prompts/model)

#### `gemma-2-2b-it` (2.6B, 1× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 52 | 170 | 2839 / 2962 | 304.3 / 303.4 | 22.2 / 23.4 | 175.0 / 133.7 |
| Math Reasoning | 3 (300) | 61 | 207 | 2940 / 2318 | 305.8 / 302.4 | 26.8 / 31.6 | 119.4 / 130.5 |
| Code Generation | 3 (300) | 117 | 601 | 3861 / 3829 | 329.1 / 327.0 | 52.8 / 56.7 | 87.2 / 88.5 |
| Long Context | 3 (235) | 4200 | 310 | 1333 / 1439 | 445.4 / 438.5 | 100.9 / 92.6 | 340.6 / 331.3 |
| General Chat & Summ. | 5 (500) | 272 | 256 | 3958 / 4081 | 344.6 / 332.3 | 21.8 / 24.8 | 89.4 / 76.4 |

#### `Llama-3.2-3B-Instruct` (3.2B, 1× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 77 | 161 | 2361 / 2061 | 316.4 / 318.6 | 24.7 / 26.4 | 152.8 / 154.7 |
| Math Reasoning | 3 (300) | 85 | 218 | 2587 / 2278 | 321.1 / 318.7 | 33.3 / 41.9 | 145.1 / 139.9 |
| Code Generation | 3 (300) | 133 | 420 | 2988 / 2980 | 322.7 / 323.1 | 45.2 / 45.8 | 108.5 / 106.4 |
| Long Context | 3 (235) | 4017 | 242 | 1173 / 1160 | 464.3 / 434.3 | 92.7 / 109.5 | 398.9 / 410.9 |
| General Chat & Summ. | 5 (500) | 293 | 248 | 3476 / 3484 | 350.0 / 333.7 | 25.2 / 29.9 | 101.9 / 95.6 |

#### `Mistral-7B-Instruct-v0.3` (7.2B, 1× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 51 | 119 | 1803 / 1730 | 338.5 / 338.6 | 22.4 / 21.5 | 189.6 / 195.5 |
| Math Reasoning | 3 (300) | 58 | 269 | 1422 / 1421 | 327.3 / 326.7 | 64.4 / 72.3 | 235.4 / 230.0 |
| Code Generation | 3 (300) | 120 | 333 | 2137 / 2181 | 348.1 / 351.3 | 54.2 / 50.8 | 162.9 / 163.2 |
| Long Context | 3 (235) | 4752 | 164 | 405 / 472 | 503.4 / 455.9 | 166.0 / 174.9 | 1710.4 / 949.0 |
| General Chat & Summ. | 5 (500) | 294 | 270 | 1670 / 1749 | 359.7 / 345.3 | 59.9 / 63.9 | 222.9 / 203.4 |

#### `Qwen3.5-9B` (9.0B, 1× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 56 | 355 | 1156 / 1129 | 332.5 / 331.4 | 102.4 / 104.3 | 302.5 / 301.9 |
| Math Reasoning | 3 (300) | 65 | 458 | 1058 / 985 | 331.2 / 329.0 | 136.1 / 131.2 | 337.9 / 333.9 |
| Code Generation | 3 (300) | 116 | 414 | 1338 / 1184 | 338.7 / 336.2 | 108.2 / 117.4 | 258.9 / 282.3 |
| Long Context | 3 (235) | 4247 | 698 | 1031 / 1048 | 419.1 / 420.3 | 278.3 / 278.0 | 410.5 / 394.6 |
| General Chat & Summ. | 5 (500) | 276 | 368 | 1411 / 1444 | 350.4 / 346.0 | 91.1 / 99.5 | 250.8 / 250.8 |

#### `Qwen3-14B` (14.8B, 1× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 55 | 239 | 576 / 617 | 314.3 / 314.2 | 133.5 / 142.9 | 630.3 / 544.2 |
| Math Reasoning | 3 (300) | 64 | 322 | 845 / 772 | 324.8 / 321.4 | 127.1 / 84.7 | 397.3 / 416.5 |
| Code Generation | 3 (300) | 112 | 339 | 1039 / 1092 | 334.3 / 335.3 | 109.3 / 106.0 | 324.8 / 310.1 |
| Long Context | 3 (235) | 4134 | 502 | 503 / 497 | 430.0 / 420.9 | 415.5 / 506.4 | 857.8 / 847.6 |
| General Chat & Summ. | 5 (500) | 275 | 320 | 940 / 924 | 356.7 / 331.3 | 118.1 / 135.0 | 380.9 / 376.8 |

#### `Qwen3.5-27B` (27.0B, 2× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 56 | 387 | 746 / 786 | 668.1 / 670.6 | 353.1 / 359.1 | 973.3 / 881.9 |
| Math Reasoning | 3 (300) | 65 | 440 | 710 / 825 | 667.7 / 673.0 | 409.9 / 353.7 | 1054.0 / 816.2 |
| Code Generation | 3 (300) | 116 | 431 | 814 / 866 | 679.6 / 674.9 | 368.1 / 336.4 | 845.0 / 780.5 |
| Long Context | 3 (235) | 4247 | 686 | 600 / 655 | 824.1 / 823.2 | 914.6 / 826.0 | 1423.1 / 1274.1 |
| General Chat & Summ. | 5 (500) | 276 | 376 | 835 / 836 | 703.5 / 685.8 | 304.4 / 342.3 | 848.9 / 818.8 |

#### `Qwen2.5-72B-Instruct` (72.0B, 4× H100)

| Task Category | Datasets ($N$) | Prompt Tok (Mean) | Output Tok (Mean) | Out tok/s (Mean / Med) | Avg Power W (Mean / Med) | Energy J/req (Mean / Med) | mJ/tok (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short Factual QA | 4 (400) | 72 | 164 | 643 / 653 | 1475.4 / 1470.5 | 373.2 / 330.5 | 2331.2 / 2252.7 |
| Math Reasoning | 3 (300) | 81 | 323 | 748 / 822 | 1489.9 / 1498.3 | 705.3 / 551.9 | 2042.8 / 1822.6 |
| Code Generation | 3 (300) | 129 | 436 | 848 / 829 | 1501.3 / 1504.2 | 771.6 / 793.3 | 1772.7 / 1785.0 |
| Long Context | 3 (235) | 4151 | 338 | 358 / 374 | 1984.4 / 1921.2 | 1681.2 / 1955.6 | 5906.0 / 5140.7 |
| General Chat & Summ. | 5 (500) | 292 | 298 | 706 / 724 | 1552.5 / 1494.1 | 656.9 / 760.9 | 2226.4 / 2064.3 |
