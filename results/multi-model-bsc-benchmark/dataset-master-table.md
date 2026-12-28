# Unified Multi-Model H100 Dataset Master Table (All 10 Jobs: Predictors + 7 Dense LLMs)

> **Color-coded interactive single table (with hatched gray queued placeholders):** [`dataset-master-table.html`](dataset-master-table.html)  
> **Color-coded Excel workbook (Mean & Median sheets, frozen panes, gray queued placeholders):** [`dataset-master-table.xlsx`](dataset-master-table.xlsx)  
> **Complete raw spreadsheet CSV (`18 rows × all columns`, blank cells for queued jobs):** [`dataset_master_table.csv`](dataset_master_table.csv)

### Color-Coded Column Bands Included on Every Row
- **Slate (`#334155`):** Dataset, Group, $N$, $N_{B=1}$, Prompt Chars
- **Teal (`#0e7490`):** Model-Free Prompt Geometry (`Words`, `Lines`, `Ch/Word`, `NL/Word`, `Entropy`, `Zlib`)
- **Emerald / Green (`#047857` / `#15803d`):** NVIDIA DeBERTa-v3 (0.18B) — 6 Complexity Heads + All 12 Task Probabilities + H100 Cost (`B=1 ms`, `B=1 J`, `B=32 J`)
- **Blue (`#1d4ed8`):** Perplexity Decider-Flash (4.0B) — All 7 Raw Axes + `Pred Tok` + H100 Cost (`B=1 ms`, `B=1 J`, `B=16 J`)
- **Violet (`#6d28d9`):** Perplexity Decider-v1.3 (27.0B) — All 7 Raw Axes + `Pred Tok` + H100 Cost *(hatched gray placeholder until job `49550618` completes)*
- **Amber (`#b45309`):** Target LLMs Isolated `B = 1` Energy (J/req) across all 7 models (`7/7` filled, `0` queued placeholders)
- **Rose (`#be123c`):** Target LLMs Batched `B = 32` Energy (J/req) across all 7 models + Actual Out Tok + Peak Power W
- **Hatched Gray:** Queued MareNostrum 5 columns (`Decider-v1.3` H100 cost `49550618`, `Qwen3.5-27B` `49545412`, `Qwen2.5-72B` `49545413`) — left blank in CSV/XLSX and shaded `—` in HTML.

### Quick Plain-Text Snapshot (All Predictors + All 7 Target LLMs on One Row)

| Dataset | Group | Chars | MF Entr | DeBERTa Top / Reas / B32 J | Decider-4B Code / Math / LongCtx / Tok / B1 J | Decider-27B Code / Math / LongCtx / Tok / B1 J | Out Tok (Avg) | Peak W | gemma-2-2b B1 Med / B32 J | Llama-3.2-3B B1 Med / B32 J | Mistral-7B B1 Med / B32 J | Qwen3.5-9B B1 Med / B32 J | Qwen3-14B B1 Med / B32 J | Qwen3.5-27B B1 Med / B32 J | Qwen2.5-72B B1 Med / B32 J |
|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arc_challenge` | Short QA | 262 | 4.33 | Open QA 0.49 / 0.17 / 0.19J | 0.00 / 0.03 / 0.01 / 36t / 80J | 0.00 / 0.04 / 0.00 / 35t / 240J | 227 | 1719W | 259 / 13.3 | 258 / 14.8 | 267 / 17.4 | 1221 / 87.2 | 1307 / 154.7 | 5156 / 282.3 | 5035 / 305.9 |
| `mmlu` | Short QA | 353 | 4.46 | Closed QA 0.37 / 0.15 / 0.38J | 0.01 / 0.12 / 0.02 / 49t / 81J | 0.01 / 0.14 / 0.02 / 56t / 246J | 328 | 1751W | 302 / 18.9 | 343 / 40.7 | 389 / 29.3 | 1449 / 113.8 | 1958 / 158.1 | 4929 / 376.6 | 7759 / 571.9 |
| `nq_open` | Short QA | 49 | 3.80 | Open QA 0.85 / 0.01 / 0.20J | 0.00 / 0.00 / 0.02 / 43t / 76J | 0.01 / 0.00 / 0.01 / 51t / 204J | 224 | 1599W | 80 / 28.8 | 200 / 38.0 | 357 / 23.5 | 722 / 111.9 | 1009 / 90.4 | 2358 / 412.0 | 3767 / 355.0 |
| `trivia_qa` | Short QA | 64 | 4.10 | Open QA 0.94 / 0.02 / 0.20J | 0.00 / 0.00 / 0.02 / 32t / 76J | 0.00 / 0.01 / 0.00 / 29t / 205J | 132 | 1610W | 54 / 27.8 | 28 / 5.4 | 299 / 19.4 | 534 / 96.7 | 519 / 131.0 | 2034 / 341.5 | 3109 / 260.1 |
| `gsm8k` | Math | 247 | 4.23 | Closed QA 0.61 / 0.50 / 0.24J | 0.00 / 0.94 / 0.00 / 43t / 80J | 0.00 / 1.00 / 0.00 / 66t / 215J | 285 | 1710W | 218 / 31.6 | 258 / 41.9 | 718 / 72.3 | 1195 / 131.2 | 1514 / 84.7 | 4396 / 280.5 | 10535 / 551.9 |
| `hendrycks_math` | Math | 152 | 4.46 | Open QA 0.53 / 0.37 / 0.33J | 0.00 / 0.94 / 0.00 / 51t / 79J | 0.00 / 0.99 / 0.00 / 97t / 210J | 515 | 1726W | 356 / 41.8 | 339 / 48.8 | 1260 / 89.4 | 2172 / 175.3 | 2611 / 227.5 | 7319 / 595.6 | 16202 / 1295.2 |
| `svamp` | Math | 164 | 4.19 | Closed QA 0.58 / 0.47 / 0.41J | 0.00 / 0.92 / 0.00 / 27t / 78J | 0.00 / 0.98 / 0.00 / 32t / 210J | 160 | 1686W | 109 / 7.0 | 143 / 9.1 | 539 / 31.5 | 640 / 101.9 | 804 / 68.9 | 2301 / 353.7 | 5793 / 268.7 |
| `bigcodebench` | Code | 673 | 4.60 | Code Gen 0.92 / 0.05 / 0.64J | 1.00 / 0.19 / 0.00 / 184t / 86J | 1.00 / 0.19 / 0.00 / 189t / 290J | 456 | 1973W | 939 / 66.4 | 820 / 52.2 | 1234 / 67.8 | 1405 / 77.9 | 1605 / 106.0 | 4932 / 292.7 | 18069 / 793.3 |
| `humaneval` | Code | 448 | 4.42 | Code Gen 0.55 / 0.05 / 0.36J | 0.96 / 0.37 / 0.00 / 100t / 85J | 1.00 / 0.39 / 0.00 / 83t / 259J | 440 | 1919W | 674 / 56.7 | 531 / 45.8 | 913 / 50.8 | 977 / 129.2 | 2557 / 132.2 | 4388 / 475.1 | 16302 / 839.7 |
| `mbpp` | Code | 84 | 3.95 | Code Gen 0.49 / 0.05 / 0.24J | 0.98 / 0.25 / 0.00 / 68t / 77J | 1.00 / 0.36 / 0.00 / 130t / 206J | 379 | 1621W | 577 / 35.3 | 488 / 37.7 | 835 / 43.9 | 1195 / 117.4 | 1721 / 89.6 | 4011 / 336.4 | 12605 / 681.8 |
| `longbench_v2` | Long Ctx | 1134516 | 4.74 | Closed QA 0.44 / 0.04 / 1.22J | 0.01 / 0.07 / 0.37 / 108t / 276J | 0.02 / 0.11 / 0.67 / 88t / 899J | 538 | 2612W | 416 / 92.6 | 459 / 116.3 | 520 / 239.4 | 2510 / 352.2 | 3632 / 506.6 | 9138 / 1210.8 | 14879 / 1955.6 |
| `qmsum` | Long Ctx | 55288 | 4.63 | Summ 0.52 / 0.01 / 0.68J | 0.00 / 0.00 / 0.76 / 152t / 275J | 0.00 / 0.00 / 0.91 / 114t / 885J | 507 | 2600W | 666 / 134.8 | 606 / 109.5 | 720 / 174.9 | 2678 / 278.0 | 3907 / 506.4 | 8596 / 826.0 | 20536 / 2130.4 |
| `quality` | Long Ctx | 24566 | 4.50 | Closed QA 0.52 / 0.04 / 0.76J | 0.00 / 0.01 / 0.39 / 62t / 267J | 0.00 / 0.03 / 0.84 / 36t / 842J | 216 | 2613W | 224 / 75.3 | 195 / 52.2 | 108 / 83.8 | 1261 / 204.6 | 1542 / 233.5 | 4063 / 707.1 | 4629 / 957.6 |
| `alpaca` | Chat/Summ | 85 | 4.05 | Text Gen 0.41 / 0.02 / 0.14J | 0.03 / 0.09 / 0.01 / 92t / 78J | 0.05 / 0.11 / 0.02 / 110t / 205J | 346 | 1630W | 383 / 22.2 | 342 / 25.1 | 599 / 88.9 | 1038 / 99.5 | 1010 / 144.0 | 3047 / 342.3 | 7223 / 815.6 |
| `cnn_dailymail` | Chat/Summ | 4024 | 4.48 | Summ 0.67 / 0.01 / 0.78J | 0.00 / 0.00 / 0.40 / 145t / 203J | 0.00 / 0.00 / 0.93 / 171t / 710J | 254 | 2565W | 225 / 26.5 | 291 / 32.2 | 785 / 59.4 | 1049 / 83.1 | 1323 / 97.6 | 3127 / 281.3 | 8142 / 658.9 |
| `dialogsum` | Chat/Summ | 821 | 4.62 | Summ 0.59 / 0.01 / 0.80J | 0.00 / 0.00 / 0.01 / 68t / 114J | 0.00 / 0.00 / 0.15 / 83t / 330J | 98 | 2144W | 83 / 7.5 | 143 / 8.9 | 332 / 22.2 | 311 / 24.5 | 539 / 35.0 | 1122 / 98.8 | 4051 / 231.2 |
| `dolly_15k` | Chat/Summ | 364 | 4.12 | Open QA 0.44 / 0.02 / 0.79J | 0.00 / 0.00 / 0.01 / 118t / 78J | 0.00 / 0.00 / 0.05 / 143t / 207J | 454 | 1780W | 333 / 28.1 | 288 / 30.2 | 803 / 64.9 | 1417 / 121.9 | 2081 / 178.7 | 4444 / 451.4 | 13929 / 818.1 |
| `no_robots` | Chat/Summ | 535 | 4.22 | Text Gen 0.58 / 0.03 / 0.84J | 0.00 / 0.00 / 0.03 / 158t / 79J | 0.00 / 0.00 / 0.10 / 184t / 212J | 374 | 1780W | 303 / 24.8 | 358 / 29.9 | 1007 / 63.9 | 1004 / 126.3 | 1366 / 135.0 | 3581 / 348.4 | 10074 / 760.9 |
