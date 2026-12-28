# Results

| Folder | Main files |
|---|---|
| `decider-v1-3-baseline` | `results.json`, `predictions.jsonl` |
| `workload-feature-comparison` | Decider and NVIDIA classifier predictions |
| `qwen3-14b-roofline-validation` | `results.json`, `roofline-validation.html` |
| `dataset-agnostic-validation` | `results.json`, `predictions.jsonl` |
| `ood-feature-importance-fusion` | `results.json`, figure and its script |
| `corrected-protocol-validation` | `results.json`, figure and its script |
| `workload-profiling-report` | Written report on the prompt experiments |
| `multi-model-bsc-benchmark` | Per-prompt and per-dataset energy of seven LLMs |
| `stage1-qwen3-14b-knobs` | `stage1_master_table.csv`, `stage1_report.md`, `raw/` |
| `output-length-predictor-check` | Follow-up analyses: scripts, each with its JSON output |

The scripts in `output-length-predictor-check` read the neighbouring folders, so
keep the folder names. They need numpy, pandas, scipy and scikit-learn.

Tables keep item IDs and at most a short preview of a prompt. Full prompts, full
model answers and benchmark answer keys are not included; the code in
`experiments/` downloads the public datasets again.
