# Energy-Efficient Neural Architecture Search for LLM Inference

CENG 415 graduation project. We study how to run an existing large language
model with less energy: how the prompt, the task and the vLLM settings change
latency and energy, and how well these can be predicted before running.

## Folders

| Folder | Contents |
|---|---|
| [`roofline/`](roofline) | Roofline latency model, its dataset and report (October) |
| [`experiments/`](experiments) | Code of the ten experiments, in order |
| [`results/`](results) | Measurements, tables, figures and analysis scripts |
| [`papers/`](papers) | Papers we used at the start of the project |

## Experiments and their results

| Code | Question | Results |
|---|---|---|
| `01-decider-5-class-baseline` | Can Decider v1.3 recognise the type of a prompt? | `decider-v1-3-baseline` |
| `02-decider-multi-axis` | Do several scores per prompt help? | `workload-feature-comparison` |
| `03-nvidia-deberta-classifier` | How does NVIDIA's small classifier compare? | `workload-feature-comparison` |
| `04-output-length-roofline-qwen3-14b` | Predicted answer length and roofline against Qwen3-14B | `qwen3-14b-roofline-validation` |
| `05-dataset-agnostic-4-axis` | Features that do not depend on the dataset | `dataset-agnostic-validation` |
| `06-zero-shot-profiling` | The same with fixed rules and no trained regression | `dataset-agnostic-validation` |
| `07-feature-importance-12-datasets` | Which features matter on new datasets? | `ood-feature-importance-fusion` |
| `08-corrected-protocol-18-datasets` | Final test with rules fixed in advance | `corrected-protocol-validation` |
| `09-multi-model-h100` | Seven LLMs, 18 datasets, measured energy | `multi-model-bsc-benchmark` |
| `10-vllm-knob-sweep-qwen3-14b` | 108 vLLM settings, 14 workloads, 1,128 measurements | `stage1-qwen3-14b-knobs` |

Experiments 09 and 10 ran on NVIDIA H100 GPUs of MareNostrum 5 (Barcelona
Supercomputing Center).
