<p align="center">
  <img src="docs/images/header.png" width="100%" alt="Same model, same GPU, 15 times the energy. Dots show the GPU energy per output token of 96 vLLM configurations on nine workloads, from 109 to 1,660 mJ.">
</p>

<h1 align="center">Energy-Efficient Neural Architecture Search<br>for LLM Inference</h1>

<p align="center">
  <b>We predict how much energy a prompt will need before it runs,<br>and use this to choose the best configuration of the inference engine.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-work_in_progress-E69F00" alt="Status: work in progress">
  <img src="https://img.shields.io/badge/LLM-Qwen3--14B-0072B2" alt="LLM: Qwen3-14B">
  <img src="https://img.shields.io/badge/engine-vLLM_0.28.0-0072B2" alt="Engine: vLLM 0.28.0">
  <img src="https://img.shields.io/badge/GPU-NVIDIA_H100-76B900?logo=nvidia&logoColor=white" alt="GPU: NVIDIA H100">
  <img src="https://img.shields.io/badge/measurements-1%2C128-4B5560" alt="1,128 measurements">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11 or newer">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#results-so-far">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#data">Data</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#team">Team</a>
</p>

---

## Overview

A large language model (LLM) is trained once, but it answers requests all the time. The energy of an answer is not fixed: it changes with the prompt and with the settings of the inference engine. Most systems still use the same settings for all prompts.

This graduation project (CENG 415, İzmir Institute of Technology) asks two questions:

1. **Can we predict the energy of a prompt before it runs?**
2. **Can we use this prediction to send each prompt to the best of a few ready vLLM configurations**, which we call *pools*?

The LLM itself is not changed or trained again. We search only over the settings of the engine: number format, attention kernel, caching, number of parallel requests and others.

**Main findings until December 2026**

| Finding | Value |
|---|---|
| Range of energy per output token, with one LLM on one type of GPU | 109 to 1,660 mJ |
| Energy saved by one selected configuration on five workloads that were not used to choose it | **51%** |
| Setting with the largest saving when it changes alone | FP8 weights, **32%** (median) |
| Variation in energy that is between prompts of the same dataset (log scale) | about 60% |
| Prediction error on unseen workloads, if the length of the answer is known | 15% |
| The same, if the length of the answer is not known | about 42% |

> [!NOTE]
> All savings are compared with our own reference configuration, which is **not** the default of vLLM. The comparison with the default is planned for January 2027.

<details>
<summary><b>Why does the title say "neural architecture search"?</b></summary>
<br>

Normally, neural architecture search tries out many network designs and keeps the one that fits the hardware best. We do the same kind of search, but we try out engine settings instead of network layers. This is much cheaper: every new network must be trained first, while a setting can be tested on a finished model within minutes.

</details>

## Results so far

### 1. One configuration saves energy on every workload

We measured 108 configurations and selected the one with the lowest mean energy on nine main workloads. Then we tested it on five other workloads.

<p align="center">
  <img src="docs/images/result-1-workloads.png" width="100%" alt="Energy per output token for 14 workloads. The selected configuration uses 43 to 71 percent less energy than the reference on every workload.">
</p>

| Mean GPU energy | Main, mJ per token | Main, J per request | Held out, mJ per token | Held out, J per request |
|---|--:|--:|--:|--:|
| Reference configuration | 522.9 | 192.1 | 555.3 | 118.9 |
| **Selected configuration** | **224.0**&nbsp;(−57%) | **87.0**&nbsp;(−55%) | **270.6**&nbsp;(−51%) | **59.1**&nbsp;(−50%) |
| Best for each workload, known only afterwards | 210.1 | 82.4 | 239.9 | 52.0 |

Accuracy stayed almost the same: +0.3 percentage points on average on the ten workloads with right or wrong answers, and −0.004 ROUGE-L on the four text workloads. These differences are too small to mean anything with only 100 prompts per workload.

### 2. A few settings make most of the difference

Here only one setting changes at a time. FP8 weights and more parallel requests save energy. Allowing only 8 parallel requests more than doubles it. Prefix caching helps only if the prompts share a long beginning.

<p align="center">
  <img src="docs/images/result-2-settings.png" width="100%" alt="Change in energy for 18 single changes of a setting. FP8 weights save 32 percent, 64 parallel requests 17 percent, 128 parallel requests 14 percent. Only 8 parallel requests cost 116 percent more. All other changes are within 10 percent.">
</p>

### 3. Low energy does not mean slow answers

The selected configuration is also faster than our reference: 18.0 ms instead of 28.7 ms per output token.

<p align="center">
  <img src="docs/images/result-3-speed.png" width="100%" alt="Energy per output token against time per output token for 96 configurations. The selected configuration has the lowest energy, 224 mJ, and is among the fastest with 18.0 ms. The Pareto front has three configurations.">
</p>

### 4. The length of the answer decides the energy of a prompt

We also ran 612 prompts one by one on seven LLMs. The energy follows the length of the answer almost exactly. The name of the dataset is not enough to predict it, because prompts of the same dataset are very different.

<p align="center">
  <img src="docs/images/result-4-prompts.png" width="100%" alt="Left: energy per request grows with the length of the answer for seven LLMs, with a correlation above 0.99 for each. Right: energy per request of Qwen3-14B for 18 datasets, with a large spread inside each dataset.">
</p>

### 5. Predicting the length is the main open problem

A calibrated roofline model predicts the energy well if we give it the true length of the answer. Before the run, this length is not known. Our first length predictor helps, but only with the scores of a second model, Decider, and running Decider costs more than we could save.

<p align="center">
  <img src="docs/images/result-5-predictor.png" width="100%" alt="Median error of the predicted energy. Unseen workloads: 15 percent with the true length, 42 percent with a typical length, 43 percent with the length estimated by Decider. Single prompts, Qwen3-14B: 0.7, 39, 52 and 50 percent.">
</p>

<details>
<summary><b>Length prediction in numbers (Qwen3-14B)</b></summary>
<br>

Length classes: *short* (under 100 tokens), *medium* (100 to 349) and *long* (350 or more). For the "unseen" columns, the predictor never saw any prompt of the tested dataset.

| Input of the predictor | Class correct (known) | Class correct (unseen) | Energy error (unseen) |
|---|--:|--:|--:|
| All features | 80% | 67% | 39% |
| All features without Decider | 67% | 53% | 52% |
| No features | 55% | 55% | 50% |
| True length | 100% | 100% | 0.7% |

</details>

### 6. The task type can be recognized, but it must be cheap

Two pretrained models recognize the type of a prompt (math, code, long context and others). The accurate one costs more than four times as much energy as the answer, which needs 77 J on average with the selected configuration.

| Method | First datasets | Added datasets | New datasets | Time | Energy |
|---|--:|--:|--:|--:|--:|
| Decider v1.3 (27B), with a text-length rule | 94.3% | 95.1% | 100% | 951&nbsp;ms | 356&nbsp;J |
| Decider v1.3 (27B), without the length | 85.7% | 69.1% | 99.5% | 951&nbsp;ms | 356&nbsp;J |
| NVIDIA prompt classifier (0.18B) | 90.8% | 73.5% | 90.1% | 15&nbsp;ms | 4.2&nbsp;J |

The three columns in the middle are macro-F1 scores on 612 prompts from 18 datasets. Time and energy are means for one prompt at a time on an H100. In batches, the NVIDIA classifier needs only 0.5 J.

## How it works

<p align="center">
  <img src="docs/images/method.png" width="100%" alt="Offline: measure configurations, train the predictor, find the Pareto front, choose three to five pools. Online: read the prompt, predict its cost in each pool, route it to one pool.">
</p>

**Offline**, once for each LLM and GPU, we measure many configurations and train a predictor in two steps. Step 1 predicts the length of the answer from features of the prompt. Step 2 turns both lengths and the configuration into joules with a *roofline model*, which knows how fast the GPU can compute and read memory, and which we fit to our measurements. The best few configurations become the pools.

**Online**, a new prompt goes through the predictor first. The router then sends it to the cheapest pool that is still fast and accurate enough. What the router itself consumes is part of the bill.

## Experiments

| Step | Question | Code | Results |
|---|---|---|---|
| Oct 2026 | Can a roofline model predict the latency without knowing the task? | [`roofline`](roofline) | [report](roofline/roofline_report.pdf) |
| 01 | Can Decider v1.3 recognize the type of a prompt? | [`01-decider-5-class-baseline`](experiments/01-decider-5-class-baseline) | [`decider-v1-3-baseline`](results/decider-v1-3-baseline) |
| 02 | Do several scores per prompt help? | [`02-decider-multi-axis`](experiments/02-decider-multi-axis) | [`workload-feature-comparison`](results/workload-feature-comparison) |
| 03 | How does NVIDIA's small classifier compare? | [`03-nvidia-deberta-classifier`](experiments/03-nvidia-deberta-classifier) | [`workload-feature-comparison`](results/workload-feature-comparison) |
| 04 | How close are the predicted answer length and the roofline model to Qwen3-14B? | [`04-output-length-roofline-qwen3-14b`](experiments/04-output-length-roofline-qwen3-14b) | [`qwen3-14b-roofline-validation`](results/qwen3-14b-roofline-validation) |
| 05 | Which features do not depend on the dataset? | [`05-dataset-agnostic-4-axis`](experiments/05-dataset-agnostic-4-axis) | [`dataset-agnostic-validation`](results/dataset-agnostic-validation) |
| 06 | Does it also work with fixed rules and no trained regression? | [`06-zero-shot-profiling`](experiments/06-zero-shot-profiling) | [`dataset-agnostic-validation`](results/dataset-agnostic-validation) |
| 07 | Which features matter on new datasets? | [`07-feature-importance-12-datasets`](experiments/07-feature-importance-12-datasets) | [`ood-feature-importance-fusion`](results/ood-feature-importance-fusion) |
| 08 | Final test of the task type, with rules fixed in advance | [`08-corrected-protocol-18-datasets`](experiments/08-corrected-protocol-18-datasets) | [`corrected-protocol-validation`](results/corrected-protocol-validation) |
| 09 | How much energy do seven LLMs need on 18 datasets? | [`09-multi-model-h100`](experiments/09-multi-model-h100) | [`multi-model-bsc-benchmark`](results/multi-model-bsc-benchmark) |
| 10 | How do 11 vLLM settings change the energy of Qwen3-14B? | [`10-vllm-knob-sweep-qwen3-14b`](experiments/10-vllm-knob-sweep-qwen3-14b) | [`stage1-qwen3-14b-knobs`](results/stage1-qwen3-14b-knobs) |
| Dec 2026 | Can we predict the length of the answer and the energy? | [`output-length-predictor-check`](results/output-length-predictor-check) | in the same folder |

Experiments 09 and 10 ran on NVIDIA H100 GPUs (64 GB) of the MareNostrum 5 supercomputer.

<details>
<summary><b>The 11 engine settings of experiment 10</b></summary>
<br>

There are 15,872 legal combinations, and we ran 108.

| Setting | Values | Reference | Selected |
|---|---|---|---|
| Attention kernel | FlashAttention-3, FlashAttention-2, FlashInfer, Triton | FlashAttention-3 | FlashAttention-2 |
| Compiler (`torch.compile`) | off, on | on | on |
| CUDA graphs | none, piecewise, full and piecewise | full and piecewise | piecewise |
| Number format of the weights | BF16, FP8 | BF16 | FP8 |
| Number format of the KV cache | BF16, FP8 | BF16 | FP8 |
| Prefix caching | off, on | off | on |
| Prefill token budget (chunked prefill) | off, 512, 2,048, 8,192 | 8,192 | 512 |
| Maximum number of parallel requests | 8, 32, 64, 128 | 32 | 64 |
| Cache block size | 16, 32 | 16 | 16 |
| GPU memory limit | 0.75, 0.90 | 0.90 | 0.90 |
| Speculative decoding | off, n-gram | off | n-gram |

</details>

<details>
<summary><b>The 14 workloads of experiment 10</b></summary>
<br>

Each workload has 100 prompts. Lengths are means for the reference configuration, in tokens. Long documents are shortened to at most 16,000 characters.

| Workload | Type | Input | Output | Accuracy measure | Use |
|---|---|--:|--:|---|---|
| Alpaca | General instructions | 30 | 369 | ROUGE-L | main |
| CNN/DailyMail | Summarization | 891 | 221 | ROUGE-L | main |
| GSM8K | Math | 75 | 274 | Exact match | main |
| MATH, algebra | Math | 65 | 545 | Exact match | main |
| HumanEval | Code | 145 | 438 | Unit tests | main |
| LongBench v2 | Long context | 4,807 | 589 | Multiple choice | main |
| MMLU | Short factual questions | 98 | 373 | Multiple choice | main |
| Natural Questions | Short factual questions | 23 | 218 | Relaxed match | main |
| QMSum, shared prefix | Long context | 3,245 | 229 | ROUGE-L | main |
| ARC-Challenge | Short factual questions | 72 | 215 | Multiple choice | held out |
| BigCodeBench | Code | 161 | 287 | Unit tests | held out |
| DialogSum | Summarization | 224 | 93 | ROUGE-L | held out |
| QuALITY | Long context | 3,601 | 252 | Multiple choice | held out |
| SVAMP | Math | 53 | 153 | Exact match | held out |

</details>

## Data

| File | One row is | Rows |
|---|---|--:|
| [`stage1_master_table.csv`](results/stage1-qwen3-14b-knobs/stage1_master_table.csv) | one configuration on one workload in one run | 1,128 |
| [`multi_model_per_prompt_b1.csv`](results/multi-model-bsc-benchmark/multi_model_per_prompt_b1.csv) | one prompt on one LLM, alone on the GPU, with its energy | 4,284 |
| [`multi_model_per_dataset_batched.csv`](results/multi-model-bsc-benchmark/multi_model_per_dataset_batched.csv) | one dataset on one LLM, up to 32 prompts together, with its energy | 126 |
| [`multi_model_per_prompt_batched.csv`](results/multi-model-bsc-benchmark/multi_model_per_prompt_batched.csv) | one prompt on one LLM in these batches: lengths and features, no energy | 12,145 |
| [`benchmark_prompts_scored.jsonl`](results/multi-model-bsc-benchmark/benchmark_prompts_scored.jsonl) | one prompt with all its features | 1,735 |
| [`reproduced_dataset.csv`](roofline/reproduced_dataset.csv) | one earlier H100 run with one, two or four GPUs | 450 |

The files hold item IDs, and at most a short preview of a prompt. Full prompts, answers and answer keys are not included.

**How we measured.** We read the energy counter of the GPU (NVML) right before and after a run, so starting the model is not included. Experiment 10 sends all 100 prompts of a workload at once. Decoding is greedy, thinking mode is off, and answers stop at 2,048 tokens.

<details>
<summary><b>Main columns of <code>stage1_master_table.csv</code></b></summary>
<br>

| Column | Meaning |
|---|---|
| `config_id`, `dataset`, `rep_id` | Configuration, workload and number of the run |
| `eval_split` | `train_lodo` for the main workloads, `blind_holdout` for the held-out ones |
| `attention_backend` … `speculative_method` | The 11 engine settings |
| `q14_mj_per_out_tok`, `q14_j_per_req` | GPU energy per output token (mJ) and per request (J) |
| `q14_ttft_p50_ms`, `q14_tpot_p50_ms`, `q14_e2e_p50_s` | Medians: wait for the first token, time for each further token, whole request |
| `q14_out_tok_s` | Output tokens per second |
| `q14_task_metric_name`, `q14_task_accuracy` | Accuracy measure and its value, from 0 to 1 |
| `q14_num_length_capped` | Number of answers that were cut at 2,048 tokens |
| `mf_*`, `deb_*`, `dec4b_*` | Prompt features: simple text measures, scores of the NVIDIA classifier, scores of the small Decider (4B) |

The reference is `s1_cfg_001`, and the selected configuration is `s1_cfg_033`.

</details>

**Example:** the five configurations with the lowest mean energy on the main workloads.

```python
import pandas as pd

d = pd.read_csv("results/stage1-qwen3-14b-knobs/stage1_master_table.csv")
main = d[d.eval_split == "train_lodo"]
energy = main.groupby(["config_id", "dataset"]).q14_mj_per_out_tok.median().unstack()
print(energy.mean(axis=1).nsmallest(5).round(1))
```

## Getting started

### Repeat the analysis (no GPU needed)

```sh
git clone https://github.com/yasinsez/Energy-Efficient-NAS-Graduation-Project.git
cd Energy-Efficient-NAS-Graduation-Project
python -m pip install numpy pandas matplotlib scipy scikit-learn

python docs/make_figures.py              # all pictures of this page
python results/term_report_checks.py     # numbers of experiment 10
```

More tests, each in its own folder. They write their numbers to a JSON file or print them:

```sh
# December: prediction of energy and answer length
cd results/output-length-predictor-check
python roofline_stage1.py                # energy of unseen workloads
python length_to_energy.py               # energy of single prompts, about a minute
cd ../..

# October: latency with the roofline model
cd roofline
python train_latency_predictor.py
cd ..
```

### Run the experiments again

- **Experiments 01 to 08** classify prompts. They download the public datasets, and the ones with Decider need an [OpenRouter](https://openrouter.ai) key in `OPENROUTER_API_KEY`.

  ```sh
  cd experiments/08-corrected-protocol-18-datasets      # needs uv: https://docs.astral.sh/uv
  uv run python decider_eval/run_experiment.py
  ```

- **Experiments 09 and 10** need NVIDIA H100 GPUs. The scripts submit jobs to MareNostrum 5, so the account, the paths and the SSH host must be changed for another cluster.

A run may overwrite files in `results/`. Read [`experiments/README.md`](experiments/README.md) first.

## Repository structure

```text
.
├── docs/          pictures of this page and the script that draws them
├── experiments/   code of the ten experiments, one folder each
├── papers/        the papers we presented, with a list
├── results/       measurements, tables, figures and analysis scripts
└── roofline/      latency model from October, its dataset and report
```

## Roadmap

<p align="center">
  <img src="docs/images/roadmap.png" width="100%" alt="Plan from July 2026 to June 2027. Done: literature and problem definition. In progress: prompt features, energy measurements, prediction. Planned: Pareto pools and router from March 2027, validation, open release and thesis from April to June 2027.">
</p>

- [x] Measure seven LLMs on 18 datasets
- [x] Measure 108 configurations of Qwen3-14B on one GPU
- [x] Test a first predictor on unseen workloads and datasets
- [ ] Measure vLLM's default settings, and repeat the most important runs
- [ ] Measure selected configurations on two and four GPUs
- [ ] Predict the length of the answer with cheap features
- [ ] Build the pools and the router
- [ ] Test the router on real GPUs, and publish the final code and dataset

## Limits

- **The reference is our own.** The savings are not savings against the default of vLLM.
- **GPU energy only.** The energy of the CPU, memory and cooling is not included.
- **One main LLM, one engine and one type of GPU.** Another GPU may have another best configuration.
- **Most configurations were run once.** We repeated eight of them three times, and the results were mostly within a few percent (median coefficient of variation 1.9%). If an answer does not stop before 2,048 tokens, it keeps the GPU busy and changes the energy of the whole run. For this reason, result 2 compares only runs of the same kind.
- **Very short answers are measured roughly.** The energy of the small LLMs comes in steps of about 27 J, which fits a counter that is updated every 0.1 s. For Qwen3-14B this hardly matters, because a typical request takes about 5 s.
- **Two workloads say little about accuracy.** LongBench v2 answers are no better than guesses, probably because we cut the documents. Many BigCodeBench tasks fail because we test them without extra Python packages.

## Papers

The papers we presented are in [`papers/`](papers). These are the closest to our work:

- N. Zine et al., [Attention to Detail: Evaluating Energy, Performance, and Accuracy Trade-offs Across vLLM Configurations](https://arxiv.org/abs/2607.09172), 2026
- J. Stojkovic et al., [DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency](https://doi.org/10.1109/HPCA61900.2025.00102), HPCA 2025
- S. Imai et al., Predicting LLM Inference Latency: A Roofline-Driven ML Method, ML for Systems Workshop at NeurIPS, 2024
- K. T. Chitty-Venkata and A. K. Somani, [Neural Architecture Search Survey: A Hardware Perspective](https://doi.org/10.1145/3524500), ACM Computing Surveys, 2022

## Use of AI tools

We used generative AI in this project. All measured values come from runs on real GPUs, not from an AI tool.

| Tool | Used for |
|---|---|
| Gemini models (Google), through Antigravity and OpenResearch, July – December 2026 | Searching for papers, writing and debugging the code of the experiments and the analysis, preparing cluster jobs |
| Claude Opus models (Anthropic), through OpenResearch, December 2026 | Code and analysis of the early predictor tests, recalculating numbers, organizing this repository |
| Claude Opus 5.5 and 5.6 (Anthropic), in the Claude app, November – December 2026 | Writing this README, its pictures and `docs/make_figures.py`; writing `results/term_report_checks.py`; correcting `stage1_report.md` |

## Team

- **Authors:** [Yasin Sezgin](https://github.com/yasinsez) and [Berzan Tan](https://github.com/Berzan-Tan)
- **Advisor:** Assoc. Prof. Dr. Işıl Öz
- **Institution:** Computer Engineering Department, İzmir Institute of Technology

**Acknowledgements.** The GPU experiments ran on MareNostrum 5 at the Barcelona Supercomputing Center, with access through our advisor. Our advisor also coordinated the 450 older H100 runs in `roofline/`, which were made before this project.

## Citation

```bibtex
@misc{sezgin2026energy,
  author = {Sezgin, Yasin and Tan, Berzan},
  title  = {Energy-Efficient Neural Architecture Search for {LLM} Inference},
  year   = {2026},
  note   = {Graduation project, {\.I}zmir Institute of Technology. Work in progress},
  url    = {https://github.com/yasinsez/Energy-Efficient-NAS-Graduation-Project}
}
```

## License

This repository has no license yet. Please contact us before you reuse the code or the data. The papers in `papers/`, the models and the datasets have their own licenses.
