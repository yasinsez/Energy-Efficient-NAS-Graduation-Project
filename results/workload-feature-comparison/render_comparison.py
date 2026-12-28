"""Render interactive workload feature comparison chart from verified run JSONs."""
from __future__ import annotations

import json
from pathlib import Path

from orx_chart import render_chart

HERE = Path(__file__).resolve().parent
DEC = json.loads((HERE / "decider_multiaxis_results.json").read_text(encoding="utf-8"))
NV = json.loads((HERE / "nvidia_deberta_results.json").read_text(encoding="utf-8"))

SUBS = [
    ("nq_open", "NQ-Open"),
    ("mmlu", "MMLU"),
    ("gsm8k", "GSM8K"),
    ("humaneval", "HumanEval"),
    ("longbench_v2", "LongBench"),
    ("cnn_dailymail", "CNN/DM"),
    ("alpaca", "Alpaca"),
]

# View 1: Decider v1.3 multi-axis continuous profile (%) per dataset
dec_cols = ["Reason", "Exact", "OutLen", "LongDep"]
dec_keys = [
    "reasoning_complexity",
    "exactness_sensitivity",
    "expected_output_length",
    "long_context_dependency",
]
dec_series = []
for sub_key, sub_label in SUBS:
    mf = DEC["per_subsource"][sub_key]["mean_features"]
    dec_series.append(
        {
            "name": sub_label,
            "points": [{"step": j, "dec_pct": round(mf[k] * 100.0, 1)} for j, k in enumerate(dec_keys)],
        }
    )

# View 2: NVIDIA DeBERTa-v3 local continuous profile (%) per dataset
nv_cols = ["Comp", "Reas", "Crea", "Dom", "Cnst", "Code", "Summ", "OpenQA", "ClsdQA"]
nv_series = []
for sub_key, sub_label in SUBS:
    mc = NV["per_subsource"][sub_key]["mean_complexity"]
    mt = NV["per_subsource"][sub_key]["mean_task_probs"]
    vals = [
        mc["prompt_complexity_score"] * 100.0,
        mc["reasoning"] * 100.0,
        mc["creativity_scope"] * 100.0,
        mc["domain_knowledge"] * 100.0,
        mc["constraint_ct"] * 100.0,
        mt["Code Generation"] * 100.0,
        mt["Summarization"] * 100.0,
        mt["Open QA"] * 100.0,
        mt["Closed QA"] * 100.0,
    ]
    nv_series.append(
        {
            "name": sub_label,
            "points": [{"step": j, "nv_pct": round(v, 1)} for j, v in enumerate(vals)],
        }
    )

# View 3: 5-Fold CV accuracy across feature representations (%)
probe_bars = [
    ("NV Comp (7d)", NV["feature_probes_5fold_cv"]["nvidia_complexity_7dim"]["accuracy"] * 100.0),
    ("NV Task12 (12d)", NV["feature_probes_5fold_cv"]["nvidia_task12_only"]["accuracy"] * 100.0),
    ("Dec 4-Axes (4d)", DEC["feature_probes_5fold_cv"]["decider_4axes_only"]["accuracy"] * 100.0),
    ("NV All (19d)", NV["feature_probes_5fold_cv"]["nvidia_all_19dim"]["accuracy"] * 100.0),
    ("O(1) Sys (7d)", DEC["feature_probes_5fold_cv"]["o1_system_only"]["accuracy"] * 100.0),
    ("O(1)+NV (26d)", NV["feature_probes_5fold_cv"]["hybrid_o1_plus_nvidia"]["accuracy"] * 100.0),
    ("O(1)+Dec4 (11d)", DEC["feature_probes_5fold_cv"]["o1_plus_4axes"]["accuracy"] * 100.0),
]

render_chart(
    HERE / "feature-comparison.html",
    title="Continuous Workload Feature Fingerprints: Decider v1.3 vs. Local NVIDIA DeBERTa-v3",
    subtitle="250 stratified prompts across 7 datasets (seed=42, single seed) · use selector to switch between Decider axes, NVIDIA local heads, and 5-fold CV separability",
    metrics=[
        {
            "key": "dec_pct",
            "label": "Mean score",
            "unit": "%",
            "type": "heatmap",
            "columns": dec_cols,
            "xLabel": "Decider v1.3 continuous axes",
            "yLabel": "Dataset",
            "colorMin": 0.0,
            "colorMax": 100.0,
            "digits": 1,
            "series": dec_series,
        },
        {
            "key": "nv_pct",
            "label": "Mean score / prob",
            "unit": "%",
            "type": "heatmap",
            "columns": nv_cols,
            "xLabel": "NVIDIA DeBERTa-v3 complexity & task heads",
            "yLabel": "Dataset",
            "colorMin": 0.0,
            "colorMax": 100.0,
            "digits": 1,
            "series": nv_series,
        },
        {
            "key": "cv_acc",
            "label": "5-fold CV accuracy",
            "unit": "%",
            "type": "bar",
            "xLabel": "Continuous feature set",
            "yLabel": "5-Fold CV Accuracy (%)",
            "series": [
                {
                    "name": "Logistic probe (5-fold CV)",
                    "points": [
                        {"step": idx, "label": label, "cv_acc": round(val, 2)}
                        for idx, (label, val) in enumerate(probe_bars)
                    ],
                }
            ],
        },
    ],
)
print("Wrote", HERE / "feature-comparison.html")
