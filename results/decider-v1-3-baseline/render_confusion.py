"""Generate interactive confusion matrix and subsource accuracy chart from results.json."""
from __future__ import annotations

import json
from pathlib import Path

from orx_chart import render_chart

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

SHORT_LABELS = {
    "short_factual_qa": "QA",
    "math_reasoning": "Math",
    "code_generation": "Code",
    "long_context": "Long",
    "general_chat_summarization": "Chat",
}

categories = DATA["categories"]
col_labels = [SHORT_LABELS[c] for c in categories]
cm = DATA["confusion_matrix"]

# View 1: Row-normalized 5x5 confusion matrix (N = 50 per true class)
cm_series = []
for i, true_cat in enumerate(categories):
    row_total = sum(cm[i])
    pts = [
        {"step": j, "rate": cm[i][j] / row_total if row_total else 0.0}
        for j in range(len(categories))
    ]
    cm_series.append({"name": SHORT_LABELS[true_cat], "points": pts})

# View 2: Per-dataset subsource accuracy (%)
sub_order = [
    ("nq_open", "NQ-Open (25)"),
    ("mmlu", "MMLU (25)"),
    ("gsm8k", "GSM8K (50)"),
    ("humaneval", "HumanEval (50)"),
    ("longbench_v2", "LongBench-v2 (50)"),
    ("cnn_dailymail", "CNN/DM (25)"),
    ("alpaca", "Alpaca (25)"),
]
sub_points = [
    {
        "step": idx,
        "label": label,
        "sub_acc": round(DATA["per_subsource"][key]["accuracy"] * 100.0, 2),
    }
    for idx, (key, label) in enumerate(sub_order)
]

render_chart(
    HERE / "confusion-matrix.html",
    title="Decider v1.3 (27B) — 5-Class Workload Classification",
    subtitle="250 stratified prompts (50/class, single seed=42) · 93.2% accuracy · row-normalized confusion matrix",
    metrics=[
        {
            "key": "rate",
            "label": "Row-normalized share (N=50/row)",
            "type": "confusion",
            "columns": col_labels,
            "xLabel": "Predicted category",
            "yLabel": "True category",
            "colorMin": 0.0,
            "colorMax": 1.0,
            "digits": 2,
            "series": cm_series,
        },
        {
            "key": "sub_acc",
            "label": "Subsource accuracy",
            "unit": "%",
            "type": "bar",
            "xLabel": "Public dataset subsource (N)",
            "yLabel": "Accuracy (%)",
            "series": [{"name": "pplx-decider-v1.3", "points": sub_points}],
        },
    ],
)
print("Wrote", HERE / "confusion-matrix.html")
