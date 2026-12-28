"""Render interactive H100 Roofline & Qwen3-14B output-length validation chart."""
from __future__ import annotations

import json
from pathlib import Path

from orx_chart import render_chart

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
RECS = [json.loads(l) for l in (HERE / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]

# View 1: Predicted vs Actual H100 Roofline Latency (Batch=1, ms, log-log scatter)
zs_pts = [
    {"step": round(float(r["roofline_b1_actual_ms"]), 1), "pred_ms": round(float(r["roofline_b1_zs_ms"]), 1)}
    for r in RECS
]
cal_pts = [
    {"step": round(float(r["roofline_b1_actual_ms"]), 1), "pred_ms": round(float(r["roofline_b1_cal_ms"]), 1)}
    for r in RECS
]
# Reference y = x diagonal (ideal oracle line)
min_ms = min(p["step"] for p in cal_pts)
max_ms = max(p["step"] for p in cal_pts)
diag_pts = [{"step": round(min_ms, 1), "pred_ms": round(min_ms, 1)}, {"step": round(max_ms, 1), "pred_ms": round(max_ms, 1)}]

# View 2: End-to-End H100 Roofline Latency & Energy MAPE (%) across methods
method_order = [
    ("fixed_median_baseline", "Fixed Med"),
    ("decider_9bin_zeroshot_geo", "Decider ZS (Geo)"),
    ("decider_9bin_zeroshot_arith", "Decider ZS (Arith)"),
    ("decider_9bin_calibrated_cv", "Decider Len Cal"),
    ("o1_features_only_cv", "O(1) Only CV"),
    ("hybrid_o1_plus_decider_cv", "Hybrid O(1)+Dec"),
]
b1_lat_pts = [
    {"step": i, "label": lbl, "mape_pct": round(RES["roofline_h100_batch1"][k]["lat_mape_pct"], 1)}
    for i, (k, lbl) in enumerate(method_order)
]
b1_eng_pts = [
    {"step": i, "label": lbl, "mape_pct": round(RES["roofline_h100_batch1"][k]["energy_mape_pct"], 1)}
    for i, (k, lbl) in enumerate(method_order)
]
b32_eng_pts = [
    {"step": i, "label": lbl, "mape_pct": round(RES["roofline_h100_batch32"][k]["energy_mape_pct"], 1)}
    for i, (k, lbl) in enumerate(method_order)
]

# View 3: Per-Dataset Median Output Tokens — Actual Qwen3-14B vs Decider Zero-Shot vs Calibrated Hybrid
sub_order = [
    ("nq_open", "NQ-Open"),
    ("alpaca", "Alpaca"),
    ("cnn_dailymail", "CNN/DM"),
    ("gsm8k", "GSM8K"),
    ("mmlu", "MMLU"),
    ("humaneval", "HumanEval"),
    ("longbench_v2", "LongBench-v2"),
]
act_pts = [
    {"step": i, "label": lbl, "med_toks": round(RES["per_subsource"][k]["actual_median_out"], 1)}
    for i, (k, lbl) in enumerate(sub_order)
]
zs_med_pts = [
    {"step": i, "label": lbl, "med_toks": round(RES["per_subsource"][k]["zs_median_out"], 1)}
    for i, (k, lbl) in enumerate(sub_order)
]
cal_med_pts = [
    {"step": i, "label": lbl, "med_toks": round(RES["per_subsource"][k]["cal_median_out"], 1)}
    for i, (k, lbl) in enumerate(sub_order)
]

render_chart(
    HERE / "roofline-validation.html",
    title="Qwen3-14B Output-Length & Analytical H100 Roofline Validation (N=250)",
    subtitle="250 stratified prompts (seed=42, single seed, qwen/qwen3-14b reasoning=off) · switch views to inspect Roofline scatter, method MAPE, and per-dataset length bias",
    metrics=[
        {
            "key": "pred_ms",
            "label": "Predicted H100 Roofline Latency (Batch=1)",
            "unit": "ms",
            "type": "scatter",
            "xScale": "log",
            "yScale": "log",
            "xLabel": "Oracle H100 Roofline Latency from actual Qwen3-14B tokens (ms)",
            "yLabel": "Pre-execution Predicted H100 Roofline Latency (ms)",
            "series": [
                {"name": "Decider v1.3 Zero-Shot (9-bin)", "points": zs_pts, "color": "#d95f02"},
                {"name": "Hybrid O(1)+Decider Calibrated (5-fold CV)", "points": cal_pts, "color": "#1b9e77"},
                {"name": "Ideal Oracle (y = x)", "points": diag_pts, "color": "#555555", "dash": "6 4"},
            ],
        },
        {
            "key": "mape_pct",
            "label": "H100 Roofline Error (MAPE)",
            "unit": "%",
            "type": "bar",
            "xLabel": "Output-length predictor fed into analytical H100 Roofline",
            "yLabel": "MAPE vs Oracle Roofline (%)",
            "series": [
                {"name": "Batch=1 Latency MAPE", "points": b1_lat_pts},
                {"name": "Batch=1 Energy MAPE", "points": b1_eng_pts},
                {"name": "Batch=32 Energy MAPE", "points": b32_eng_pts},
            ],
        },
        {
            "key": "med_toks",
            "label": "Median Output Length",
            "unit": "tokens",
            "type": "bar",
            "xLabel": "Dataset (N=250 total)",
            "yLabel": "Median completion_tokens",
            "series": [
                {"name": "Actual Qwen3-14B", "points": act_pts},
                {"name": "Decider v1.3 Zero-Shot (9-bin)", "points": zs_med_pts},
                {"name": "Hybrid O(1)+Decider Calibrated", "points": cal_med_pts},
            ],
        },
    ],
)
print("Wrote", HERE / "roofline-validation.html")
