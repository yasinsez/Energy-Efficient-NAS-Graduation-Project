"""Generate leak-free 2-panel figure for 12-Dataset Strictly Zero-Shot Evaluation & Latency Pareto."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import orx_figstyle as fs

CATS = [
    "short_factual_qa",
    "math_reasoning",
    "code_generation",
    "long_context",
    "general_chat_summarization",
]


def zs_dec_no_hardlen_v2(r: dict) -> str:
    """Pre-specified no-8k variant (v1, written before Set B was scored)."""
    a = r["decider_8axis"]
    d_code = a["executable_formal_output"]
    d_math = a["quantitative_calculation"]
    d_lctx = a["long_context_dependency"]
    exact = a["exactness_sensitivity"]
    creat = a["open_ended_creativity"]
    scores = {
        "code_generation": d_code,
        "math_reasoning": d_math,
        "long_context": d_lctx * (1.0 - max(d_code, d_math)) * exact,
        "general_chat_summarization": max(creat, 1.0 - exact),
        "short_factual_qa": exact * (1.0 - max(d_code, d_math, d_lctx)),
    }
    return max(scores.items(), key=lambda kv: kv[1])[0]


def zs_nv_uncal(r: dict) -> str:
    if r["model_free"]["n_chars"] >= 8000.0:
        return "long_context"
    tp = r["nvidia_task_probs"]
    comp = r["nvidia_complexity"]
    p_code = tp.get("Code Generation", 0.0)
    p_qa_raw = sum(tp.get(k, 0.0) for k in ["Open QA", "Closed QA", "Classification", "Extraction"])
    p_chat = sum(
        tp.get(k, 0.0)
        for k in ["Summarization", "Chatbot", "Text Generation", "Rewrite", "Brainstorming", "Other", "Unknown"]
    )
    rr = max(0.0, min(1.0, comp["reasoning"]))
    scores = {
        "short_factual_qa": p_qa_raw * (1.0 - rr),
        "math_reasoning": p_qa_raw * rr,
        "code_generation": p_code,
        "long_context": 0.0,
        "general_chat_summarization": p_chat,
    }
    return max(scores.items(), key=lambda kv: kv[1])[0]


def main() -> None:
    fs.use_style()
    data = json.loads((OUT_DIR / "results.json").read_text())
    rows = [json.loads(l) for l in (OUT_DIR / "predictions.jsonl").read_text().splitlines() if l.strip()]
    lat = data["latency_summary"]

    BLUE = fs.PALETTE["blue"]
    TEAL = fs.PALETTE["green"]
    AMBER = fs.PALETTE["orange"]
    CORAL = fs.PALETTE["red"]
    SLATE = fs.BASELINE

    y_true = np.array([r["true_category"] for r in rows])
    sp = np.array([r["split_group"] for r in rows])
    ds = np.array([r["subsource"] for r in rows])

    def _f1s(preds: np.ndarray) -> tuple[float, float]:
        f_all = 100.0 * f1_score(y_true, preds, labels=CATS, average="macro")
        f_b = 100.0 * f1_score(y_true[sp == "set_b_ood"], preds[sp == "set_b_ood"], labels=CATS, average="macro")
        return f_all, f_b

    p_nv_uncal = np.array([zs_nv_uncal(r) for r in rows])
    p_nv_cal = np.array([r["zs_nvidia_pred"] for r in rows])
    p_dec_noseg = np.array([zs_dec_no_hardlen_v2(r) for r in rows])
    p_dec_8k = np.array([r["zs_decider_8axis_pred"] for r in rows])
    p_fused = np.array([r["zs_fused_pred"] for r in rows])

    nv_u_all, nv_u_b = _f1s(p_nv_uncal)
    nv_c_all, nv_c_b = _f1s(p_nv_cal)
    dec_n_all, dec_n_b = _f1s(p_dec_noseg)
    dec_8_all, dec_8_b = _f1s(p_dec_8k)
    fus_all, fus_b = _f1s(p_fused)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fs.WIDE, 3.35), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # =========================================================================
    # Panel (a): Latency vs. Strictly Zero-Shot Macro-F1 (Unseen Set B OOD)
    # =========================================================================
    pts = [
        ("NV r=.50", lat["local_nvidia_mps"]["p50_ms"], nv_u_b, nv_u_all, AMBER, (-7, -6), "right"),
        ("NV r0=.22", lat["local_nvidia_mps"]["p50_ms"], nv_c_b, nv_c_all, TEAL, (-7, 4), "right"),
        ("Fused 50/50", lat["fused_parallel_wallclock"]["p50_ms"], fus_b, fus_all, SLATE, (-8, -5), "right"),
        ("Dec no-8k", lat["decider_8axis_api"]["p50_ms"], dec_n_b, dec_n_all, CORAL, (-8, -9), "right"),
        ("Dec 8A+8k", lat["decider_8axis_api"]["p50_ms"], dec_8_b, dec_8_all, BLUE, (-8, 5), "right"),
    ]

    # Pareto curve connecting NV Centered (51ms) -> Dec 8A + 8k (358ms)
    ax1.plot(
        [lat["local_nvidia_mps"]["p50_ms"], lat["decider_8axis_api"]["p50_ms"]],
        [nv_c_b, dec_8_b],
        ls="--",
        lw=1.3,
        color=BLUE,
        alpha=0.45,
        zorder=1,
    )

    for label, x, y_b, y_all, color, (dx, dy), ha in pts:
        # Plot Unseen Set B OOD as filled star, All-12 as open circle at same x
        ax1.scatter([x], [y_b], s=68, marker="*", color=color, edgecolor="white", linewidth=0.5, zorder=5)
        ax1.scatter([x], [y_all], s=26, marker="o", facecolor="white", edgecolor=color, linewidth=1.1, zorder=4)
        ax1.annotate(
            f"{label}: {y_b:.1f}%",
            xy=(x, y_b),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.1,
            ha=ha,
            color=color if color != AMBER else "#8A5A00",
            fontweight="bold" if "Pareto" in label or "Centered" in label else "normal",
        )

    # Compact legend for Star vs Circle
    ax1.scatter([], [], s=55, marker="*", color="#333333", label="Unseen Set B (5 OOD)")
    ax1.scatter([], [], s=24, marker="o", facecolor="white", edgecolor="#333333", lw=1.1, label="All 12 Datasets")
    ax1.legend(loc="lower left", frameon=True, fontsize=6.0)

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(6, 600)
    ax1.set_ylim(58, 102)
    ax1.set_xticks([51, 358])
    ax1.set_xticklabels(["51 ms\n(Local MPS)", "358 ms\n(API)"], fontsize=6.6)
    ax1.set_xlabel("Median Profiler Latency p50 (ms, log)", fontsize=7.4)
    ax1.set_ylabel("Strictly Zero-Shot Macro-F1 (%)", fontsize=7.4)
    ax1.set_title("(a) Latency vs. Zero-Shot OOD Pareto", loc="left", fontsize=7.7, pad=6)
    ax1.grid(True, which="major", alpha=0.22)

    # =========================================================================
    # Panel (b): Per-Dataset Strictly Zero-Shot Accuracy (Horizontal Grouped Bars)
    # =========================================================================
    ds_order = [
        ("dolly_15k", "Dolly-15k*"),
        ("qmsum", "QMSum*"),
        ("mbpp", "MBPP*"),
        ("hendrycks_math", "MATH*"),
        ("trivia_qa", "TriviaQA*"),
        ("cnn_dailymail", "CNN/DM"),
        ("alpaca", "Alpaca"),
        ("longbench_v2", "LongB.-v2"),
        ("humaneval", "HumanEval"),
        ("gsm8k", "GSM8K"),
        ("nq_open", "NQ-Open"),
        ("mmlu", "MMLU"),
    ]
    y_pos = np.arange(len(ds_order))
    h = 0.27

    acc_dec = [100.0 * accuracy_score(y_true[ds == d], p_dec_8k[ds == d]) for d, _ in ds_order]
    acc_fus = [100.0 * accuracy_score(y_true[ds == d], p_fused[ds == d]) for d, _ in ds_order]
    acc_nv = [100.0 * accuracy_score(y_true[ds == d], p_nv_cal[ds == d]) for d, _ in ds_order]

    ax2.barh(y_pos + h, acc_dec, height=h, color=BLUE, label="Decider 8A + 8k (94.6%)")
    ax2.barh(y_pos, acc_fus, height=h, color=SLATE, alpha=0.75, label="Fused 50/50 (93.0%)")
    ax2.barh(y_pos - h, acc_nv, height=h, color=TEAL, label="NVIDIA r0=0.22 (85.4%)")

    # Horizontal divider between Set B (Unseen OOD*, y=0..4) and Set A (Seen, y=5..11)
    ax2.axhline(4.5, ls="--", lw=1.0, color=CORAL, alpha=0.85)
    ax2.text(98.5, 4.72, "Set A: 7 Original", ha="right", va="bottom", fontsize=5.8, color="#444444", fontweight="bold")
    ax2.text(98.5, 4.25, "Set B: 5 Unseen OOD*", ha="right", va="top", fontsize=5.8, color=CORAL, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in ds_order], fontsize=6.2)
    ax2.set_xlim(0, 106)
    ax2.set_ylim(-0.7, 13.0)
    ax2.set_xlabel("Strictly Zero-Shot Accuracy (%)", fontsize=7.4)
    ax2.set_title("(b) Per-Dataset Zero-Shot Accuracy (12 Datasets)", loc="left", fontsize=7.7, pad=6)
    ax2.legend(loc="upper center", frameon=True, fontsize=5.3, ncol=2, columnspacing=0.8)
    ax2.grid(True, axis="x", alpha=0.22)

    plt.tight_layout(w_pad=1.5)
    fs.save(fig, OUT_DIR / "fig_ood_pareto_interactions")
    plt.close(fig)
    print("Saved strictly zero-shot 12-dataset figure cleanly.")


if __name__ == "__main__":
    main()
