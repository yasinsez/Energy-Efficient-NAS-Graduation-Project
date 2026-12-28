"""Generate publication-grade 2-panel diagnostic figure from verified zero-shot Run 6 results (ZERO Ridge, ZERO Regexes)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from orx_figstyle import PALETTE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RES = json.loads((BASE / "dataset-agnostic-validation" / "results.json").read_text())
PRED_PATH = BASE / "dataset-agnostic-validation" / "predictions.jsonl"


def main() -> None:
    use_style()

    rows = [json.loads(line) for line in PRED_PATH.read_text().splitlines() if line.strip()]
    zlib_ratio = np.array([float(r["model_free_window"]["zlib_compression_ratio"]) for r in rows])
    utr_qwen = np.array([float(r["multi_tokenizer"]["qwen3_152k"]["unique_token_ratio"]) for r in rows])
    utr_llama = np.array([float(r["multi_tokenizer"]["llama_32k"]["unique_token_ratio"]) for r in rows])

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.40)
    ax_a, ax_b = axes[0], axes[1]

    # ---- Panel (a): Model-Free Zlib Information Density vs Multi-Tokenizer Lexical Diversity (Qwen3-152k & Llama-32k) ----
    ax_a.scatter(
        zlib_ratio,
        utr_qwen,
        s=13,
        marker="o",
        color=PALETTE["blue"],
        alpha=0.65,
        edgecolors="white",
        linewidths=0.25,
        zorder=4,
        label="Qwen3-152k BPE (ρ=+0.94)",
    )
    ax_a.scatter(
        zlib_ratio,
        utr_llama,
        s=11,
        marker="^",
        color=PALETTE["orange"],
        alpha=0.50,
        edgecolors="none",
        zorder=3,
        label="Llama-32k SentencePiece (ρ=+0.93)",
    )

    ax_a.set_xlim(0.10, 1.25)
    ax_a.set_ylim(0.05, 1.08)
    ax_a.set_xlabel("Model-Free Zlib Compression Ratio (Compressed / Raw Bytes)")
    ax_a.set_ylabel("Tokenizer Unique Token Ratio (|V| / N)")
    ax_a.grid(True, which="major", alpha=0.35)
    ax_a.legend(
        loc="lower right",
        fontsize=5.5,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        handletextpad=0.3,
        borderpad=0.3,
    )
    ax_a.text(
        0.14,
        0.97,
        "Cross-Tokenizer log10(L_in):\nQwen3 vs Llama ρ = +0.998\nQwen3 vs GPT-2 ρ = +0.993",
        ha="left",
        va="top",
        fontsize=5.2,
        color="#222222",
        bbox=dict(facecolor="white", alpha=0.90, edgecolor="#CCCCCC", linewidth=0.4, pad=2.0),
        zorder=5,
    )

    # ---- Panel (b): Per-Dataset Model- & Dataset-Agnostic Continuous Fingerprints (Mean %) ----
    ds_order = [
        ("gsm8k", "GSM8K"),
        ("humaneval", "HumanEval"),
        ("mmlu", "MMLU"),
        ("longbench_v2", "LongBench-v2"),
        ("nq_open", "NQ-Open"),
        ("alpaca", "Alpaca"),
        ("cnn_dailymail", "CNN/DailyMail"),
    ]
    axis_keys = [
        ("mean_modelfree_zlib_ratio", "Zlib Dens."),
        ("mean_exactness", "Dec. Exact"),
        ("mean_reasoning", "Dec. Reas."),
        ("mean_long_ctx", "Dec. LCtx"),
        ("mean_nvidia_code_prob", "NV Code"),
        ("mean_nvidia_reasoning", "NV Reas."),
    ]
    mat = np.zeros((len(ds_order), len(axis_keys)), dtype=float)
    for i, (ds_key, _) in enumerate(ds_order):
        ps = RES["per_subsource"][ds_key]
        for j, (ak, _) in enumerate(axis_keys):
            mat[i, j] = min(100.0, ps[ak] * 100.0)

    ax_b.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    ax_b.set_xticks(np.arange(len(axis_keys)), [lbl for _, lbl in axis_keys], fontsize=5.5)
    ax_b.set_yticks(np.arange(len(ds_order)), [lbl for _, lbl in ds_order], fontsize=6.2)
    ax_b.tick_params(length=0)
    ax_b.grid(False)
    for spine in ax_b.spines.values():
        spine.set_visible(True)
        spine.set_color("#CCCCCC")
        spine.set_linewidth(0.6)

    ax_b.set_xticks(np.arange(-0.5, len(axis_keys), 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(ds_order), 1), minor=True)
    ax_b.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax_b.tick_params(which="minor", bottom=False, left=False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val >= 55.0 else "#1A1A1A"
            weight = "bold" if val >= 85.0 or (j == 0 and val <= 30.0) else "normal"
            ax_b.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontsize=5.5, fontweight=weight)

    ax_b.set_xlabel("Model-Free + Zero-Shot Semantic Features (Mean %)")

    panel_labels([ax_a, ax_b])
    save(fig, str(HERE / "fig_diagnostics"))


if __name__ == "__main__":
    main()
