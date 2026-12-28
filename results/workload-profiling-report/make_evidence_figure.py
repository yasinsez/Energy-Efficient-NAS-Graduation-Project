"""Generate publication-grade 2-panel evidence figure from verified zero-shot Run 6 results (ZERO Ridge, ZERO Regexes)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from orx_figstyle import PALETTE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RES = json.loads((BASE / "dataset-agnostic-validation" / "results.json").read_text())


def main() -> None:
    use_style()

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.42)
    ax_a, ax_b = axes[0], axes[1]

    # ---- Panel (a): Paired-Dataset Generalization Audit: 5-Fold CV vs Leave-One-Dataset-Out vs Zero-Shot ----
    audit = RES["cv_5fold_vs_lodo_leakage_audit"]
    zs = RES["zeroshot_task_classification"]

    labels_a = [
        "Model-Free (6d CV)",
        "Exact Sys (4d CV)",
        "Sys+NV (23d CV)",
        "Sys+Dec (17d CV)",
        "Local NV (Zero-Shot)",
        "Decider (Zero-Shot)",
    ]
    bar_in_sample = [
        audit["model_free_geometry_6d"]["cv_5fold_paired4_acc"] * 100.0,
        audit["exact_tokenizer_sys_4d"]["cv_5fold_paired4_acc"] * 100.0,
        audit["sys_plus_nvidia_23d"]["cv_5fold_paired4_acc"] * 100.0,
        audit["sys_plus_decider_17d"]["cv_5fold_paired4_acc"] * 100.0,
        zs["nvidia_deberta_centered_r22"]["raw_dataset_acc"] * 100.0,
        zs["decider_5class_4k_head_tail"]["raw_dataset_acc"] * 100.0,
    ]
    bar_unseen_ds = [
        audit["model_free_geometry_6d"]["lodo_paired4_acc"] * 100.0,
        audit["exact_tokenizer_sys_4d"]["lodo_paired4_acc"] * 100.0,
        audit["sys_plus_nvidia_23d"]["lodo_paired4_acc"] * 100.0,
        audit["sys_plus_decider_17d"]["lodo_paired4_acc"] * 100.0,
        zs["nvidia_deberta_centered_r22"]["semantic_content_acc"] * 100.0,
        zs["decider_5class_4k_head_tail"]["semantic_content_acc"] * 100.0,
    ]

    y = np.arange(len(labels_a))
    h = 0.34
    r1 = ax_a.barh(
        y + h / 2,
        bar_in_sample,
        height=h,
        color=PALETTE["blue"],
        edgecolor="black",
        linewidth=0.4,
        label="5-Fold CV / Raw ZS",
    )
    r2 = ax_a.barh(
        y - h / 2,
        bar_unseen_ds,
        height=h,
        color=PALETTE["orange"],
        edgecolor="black",
        linewidth=0.4,
        label="Held-Out LODO / Sem. ZS",
    )
    ax_a.axhline(3.5, color="#555555", linestyle="--", linewidth=0.75)
    ax_a.set_yticks(y, labels_a, fontsize=5.8)
    ax_a.set_xlim(0, 118)
    ax_a.set_ylim(-0.6, len(labels_a) + 0.35)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Classification Accuracy (%) — Single Seed (N=250)")
    ax_a.grid(axis="x")
    ax_a.grid(axis="y", visible=False)
    ax_a.tick_params(axis="y", length=0)

    for bars in (r1, r2):
        for bar in bars:
            w_val = bar.get_width()
            ax_a.text(
                w_val + 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w_val:.1f}%",
                va="center",
                ha="left",
                fontsize=5.1,
            )

    ax_a.legend(
        loc="upper left",
        ncol=2,
        fontsize=5.1,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        handlelength=0.9,
        columnspacing=0.6,
        borderpad=0.25,
    )

    # ---- Panel (b): Per-Dataset Zero-Shot Within-Dataset Length Rank Correlation (Spearman rho) ----
    ds_order = [
        ("mmlu", "MMLU"),
        ("alpaca", "Alpaca"),
        ("cnn_dailymail", "CNN/DM"),
        ("gsm8k", "GSM8K"),
        ("nq_open", "NQ-Open"),
        ("humaneval", "HumEval"),
        ("longbench_v2", "LongB."),
    ]
    rhos_arith = [RES["per_subsource"][k]["zs_spearman_arith"] for k, _ in ds_order]
    mults = [RES["per_subsource"][k]["verbosity_multiplier_vs_zs_arith"] for k, _ in ds_order]

    x = np.arange(len(ds_order))
    bars_b = ax_b.bar(
        x,
        rhos_arith,
        width=0.54,
        color=PALETTE["green"],
        edgecolor="black",
        linewidth=0.45,
        label="Within-Dataset Zero-Shot ρ",
    )
    mean_rho = RES["zeroshot_length_evaluation"]["decider_9bin_zeroshot_arith"]["mean_within_dataset_spearman"]
    ax_b.axhline(mean_rho, color=PALETTE["blue"], linestyle="--", linewidth=0.9, label=f"Mean Within-DS ρ = +{mean_rho:.2f}")

    for bar, rho_v, m_v in zip(bars_b, rhos_arith, mults):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            rho_v + 0.025,
            f"+{rho_v:.2f}\n({m_v:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=5.1,
        )

    ax_b.set_xticks(x, [lbl for _, lbl in ds_order], fontsize=5.5)
    ax_b.set_ylim(0.0, 1.26)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_ylabel("Zero-Shot Length Spearman ρ (No Ridge)")
    ax_b.tick_params(axis="x", length=0)
    ax_b.grid(axis="y")
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(
        loc="upper right",
        fontsize=5.2,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.25,
    )

    panel_labels([ax_a, ax_b])
    save(fig, str(HERE / "fig_evidence"))


if __name__ == "__main__":
    main()
