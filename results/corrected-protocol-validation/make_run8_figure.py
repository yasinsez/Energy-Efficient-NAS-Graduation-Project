"""Generate clean, leak-free 2-panel figure for Run 8 (Corrected 18-Dataset Protocol, Frozen Set C, 3 Repeats)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import orx_figstyle as fs


def main() -> None:
    fs.use_style()
    data = json.loads((OUT_DIR / "results.json").read_text())
    zs = data["zero_shot"]
    lat = data["latency"]

    BLUE = fs.PALETTE["blue"]
    TEAL = fs.PALETTE["green"]
    AMBER = fs.PALETTE["orange"]
    CORAL = fs.PALETTE["red"]
    PURPLE = fs.PALETTE["purple"]
    SLATE = fs.BASELINE

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fs.WIDE, 3.25), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # =========================================================================
    # Panel (a): Same-Run Latency vs Fresh Held-Out Set C Macro-F1 (95% CI)
    # =========================================================================
    pts = [
        ("NV Uncal. (r=0.50)", lat["local_nvidia"]["p50_ms"], "nv_r0.50", AMBER, (8, -2), "left"),
        ("NV Centered (r0=0.22)", lat["local_nvidia"]["p50_ms"], "nv_r0.22", TEAL, (8, -2), "left"),
        ("Dec 8A + 8k (Pareto)", lat["decider_api_all_calls"]["p50_ms"], "dec8_with_8k", BLUE, (-10, 5), "right"),
        ("Dec 8A No-Len (v1)", lat["decider_api_all_calls"]["p50_ms"], "dec8_no_length", CORAL, (10, 4), "left"),
        ("Fused 50/50", lat["fused_parallel"]["p50_ms"], "fused_50_50", SLATE, (-12, -14), "right"),
        ("Dec 8A No-Len (v2)", lat["decider_api_all_calls"]["p50_ms"], "dec8_no_length_v2", PURPLE, (10, -14), "left"),
    ]

    # Pareto curve: NV Centered (48.1ms) -> Dec 8A + 8k (374.4ms)
    ax1.plot(
        [lat["local_nvidia"]["p50_ms"], lat["decider_api_all_calls"]["p50_ms"]],
        [zs["nv_r0.22"]["set_c"]["f1_repeat0"], zs["dec8_with_8k"]["set_c"]["f1_repeat0"]],
        ls="--",
        lw=1.3,
        color=BLUE,
        alpha=0.45,
        zorder=1,
    )

    for label, x, key, color, (dx, dy), ha in pts:
        # slight visual x-offset on overlapping 374.4ms points (kept faithful on label; Fused is 375.2ms)
        x_plot = x
        if key == "dec8_no_length":
            x_plot = x * 0.94
        elif key == "dec8_no_length_v2":
            x_plot = x * 1.04
        elif key == "fused_50_50":
            x_plot = lat["fused_parallel"]["p50_ms"] * 1.12

        val = zs[key]["set_c"]["f1_repeat0"]
        lo, hi = zs[key]["set_c"]["f1_repeat0_ci95"]
        ax1.errorbar(
            [x_plot],
            [val],
            yerr=[[val - lo], [hi - val]],
            fmt="o",
            ms=5.2,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=2.5,
            zorder=4,
        )
        txt_col = "#8A5A00" if color == AMBER else color
        fw = "bold" if key in ("nv_r0.22", "dec8_with_8k") else "normal"
        ax1.annotate(
            f"{label}: {val:.1f}%",
            xy=(x_plot, val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.8,
            ha=ha,
            va="center",
            color=txt_col,
            fontweight=fw,
            arrowprops=dict(arrowstyle="-", color=txt_col, lw=0.6, alpha=0.65) if x_plot > 100 else None,
        )

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(22, 3200)
    ax1.set_ylim(74, 104.5)
    ax1.set_xticks([48.1, 150, 374.4, 1500])
    ax1.set_xticklabels(["48 ms\n(Local MPS)", "150 ms", "374 ms\n(Decider API)", "1500 ms"], fontsize=6.4)
    ax1.set_xlabel("Same-Run Median Latency p50 (ms, log scale)", fontsize=7.3)
    ax1.set_ylabel("Held-Out Set C Zero-Shot Macro-F1 (%)", fontsize=7.3)
    ax1.set_title("(a) Latency vs. Blind Held-Out Set C (N=239)", loc="left", fontsize=7.6, pad=6)
    ax1.grid(True, which="major", alpha=0.22)

    # =========================================================================
    # Panel (b): Split Comparison (Set A Design, Unfiltered Set B, Frozen Set C)
    # =========================================================================
    methods = [
        ("nv_r0.50", "NV\n(r=0.50)"),
        ("nv_r0.22", "NV\n(r0=0.22)"),
        ("dec8_no_length", "Dec8\nNo-Len v1"),
        ("dec8_no_length_v2", "Dec8\nNo-Len v2"),
        ("fused_50_50", "Fused\n50/50"),
        ("dec8_with_8k", "Dec8\n+ 8k Rule"),
    ]
    splits = [
        ("set_a", "Set A (N=249, Design/Calib)", SLATE),
        ("set_b", "Set B (N=124, Unfiltered OOD)", AMBER),
        ("set_c", "Set C (N=239, Frozen Test)", BLUE),
    ]

    x = np.arange(len(methods))
    w = 0.26

    for j, (skey, slabel, scol) in enumerate(splits):
        vals = [zs[mkey][skey]["f1_repeat0"] for mkey, _ in methods]
        los = [zs[mkey][skey]["f1_repeat0_ci95"][0] for mkey, _ in methods]
        his = [zs[mkey][skey]["f1_repeat0_ci95"][1] for mkey, _ in methods]
        yerr = [np.array(vals) - np.array(los), np.array(his) - np.array(vals)]
        pos = x + (j - 1) * w
        ax2.bar(
            pos,
            vals,
            width=w,
            yerr=yerr,
            capsize=1.8,
            error_kw={"lw": 0.9, "ecolor": "#222222"},
            color=scol,
            alpha=0.90 if skey == "set_c" else 0.78,
            label=slabel,
            zorder=3,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in methods], fontsize=6.0)
    ax2.set_ylim(42, 108)
    ax2.set_ylabel("Single-Call Zero-Shot Macro-F1 (%)", fontsize=7.3)
    ax2.set_title("(b) Zero-Shot F1 Across 18 Datasets (95% Bootstrap CIs)", loc="left", fontsize=7.6, pad=6)
    ax2.legend(loc="lower left", frameon=True, fontsize=5.6, facecolor="white", framealpha=0.94)
    ax2.grid(True, axis="y", alpha=0.22)

    plt.tight_layout(w_pad=1.5)
    fs.save(fig, OUT_DIR / "fig_ood_pareto_interactions")
    plt.close(fig)
    print("Saved Run 8 Pareto & 18-dataset split comparison figure cleanly.")


if __name__ == "__main__":
    main()
