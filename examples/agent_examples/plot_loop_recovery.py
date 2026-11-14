"""Plot for run_loop_recovery_test.py's summary: landmark-prediction accuracy
immediately before vs. immediately after the mid-walk landmark/reward shift,
baseline vs. reward-modulated, for the 2 shuffling-enabled pairs (no-LC,
LC-gated) x 2 tile types. Answers "does value help the agent reorient after
the shift" directly as a slope: a flatter (or upward) RM line next to a
steeper baseline drop is the recovery signal.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(AGENT_EXAMPLES_DIR, "loop_recovery_results", "summary_pre5_post5.csv")
OUT_PATH = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\loop_recovery_landmark_accuracy.png"

TILE_ORDER = ["single_tile", "mixed_tile"]
TILE_DISPLAY = {"single_tile": "Single floor tile", "mixed_tile": "Mixed tile"}
PAIRS = [
    ("baseline", "rm", "Shuffling"),
    ("baseline_lc", "rm_lc", "Shuffling + LC Gating"),
]

COLOR_BASELINE = "#0072B2"
COLOR_RM = "#D55E00"


def main():
    df = pd.read_csv(SUMMARY)

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8), dpi=150, sharey=True)

    for row, tile_type in enumerate(TILE_ORDER):
        for col, (bl_cond, rm_cond, pair_title) in enumerate(PAIRS):
            ax = axes[row, col]
            x = [0, 1]

            series_means = {}
            for cond, color, label in [
                (bl_cond, COLOR_BASELINE, "Baseline"),
                (rm_cond, COLOR_RM, "Reward-modulated"),
            ]:
                sub = df[(df.tile_type == tile_type) & (df.condition == cond)]
                pre_vals = sub["pre_acc_landmark"].to_numpy()
                post_vals = sub["post_acc_landmark"].to_numpy()
                means = [pre_vals.mean(), post_vals.mean()]
                series_means[cond] = (means, color)
                ax.plot(x, means, marker="o", markersize=7.5, linewidth=2.3,
                         color=color, label=label, zorder=3)

            # Decide each point's label side from the two series' relative
            # order at that x (not a fixed per-series offset) - otherwise a
            # series that's lower at one x but higher at the other gets its
            # label on the wrong side of the line.
            label_dx = [-14, 14]
            label_ha = ["right", "left"]
            (bl_means, bl_color) = series_means[bl_cond]
            (rm_means, rm_color) = series_means[rm_cond]
            for xi, bl_m, rm_m, dx, ha in zip(x, bl_means, rm_means, label_dx, label_ha):
                bl_dy, rm_dy = (10, -20) if bl_m >= rm_m else (-20, 10)
                for m, color, dy in [(bl_m, bl_color, bl_dy), (rm_m, rm_color, rm_dy)]:
                    ax.annotate(f"{m:.2f}", (xi, m), textcoords="offset points",
                                xytext=(dx, dy), ha=ha, fontsize=9.5,
                                color=color, fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

            ax.axvline(0.5, color="#999999", linestyle="--", linewidth=1, alpha=0.6, zorder=1)
            ax.set_xticks(x)
            ax.set_xticklabels(["Pre-shift\n(episodes 5-9)", "Post-shift\n(episodes 10-14)"], fontsize=10)
            ax.set_xlim(-0.35, 1.35)
            ax.set_ylim(0, 1.08)
            if row == 0:
                ax.set_title(pair_title, fontsize=12.5, fontweight="bold", pad=10)
            if col == 0:
                ax.set_ylabel(TILE_DISPLAY[tile_type] + "\nLandmark decoding accuracy", fontsize=10.5, fontweight="bold")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, fontsize=10.5, frameon=False)

    fig.suptitle("Landmark decoding accuracy before and after a mid-walk landmark/reward shift",
                 fontsize=14.5, fontweight="bold", y=1.03)
    fig.text(0.5, 0.985, "Scripted square-loop probe, frozen weights; mean across 5 seeds",
              ha="center", fontsize=10, color="#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.9])
    tmp_path = OUT_PATH + "_tmp.png"
    plt.savefig(tmp_path, bbox_inches="tight")
    os.replace(tmp_path, OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
