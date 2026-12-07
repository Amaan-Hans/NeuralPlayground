"""Value-lesion causal ablation: zero-shot (episode 2501) reward-category
accuracy, value-intact vs value-lesioned (TEM_DISABLE_VALUE=1 at inference,
weights/LC gate otherwise untouched).

Source: user-provided table, "Value-lesion (causal ablation)" write-up.
95% CI error bars taken directly from the table (n=160 per bar, pooled
across 5 seeds x 32 probe episodes).
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\value_lesion_causal_ablation.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\value_lesion_causal_ablation.png"

LABELS = ["baseline", "rm\n(value-intact)", "rm\n+ lesioned", "baseline_lc",
          "rm_lc\n+ lesioned", "rm_lc\n(value-intact)"]
VALUES = np.array([0.000, 0.000, 0.013, 0.050, 0.000, 0.213])
CI_LOW = np.array([0.000, 0.000, 0.003, 0.026, 0.000, 0.156])
CI_HIGH = np.array([0.023, 0.023, 0.044, 0.096, 0.023, 0.282])
IS_LESIONED = [False, False, True, False, True, False]

err_low = VALUES - CI_LOW
err_high = CI_HIGH - VALUES

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - normal (value-intact)
ORANGE = "#f47230"  # slot 2 - value lesioned
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(9.8, 6.2), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x = np.arange(len(LABELS))
colors = [ORANGE if l else BLUE for l in IS_LESIONED]

bars = ax.bar(x, VALUES, width=0.6, color=colors, zorder=3,
               yerr=[err_low, err_high], capsize=4,
               error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1.2})

for b, v in zip(bars, VALUES):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.035, f"{v:.3f}",
             ha="center", va="bottom", fontsize=11, color=INK, zorder=4)

ax.set_ylim(0, 0.34)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=10.5, color=INK)
ax.set_ylabel("Zero-shot reward-category accuracy (episode 2501)", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor=BLUE, label="Normal (value-intact)"),
    Patch(facecolor=ORANGE, label="Value signal lesioned (TEM_DISABLE_VALUE=1)"),
]
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.16),
          ncol=2, frameon=False, fontsize=9.5)

fig.suptitle("Zero-Shot Reward-Category Accuracy: Value-Intact vs Value-Lesioned",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.80, bottom=0.11, left=0.09, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
