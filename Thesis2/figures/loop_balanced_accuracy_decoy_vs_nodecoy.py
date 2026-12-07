"""Loop categorization: balanced (equal-weight across Landmark/Control/Reward/
Filler) accuracy, pre vs post shift, no-decoy vs decoy-tiled floor layout.

Source data: user-pasted "Loop categorization accuracy" tables, 8 conditions
(baseline/rm/baseline_lc/rm_lc x shuffle/noshuffle), explicitly headed by the
user as "NO DECOY" and "WITH DECOY" pre/post categorization accuracy
(Landmark, Control, Reward, Filler columns, 10/10/10/15 states respectively).
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\loop_balanced_accuracy_single_vs_mixed_tile.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\loop_balanced_accuracy_single_vs_mixed_tile.png"

CONDITIONS = [
    "baseline", "rm", "baseline_lc", "rm_lc",
    "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle",
]

# {condition: {"pre": [landmark, control, reward, filler], "post": [...]}}
NO_DECOY = {
    "baseline":              {"pre": [0.378, 0.305, 0.252, 0.593], "post": [0.318, 0.337, 0.205, 0.576]},
    "rm":                     {"pre": [0.612, 0.176, 0.565, 0.490], "post": [0.548, 0.278, 0.560, 0.472]},
    "baseline_lc":            {"pre": [0.493, 0.268, 0.171, 0.544], "post": [0.324, 0.159, 0.017, 0.730]},
    "rm_lc":                  {"pre": [0.623, 0.229, 0.467, 0.498], "post": [0.647, 0.300, 0.532, 0.306]},
    "baseline_noshuffle":     {"pre": [0.486, 0.681, 0.736, 0.593], "post": [0.387, 0.356, 0.513, 0.703]},
    "rm_noshuffle":           {"pre": [0.621, 0.543, 0.677, 0.655], "post": [0.430, 0.469, 0.537, 0.647]},
    "baseline_lc_noshuffle":  {"pre": [0.492, 0.659, 0.648, 0.460], "post": [0.485, 0.581, 0.446, 0.530]},
    "rm_lc_noshuffle":        {"pre": [0.720, 0.568, 0.917, 0.677], "post": [0.584, 0.587, 0.766, 0.527]},
}
WITH_DECOY = {
    "baseline":              {"pre": [0.730, 0.853, 0.730, 0.782], "post": [0.657, 0.849, 0.629, 0.738]},
    "rm":                     {"pre": [0.821, 0.924, 0.895, 0.872], "post": [0.814, 0.928, 0.909, 0.862]},
    "baseline_lc":            {"pre": [0.982, 0.975, 0.988, 0.995], "post": [0.975, 0.984, 0.962, 0.987]},
    "rm_lc":                  {"pre": [0.995, 0.991, 0.993, 0.995], "post": [0.988, 0.997, 0.989, 0.991]},
    "baseline_noshuffle":     {"pre": [0.917, 0.915, 0.889, 0.937], "post": [0.896, 0.870, 0.806, 0.893]},
    "rm_noshuffle":           {"pre": [0.532, 0.493, 0.289, 0.681], "post": [0.565, 0.519, 0.325, 0.634]},
    "baseline_lc_noshuffle":  {"pre": [0.812, 0.774, 0.744, 0.835], "post": [0.741, 0.736, 0.623, 0.839]},
    "rm_lc_noshuffle":        {"pre": [0.637, 0.660, 0.665, 0.881], "post": [0.686, 0.685, 0.635, 0.841]},
}


def balanced_per_condition(table, half):
    return np.array([np.mean(table[c][half]) for c in CONDITIONS])


no_decoy_pre = balanced_per_condition(NO_DECOY, "pre")
no_decoy_post = balanced_per_condition(NO_DECOY, "post")
decoy_pre = balanced_per_condition(WITH_DECOY, "pre")
decoy_post = balanced_per_condition(WITH_DECOY, "post")

means = {
    "Single floor tile": [no_decoy_pre.mean(), no_decoy_post.mean()],
    "Mixed floor tile": [decoy_pre.mean(), decoy_post.mean()],
}
sds = {
    "Single floor tile": [no_decoy_pre.std(), no_decoy_post.std()],
    "Mixed floor tile": [decoy_pre.std(), decoy_post.std()],
}

print("Balanced accuracy (mean +/- SD across 8 conditions):")
for label in ("Single floor tile", "Mixed floor tile"):
    pre_m, post_m = means[label]
    pre_sd, post_sd = sds[label]
    print(f"  {label:12s} pre={pre_m:.4f} (sd={pre_sd:.4f})  post={post_m:.4f} (sd={post_sd:.4f})  "
          f"delta={post_m - pre_m:+.4f}")

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - single floor tile
ORANGE = "#f47230"  # slot 2 - mixed floor tile
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(8, 6.2), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

labels = ["Pre-shift", "Post-shift"]
x = np.array([0, 1])

single_vals = means["Single floor tile"]
mixed_vals = means["Mixed floor tile"]
single_sds = sds["Single floor tile"]
mixed_sds = sds["Mixed floor tile"]

ax.plot(x, single_vals, color=BLUE, linewidth=2.5, marker="o", markersize=9,
        label="Single floor tile", zorder=3)
ax.plot(x, mixed_vals, color=ORANGE, linewidth=2.5, marker="o", markersize=9,
        label="Mixed floor tile", zorder=3)

ax.errorbar(x, single_vals, yerr=single_sds, color=BLUE, linewidth=0, elinewidth=1,
            capsize=3, ecolor=INK_SECONDARY, zorder=2, alpha=0.6)
ax.errorbar(x, mixed_vals, yerr=mixed_sds, color=ORANGE, linewidth=0, elinewidth=1,
            capsize=3, ecolor=INK_SECONDARY, zorder=2, alpha=0.6)

for xi, v in zip(x, single_vals):
    ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 14),
                ha="center", fontsize=11, color=INK, zorder=4)
for xi, v in zip(x, mixed_vals):
    ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, -20),
                ha="center", fontsize=11, color=INK, zorder=4)

ax.set_xlim(-0.3, 1.3)
ax.set_ylim(0, 1.05)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12, color=INK)
ax.set_ylabel("Balanced loop categorization accuracy", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10.5)

fig.suptitle("Loop Categorization Accuracy, Pre vs Post Shift: Single- vs Mixed-Tile Floor Layout",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.84, bottom=0.10, left=0.10, right=0.96)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
