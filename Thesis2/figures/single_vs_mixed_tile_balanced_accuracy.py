"""Single-tile vs mixed-tile floor layout: raw ('overall') x_gt accuracy is
dominated by the Filler category (25 of 45 states, vs 10 Landmark + 10
Control), so it makes single-tile layouts look better than they are. This
plots per-category accuracy AND a balanced (equal-weight-per-category)
summary, which reverses the headline direction: single-tile layouts
actually depress the two task-relevant categories (Landmark, Control)
substantially, and the balanced average drops accordingly.

Source data: 8 conditions pasted by the user (baseline/rm/baseline_lc/rm_lc
x shuffle/noshuffle), single floor tile vs mixed floor tile random-walk
x_gt accuracy tables. Category state counts per the user: Filler=25,
Landmark=10, Control=10 (of 45 total object/state slots).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\single_vs_mixed_tile_balanced_accuracy.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\single_vs_mixed_tile_balanced_accuracy.png"

CONDITIONS = [
    "baseline", "rm", "baseline_lc", "rm_lc",
    "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle",
]

# [landmark, control, filler] per condition
SINGLE_TILE = {
    "baseline":              [0.435, 0.406, 0.963],
    "rm":                     [0.405, 0.385, 0.952],
    "baseline_lc":            [0.380, 0.363, 0.961],
    "rm_lc":                  [0.426, 0.388, 0.965],
    "baseline_noshuffle":     [0.413, 0.421, 0.952],
    "rm_noshuffle":           [0.452, 0.445, 0.943],
    "baseline_lc_noshuffle":  [0.427, 0.434, 0.941],
    "rm_lc_noshuffle":        [0.448, 0.453, 0.941],
}
MIXED_TILE = {
    "baseline":              [0.733, 0.627, 0.725],
    "rm":                     [0.746, 0.648, 0.742],
    "baseline_lc":            [0.847, 0.722, 0.832],
    "rm_lc":                  [0.895, 0.741, 0.862],
    "baseline_noshuffle":     [0.802, 0.796, 0.805],
    "rm_noshuffle":           [0.408, 0.403, 0.452],
    "baseline_lc_noshuffle":  [0.682, 0.677, 0.695],
    "rm_lc_noshuffle":        [0.501, 0.489, 0.523],
}

single_arr = np.array([SINGLE_TILE[c] for c in CONDITIONS])  # (8, 3)
mixed_arr = np.array([MIXED_TILE[c] for c in CONDITIONS])

cat_names = ["Landmark", "Control", "Filler"]
single_cat_mean = single_arr.mean(axis=0)   # per-category mean across 8 conditions
mixed_cat_mean = mixed_arr.mean(axis=0)
single_cat_sd = single_arr.std(axis=0)
mixed_cat_sd = mixed_arr.std(axis=0)

single_balanced_per_cond = single_arr.mean(axis=1)  # equal-weight mean of 3 categories, per condition
mixed_balanced_per_cond = mixed_arr.mean(axis=1)
single_balanced_mean, single_balanced_sd = single_balanced_per_cond.mean(), single_balanced_per_cond.std()
mixed_balanced_mean, mixed_balanced_sd = mixed_balanced_per_cond.mean(), mixed_balanced_per_cond.std()

labels = cat_names + ["Balanced\n(equal-weight)"]
single_vals = list(single_cat_mean) + [single_balanced_mean]
mixed_vals = list(mixed_cat_mean) + [mixed_balanced_mean]
single_sds = list(single_cat_sd) + [single_balanced_sd]
mixed_sds = list(mixed_cat_sd) + [mixed_balanced_sd]

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - single tile
ORANGE = "#f47230"  # slot 2 - mixed tile
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x = np.arange(len(labels))
width = 0.34

bars1 = ax.bar(x - width / 2 - 0.02, single_vals, width, yerr=single_sds, capsize=3,
                color=BLUE, label="Single floor tile", zorder=3,
                error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1})
bars2 = ax.bar(x + width / 2 + 0.02, mixed_vals, width, yerr=mixed_sds, capsize=3,
                color=ORANGE, label="Mixed floor tile", zorder=3,
                error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1})

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=9.5, color=INK, zorder=4)

# vertical divider setting the "Balanced" summary apart from the per-category bars
ax.axvline(x=2.5, color=GRID, linewidth=1, zorder=1)

ax.set_ylim(0, 1.08)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11, color=INK)
ax.set_ylabel("x_gt prediction accuracy", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10.5)

fig.suptitle("x_gt Prediction Accuracy by Category: Single- vs Mixed-Tile Floor Layout",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.82, bottom=0.10, left=0.08, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
print()
print("Category means (single / mixed):")
for name, s, m in zip(cat_names, single_cat_mean, mixed_cat_mean):
    print(f"  {name:10s} single={s:.4f}  mixed={m:.4f}  delta={m-s:+.4f}")
print(f"  {'Balanced':10s} single={single_balanced_mean:.4f}  mixed={mixed_balanced_mean:.4f}  delta={mixed_balanced_mean-single_balanced_mean:+.4f}")
