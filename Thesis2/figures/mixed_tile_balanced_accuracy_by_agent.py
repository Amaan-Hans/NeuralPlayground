"""With-decoy (mixed floor tile) loop categorization: balanced (equal-weight
Landmark/Control/Reward/Filler) accuracy per agent, pre vs post shift.

Excludes noshuffle conditions except baseline_noshuffle (kept as the
no-rotation reference point), per user request: rm_noshuffle,
baseline_lc_noshuffle, rm_lc_noshuffle dropped.

Source data: user-pasted "Loop categorization accuracy — WITH DECOY (mixed
floor tile), pre/post" table.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\mixed_tile_balanced_accuracy_by_agent.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\mixed_tile_balanced_accuracy_by_agent.png"

CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc", "baseline_noshuffle"]
LABELS = {
    "baseline": "baseline",
    "rm": "rm",
    "baseline_lc": "baseline_lc",
    "rm_lc": "rm_lc",
    "baseline_noshuffle": "baseline_\nnoshuffle",
}

# {condition: {"pre": [landmark, control, reward, filler], "post": [...]}}
WITH_DECOY = {
    "baseline":              {"pre": [0.730, 0.853, 0.730, 0.782], "post": [0.657, 0.849, 0.629, 0.738]},
    "rm":                     {"pre": [0.821, 0.924, 0.895, 0.872], "post": [0.814, 0.928, 0.909, 0.862]},
    "baseline_lc":            {"pre": [0.982, 0.975, 0.988, 0.995], "post": [0.975, 0.984, 0.962, 0.987]},
    "rm_lc":                  {"pre": [0.995, 0.991, 0.993, 0.995], "post": [0.988, 0.997, 0.989, 0.991]},
    "baseline_noshuffle":     {"pre": [0.917, 0.915, 0.889, 0.937], "post": [0.896, 0.870, 0.806, 0.893]},
}

pre_vals = np.array([np.mean(WITH_DECOY[c]["pre"]) for c in CONDITIONS])
post_vals = np.array([np.mean(WITH_DECOY[c]["post"]) for c in CONDITIONS])

print("Mixed floor tile (WITH DECOY) balanced accuracy by agent:")
for c, pre, post in zip(CONDITIONS, pre_vals, post_vals):
    print(f"  {c:22s} pre={pre:.4f}  post={post:.4f}  delta={post - pre:+.4f}")

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - pre-shift
ORANGE = "#f47230"  # slot 2 - post-shift
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x = np.arange(len(CONDITIONS))
width = 0.34

bars1 = ax.bar(x - width / 2 - 0.02, pre_vals, width,
                color=BLUE, label="Pre-shift", zorder=3)
bars2 = ax.bar(x + width / 2 + 0.02, post_vals, width,
                color=ORANGE, label="Post-shift", zorder=3)

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=10, color=INK, zorder=4)

ax.set_ylim(0, 1.18)
ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in CONDITIONS], fontsize=11, color=INK)
ax.set_ylabel("Balanced loop categorization accuracy", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=10.5)

fig.suptitle("Mixed-Tile Floor Layout: Balanced Loop Categorization Accuracy by Agent",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.78, bottom=0.10, left=0.08, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
