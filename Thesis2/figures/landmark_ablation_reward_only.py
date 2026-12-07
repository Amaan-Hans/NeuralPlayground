"""Landmark-ablation follow-up: zero-shot (episode 2501) reward-category
accuracy across the three campaigns (both landmarks present / far landmark
removed / near landmark removed), for all 4 conditions.

The rm bar in "far landmark removed" is flagged by the user's own notes as
outlier-driven (seed 7 = 0.906, other four seeds ~0) and not a robust
effect - drawn with a hatch pattern and asterisk rather than a solid fill.

Source: user-provided "Zero-shot pooled accuracy — direct comparison across
landmark-ablation campaigns" table, reward-only summary.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\landmark_ablation_reward_only.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\landmark_ablation_reward_only.png"

CAMPAIGNS = ["Both landmarks\n(original)", "Far landmark\nremoved", "Near landmark\nremoved"]
CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc"]

# {campaign: {condition: value}}
DATA = {
    "Both landmarks\n(original)": {"baseline": 0.060, "rm": 0.006, "baseline_lc": 0.044, "rm_lc": 0.246},
    "Far landmark\nremoved":       {"baseline": 0.052, "rm": 0.194, "baseline_lc": 0.033, "rm_lc": 0.000},
    "Near landmark\nremoved":      {"baseline": 0.021, "rm": 0.033, "baseline_lc": 0.000, "rm_lc": 0.000},
}
UNRELIABLE = {("Far landmark\nremoved", "rm")}  # outlier-seed-driven, flagged not robust

COLORS = {
    "baseline": "#257de0",     # slot 1 blue
    "rm": "#f47230",           # slot 2 orange
    "baseline_lc": "#008a17",  # slot 6 green
    "rm_lc": "#ec4647",        # slot 8 red
}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

n_cond = len(CONDITIONS)
group_x = np.arange(len(CAMPAIGNS))
width = 0.19

for i, cond in enumerate(CONDITIONS):
    offsets = (i - (n_cond - 1) / 2) * (width + 0.02)
    vals = [DATA[camp][cond] for camp in CAMPAIGNS]
    xs = group_x + offsets
    hatches = ["//" if (camp, cond) in UNRELIABLE else None for camp in CAMPAIGNS]
    for xi, v, camp, h in zip(xs, vals, CAMPAIGNS, hatches):
        bar = ax.bar(xi, v, width, color=COLORS[cond], zorder=3,
                      hatch=h, edgecolor="white" if h else COLORS[cond],
                      linewidth=0.8 if h else 0)
        label = f"{v:.3f}" + ("*" if h else "")
        ax.text(xi, v + 0.008, label, ha="center", va="bottom", fontsize=9, color=INK, zorder=4)

ax.set_ylim(0, 0.30)
ax.set_xticks(group_x)
ax.set_xticklabels(CAMPAIGNS, fontsize=11.5, color=INK)
ax.set_ylabel("Zero-shot reward-category accuracy (episode 2501)", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

legend_handles = [Patch(facecolor=COLORS[c], label=c) for c in CONDITIONS]
legend_handles.append(Patch(facecolor="white", edgecolor=INK_SECONDARY, hatch="//",
                             label="*not robust (single-seed outlier)"))
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.14),
          ncol=5, frameon=False, fontsize=9)

fig.suptitle("Zero-Shot Reward-Category Accuracy Across Landmark-Ablation Campaigns",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.80, bottom=0.10, left=0.08, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
