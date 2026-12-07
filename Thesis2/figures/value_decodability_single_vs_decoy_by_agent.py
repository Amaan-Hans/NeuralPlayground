"""has_value classifier: predicted positive-value rate per agent, comparing
the original (single blank/varied filler) random-walk trajectories against
the decoy-tiled (scattered decoy objects) ones.

For rm*/rm_lc* conditions this rate is a TRUE-positive rate (these
landmarks genuinely carry injected TD value - higher is good, it means the
signal is cleanly decodable). For baseline*/baseline_lc* conditions it is a
FALSE-positive rate (these landmarks never carry value at all - lower is
good; a high rate means the classifier is confounded by something other
than real value).

Same 5-agent subset used elsewhere in this thesis (noshuffle dropped except
baseline_noshuffle): baseline, rm, baseline_lc, rm_lc, baseline_noshuffle.

Source data: user-pasted "Value decodability, random walk, single blank
tile" / "... scattered decoy objects" tables; matches
Useful_info/experiment_changes.md's bl_real/rm_real has_value-classifier
entries.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\value_decodability_single_vs_decoy_by_agent.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\value_decodability_single_vs_decoy_by_agent.png"

CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc", "baseline_noshuffle"]
LABELS = {
    "baseline": "baseline",
    "rm": "rm",
    "baseline_lc": "baseline_lc",
    "rm_lc": "rm_lc",
    "baseline_noshuffle": "baseline_\nnoshuffle",
}

ORIGINAL = {
    "baseline": 0.394, "rm": 0.773, "baseline_lc": 0.044, "rm_lc": 0.792,
    "baseline_noshuffle": 0.244,
}
DECOY = {
    "baseline": 0.913, "rm": 0.935, "baseline_lc": 0.781, "rm_lc": 0.935,
    "baseline_noshuffle": 0.600,
}

orig_vals = np.array([ORIGINAL[c] for c in CONDITIONS])
decoy_vals = np.array([DECOY[c] for c in CONDITIONS])

print("Predicted has_value=1 rate, original vs decoy-tiled:")
for c, o, d in zip(CONDITIONS, orig_vals, decoy_vals):
    print(f"  {c:22s} original={o:.3f}  decoy={d:.3f}  delta={d - o:+.3f}")

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - original (single blank tile)
ORANGE = "#f47230"  # slot 2 - decoy-tiled (scattered decoy objects)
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

bars1 = ax.bar(x - width / 2 - 0.02, orig_vals, width,
                color=BLUE, label="Original (single blank tile)", zorder=3)
bars2 = ax.bar(x + width / 2 + 0.02, decoy_vals, width,
                color=ORANGE, label="With decoy (scattered decoy objects)", zorder=3)

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=10, color=INK, zorder=4)

ax.set_ylim(0, 1.18)
ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in CONDITIONS], fontsize=11, color=INK)
ax.set_ylabel("Predicted has_value=1 rate", fontsize=11, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=10)

fig.suptitle("Value-Classifier Positive Rate by Agent: Original vs Decoy-Tiled Random Walk",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.80, bottom=0.10, left=0.08, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
