"""has_value classifier transfer test: trained cold on random-walk
trajectories (no decoy vs decoy), frozen, then applied to the loop probe's
own place-cell snapshots it was never trained or tested on. Pre/post
(shift) averaged per agent, no-decoy vs decoy-tiled training trajectories.

Same 5-agent subset used elsewhere in this thesis (noshuffle dropped except
baseline_noshuffle): baseline, rm, baseline_lc, rm_lc, baseline_noshuffle.

Source data: user-pasted "Value decodability transfer test... NO DECOY" /
"...WITH DECOY" tables. WITH DECOY matches
Useful_info/experiment_changes.md's check_randomwalk_to_loop_transfer_decoytile.py
entry exactly; NO DECOY is a new comparison point, not yet in project notes.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DOWNLOADS = r"C:\Users\hansl\Downloads\value_decodability_transfer_single_vs_decoy_by_agent.png"
OUT_THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\figures\value_decodability_transfer_single_vs_decoy_by_agent.png"

CONDITIONS = [
    "baseline", "rm", "baseline_lc", "rm_lc",
    "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle",
]
LABELS = {
    "baseline": "baseline",
    "rm": "rm",
    "baseline_lc": "baseline_lc",
    "rm_lc": "rm_lc",
    "baseline_noshuffle": "baseline_\nnoshuffle",
    "rm_noshuffle": "rm_\nnoshuffle",
    "baseline_lc_noshuffle": "baseline_lc_\nnoshuffle",
    "rm_lc_noshuffle": "rm_lc_\nnoshuffle",
}

# {condition: (pre, post)}
NO_DECOY = {
    "baseline": (0.651, 0.590), "rm": (0.978, 0.939), "baseline_lc": (0.104, 0.113),
    "rm_lc": (0.929, 0.907), "baseline_noshuffle": (0.442, 0.468),
    "rm_noshuffle": (0.859, 0.830), "baseline_lc_noshuffle": (0.209, 0.203),
    "rm_lc_noshuffle": (0.870, 0.846),
}
DECOY = {
    "baseline": (0.932, 0.950), "rm": (0.999, 1.000), "baseline_lc": (0.822, 0.831),
    "rm_lc": (0.950, 0.959), "baseline_noshuffle": (0.307, 0.343),
    "rm_noshuffle": (0.949, 0.933), "baseline_lc_noshuffle": (0.283, 0.316),
    "rm_lc_noshuffle": (0.930, 0.929),
}

no_decoy_vals = np.array([np.mean(NO_DECOY[c]) for c in CONDITIONS])
decoy_vals = np.array([np.mean(DECOY[c]) for c in CONDITIONS])

print("Transfer-test predicted-positive rate (pre/post averaged), no-decoy vs decoy:")
for c, o, d in zip(CONDITIONS, no_decoy_vals, decoy_vals):
    print(f"  {c:22s} no_decoy={o:.3f}  decoy={d:.3f}  delta={d - o:+.3f}")

# --- palette (dataviz skill reference palette, categorical slots 1 & 2) ---
BLUE = "#257de0"    # slot 1 - no decoy
ORANGE = "#f47230"  # slot 2 - with decoy
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(14, 6.6), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x = np.arange(len(CONDITIONS))
width = 0.34

bars1 = ax.bar(x - width / 2 - 0.02, no_decoy_vals, width,
                color=BLUE, label="No decoy (original)", zorder=3)
bars2 = ax.bar(x + width / 2 + 0.02, decoy_vals, width,
                color=ORANGE, label="With decoy", zorder=3)

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=10, color=INK, zorder=4)

ax.set_ylim(0, 1.18)
ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in CONDITIONS], fontsize=10, color=INK)
ax.set_ylabel("Transferred classifier: predicted has_value=1 rate", fontsize=10.5, color=INK_SECONDARY)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK_SECONDARY)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=10)

fig.suptitle("Value-Classifier Transfer Test by Agent: Random-Walk-Trained, Applied Cold to the Loop Probe",
             x=0.02, ha="left", fontsize=12.8, fontweight="bold", color=INK, y=0.97)

fig.subplots_adjust(top=0.80, bottom=0.10, left=0.08, right=0.97)

os.makedirs(os.path.dirname(OUT_THESIS), exist_ok=True)
fig.savefig(OUT_THESIS, facecolor="white", bbox_inches="tight")
os.makedirs(os.path.dirname(OUT_DOWNLOADS), exist_ok=True)
fig.savefig(OUT_DOWNLOADS, facecolor="white", bbox_inches="tight")
print("Saved:", OUT_THESIS)
print("Saved:", OUT_DOWNLOADS)
