"""Breaks the pre/post pullback-onset correlation down into the 4 sub-
windows discussed with the user: before_first5 (pre-shift episodes 0-4),
before_last5 (pre-shift episodes 5-9), after_first5 (post-shift episodes
10-14), after_last5 (post-shift episodes 15-19). For each (condition,
seed) and each sub-window, normalizes that sub-window's own min/max per
row and correlates k (0-9) vs onset-episode-within-that-sub-window across
the 10 rows - same method as quantify_pullback_seedlevel*.py, just all 4
segments computed in one pass instead of toggling USE_FIRST_HALF by hand.
Prints an 8-condition x 4-segment table of the mean Pearson r pooled
across seeds. OUT_DIR picks which campaign's pullback_overtime_episodes.csv
to use - defaults to the decoy-tiled campaign (where the significant
after_first5 effect was found).

**`before_first5` is not a valid window for this method and its NaN/
near-zero values should be disregarded, not read as "no pullback in the
pre-shift window".** Episode 0 (the agent's very first exposure right
after placement) is a generic, uniform transient - the SAME height across
every k (ring position), confirmed directly: original campaign, every
single row (10/10, every seed) has its max at episode 0; decoy-tiled
campaign, 9/10 rows typically do, with one row (often the farthest-from-
reward k) escaping it. Row-normalizing a window that includes episode 0
makes every row trivially cross 0.5 at onset=0, so there is no variance
left across k to correlate - in the original campaign this makes the
Pearson correlation mathematically undefined (NaN, all 10 onsets tied at
0); in decoy-tiled it survives only because one row breaks the tie, giving
a value driven by that single outlier rather than a real distributed
k-dependent pattern (which is why it still averages out near zero,
mean r=0.027, p=0.79 - not real signal either, just a less-degenerate
version of the same artifact). `before_last5`, `after_first5`, and
`after_last5` all exclude episode 0 and are unaffected by this.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\loop\overrepresentation_experiment"
EARLY_WINDOW = 10
LAST_N = 5
K_ROWS = 10
CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc",
              "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle"]
SEGMENTS = {
    # before_first5 is episodes 1-5 (not 0-4): episode 0 is a generic,
    # non-k-dependent cold-start transient (confirmed: it's the max for
    # 10/10 rows in the original campaign and 9/10 in decoytile) that
    # flattens the onset-vs-k correlation to zero variance/NaN if included
    # - excluded here so this segment reflects actual settling dynamics.
    "before_first5": (1, 1 + LAST_N),
    "before_last5": (EARLY_WINDOW - LAST_N, EARLY_WINDOW),
    "after_first5": (EARLY_WINDOW, EARLY_WINDOW + LAST_N),
    "after_last5": (EARLY_WINDOW + EARLY_WINDOW - LAST_N, 2 * EARLY_WINDOW),
}


def build_grid_single_seed(ep_df, condition, seed):
    sub = ep_df[(ep_df["condition"] == condition) & (ep_df["seed"] == seed)]
    grid = np.full((K_ROWS, 2 * EARLY_WINDOW), np.nan)
    for k in range(K_ROWS):
        pre = sub[sub["era"] == "early_pre"].set_index("episode")[f"k{k}_activity"].reindex(range(EARLY_WINDOW))
        post = sub[sub["era"] == "early_post"].set_index("episode")[f"k{k}_activity"].reindex(range(EARLY_WINDOW))
        grid[k] = np.concatenate([pre.values, post.values])
    return grid


def normalize_segment(grid, lo, hi):
    seg = grid[:, lo:hi]
    row_min = np.nanmin(seg, axis=1, keepdims=True)
    row_max = np.nanmax(seg, axis=1, keepdims=True)
    span = np.where(row_max - row_min > 1e-12, row_max - row_min, 1.0)
    return (seg - row_min) / span


def onset_episode(y):
    above = y >= 0.5
    if above[0]:
        return 0.0
    idx = np.argmax(above)
    if not above[idx]:
        return np.nan
    y0, y1 = y[idx - 1], y[idx]
    if y1 == y0:
        return float(idx)
    frac = (0.5 - y0) / (y1 - y0)
    return float(idx - 1) + frac


def correlate(norm_seg):
    ks, onsets = [], []
    for k in range(K_ROWS):
        onset = onset_episode(norm_seg[k])
        if np.isnan(onset):
            continue
        ks.append(k)
        onsets.append(onset)
    if len(ks) >= 3:
        r, _ = stats.pearsonr(ks, onsets)
        return r
    return np.nan


def main():
    ep_df = pd.read_csv(os.path.join(OUT_DIR, "pullback_overtime_episodes.csv"))
    seeds = sorted(ep_df["seed"].unique())
    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            grid = build_grid_single_seed(ep_df, cond, seed)
            for seg_name, (lo, hi) in SEGMENTS.items():
                norm = normalize_segment(grid, lo, hi)
                r = correlate(norm)
                rows.append({"condition": cond, "seed": seed, "segment": seg_name, "pearson_r": r})
    per_seed = pd.DataFrame(rows)

    table = per_seed.pivot_table(index="condition", columns="segment", values="pearson_r", aggfunc="mean")
    table = table.reindex(index=CONDITIONS, columns=list(SEGMENTS.keys()))
    n_table = per_seed[per_seed["pearson_r"].notna()].pivot_table(
        index="condition", columns="segment", values="pearson_r", aggfunc="count"
    ).reindex(index=CONDITIONS, columns=list(SEGMENTS.keys()))

    print(f"OUT_DIR = {OUT_DIR}\n")
    print("=== mean Pearson r (k vs onset), pooled across seeds ===")
    print(table.round(3).to_string())
    print("\n=== n seeds with a usable (>=3-row) correlation ===")
    print(n_table.to_string())

    print("\n=== pooled across all 8 conditions x seeds, per segment ===")
    for seg_name in SEGMENTS:
        sub = per_seed[(per_seed["segment"] == seg_name) & per_seed["pearson_r"].notna()]
        r = sub["pearson_r"]
        if len(r) >= 2:
            t, p = stats.ttest_1samp(r, 0)
        else:
            t, p = np.nan, np.nan
        print(f"{seg_name}: n={len(r)} mean={r.mean():.3f} sem={r.sem():.3f} "
              f"pos={(r > 0).sum()}/{len(r)} t={t:.2f} p={p:.4f}")

    out_path = os.path.join(OUT_DIR, "pullback_window_breakdown.csv")
    per_seed.to_csv(out_path, index=False)
    table.to_csv(os.path.join(OUT_DIR, "pullback_window_breakdown_table.csv"))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT_DIR = sys.argv[1]
    main()
