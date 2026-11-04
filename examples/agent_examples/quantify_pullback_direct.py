"""Simplified replacement for the onset-crossing-time method in
quantify_pullback_seedlevel*.py / quantify_pullback_window_breakdown.py.
That method built a row-normalized trajectory and found an interpolated
"onset episode" per row - a lot of machinery to ask one question: is place-
cell activity being pulled back toward its settled level, and does that
pull lag more for positions farther from reward?

This asks that directly. pullback_overtime_baseline.csv already has each
row's own SETTLED activity level (averaged over the full 250-episode probe,
separately for the pre-shift and post-shift layouts). For a given episode
window, take each row's mean activity in that window and express it as a
fractional shortfall from its own settled level:

    gap = (settled - window_mean) / settled

gap=0 means the row is already at its settled level; gap>0 means it's
still below where it ends up (hasn't been pulled back into shape yet).
Pullback predicts gap should be LARGER for rows farther from reward (bigger
k) - so a direct positive Pearson correlation of k vs gap, computed once
per (condition, seed) across the 10 rows, is the whole test. No per-row
onset, no interpolation, no threshold.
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
# (era, episode-start, episode-end, which half's settled baseline to use) -
# the "episode" column in pullback_overtime_episodes.csv is LOCAL to each
# era (0-9 within early_pre, separately 0-9 within early_post), not a
# global 0-19 index.
# before_first5 starts at episode 1, not 0: episode 0 is a generic,
# non-k-dependent cold-start transient (confirmed elsewhere) that would
# otherwise dominate every row's window mean regardless of real recovery.
SEGMENTS = {
    "before_first5": ("early_pre", 1, 1 + LAST_N, "pre"),
    "before_last5": ("early_pre", EARLY_WINDOW - LAST_N, EARLY_WINDOW, "pre"),
    "after_first5": ("early_post", 0, LAST_N, "post"),
    "after_last5": ("early_post", EARLY_WINDOW - LAST_N, EARLY_WINDOW, "post"),
}


def window_means(ep_df, condition, seed, era, ep_lo, ep_hi):
    sub = ep_df[(ep_df["condition"] == condition) & (ep_df["seed"] == seed) & (ep_df["era"] == era)]
    sub = sub[(sub["episode"] >= ep_lo) & (sub["episode"] < ep_hi)]
    return np.array([sub[f"k{k}_activity"].mean() for k in range(K_ROWS)])


def settled_values(base_df, condition, seed, half):
    row = base_df[(base_df["condition"] == condition) & (base_df["seed"] == seed) & (base_df["half"] == half)]
    row = row.iloc[0]
    return np.array([row[f"k{k}_activity"] for k in range(K_ROWS)])


def gap_correlation(window_mean, settled):
    gap = (settled - window_mean) / settled
    valid = np.isfinite(gap)
    if valid.sum() < 3:
        return np.nan, np.nan, int(valid.sum())
    ks = np.arange(K_ROWS)[valid]
    r, p = stats.pearsonr(ks, gap[valid])
    return r, p, int(valid.sum())


def main():
    ep_df = pd.read_csv(os.path.join(OUT_DIR, "pullback_overtime_episodes.csv"))
    base_df = pd.read_csv(os.path.join(OUT_DIR, "pullback_overtime_baseline.csv"))
    seeds = sorted(ep_df["seed"].unique())

    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            for seg_name, (era, ep_lo, ep_hi, half) in SEGMENTS.items():
                wm = window_means(ep_df, cond, seed, era, ep_lo, ep_hi)
                settled = settled_values(base_df, cond, seed, half)
                r, p, n = gap_correlation(wm, settled)
                rows.append({"condition": cond, "seed": seed, "segment": seg_name,
                             "pearson_r": r, "pearson_p": p, "n_rows_used": n})
    per_seed = pd.DataFrame(rows)

    table = per_seed.pivot_table(index="condition", columns="segment", values="pearson_r", aggfunc="mean")
    table = table.reindex(index=CONDITIONS, columns=list(SEGMENTS.keys()))
    print(f"OUT_DIR = {OUT_DIR}\n")
    print("=== mean Pearson r (k vs settled-shortfall), pooled across seeds ===")
    print(table.round(3).to_string())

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

    out_path = os.path.join(OUT_DIR, "pullback_direct_correlations.csv")
    per_seed.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT_DIR = sys.argv[1]
    main()
