"""Simplest version yet of the pullback test - no settled-baseline
reference (quantify_pullback_direct.py) and no onset/threshold
interpolation (quantify_pullback_seedlevel*.py). Just: for each row k,
fit the slope of its own raw activity across episodes within a window
(is it still rising over time, or already flat?), express that slope
relative to the row's own mean level in the window (so rows with
naturally different magnitudes - e.g. landmarks vs fillers - are
comparable), then correlate k against that relative slope across the 10
rows. Pullback predicts a POSITIVE correlation: farther-from-reward rows
(higher k) still climbing (bigger positive slope) while near-reward rows
have already leveled off (small/zero slope) - entirely self-contained,
using only the window's own trajectory.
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
# (era, episode-start, episode-end) - "episode" in the CSV is local to each
# era (0-9 within early_pre, separately 0-9 within early_post).
# before_first5 starts at episode 1: episode 0 is a generic, non-k-dependent
# cold-start transient (confirmed elsewhere) that swamps any real trend.
SEGMENTS = {
    "before_first5": ("early_pre", 1, 1 + LAST_N),
    "before_last5": ("early_pre", EARLY_WINDOW - LAST_N, EARLY_WINDOW),
    "after_first5": ("early_post", 0, LAST_N),
    "after_last5": ("early_post", EARLY_WINDOW - LAST_N, EARLY_WINDOW),
    "after_full10": ("early_post", 0, EARLY_WINDOW),
}


def row_series(ep_df, condition, seed, era, ep_lo, ep_hi, k):
    sub = ep_df[(ep_df["condition"] == condition) & (ep_df["seed"] == seed) & (ep_df["era"] == era)]
    sub = sub[(sub["episode"] >= ep_lo) & (sub["episode"] < ep_hi)].sort_values("episode")
    return sub["episode"].to_numpy(dtype=float), sub[f"k{k}_activity"].to_numpy(dtype=float)


def relative_slope(x, y):
    if len(x) < 3 or not np.isfinite(y).all():
        return np.nan
    slope, _, _, _, _ = stats.linregress(x, y)
    mean_y = y.mean()
    if mean_y == 0:
        return np.nan
    return slope / mean_y


def main():
    ep_df = pd.read_csv(os.path.join(OUT_DIR, "pullback_overtime_episodes.csv"))
    seeds = sorted(ep_df["seed"].unique())

    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            for seg_name, (era, ep_lo, ep_hi) in SEGMENTS.items():
                slopes = []
                for k in range(K_ROWS):
                    x, y = row_series(ep_df, cond, seed, era, ep_lo, ep_hi, k)
                    slopes.append(relative_slope(x, y))
                slopes = np.array(slopes)
                valid = np.isfinite(slopes)
                if valid.sum() >= 3:
                    ks = np.arange(K_ROWS)[valid]
                    r, p = stats.pearsonr(ks, slopes[valid])
                else:
                    r, p = np.nan, np.nan
                rows.append({"condition": cond, "seed": seed, "segment": seg_name,
                             "pearson_r": r, "pearson_p": p, "n_rows_used": int(valid.sum())})
    per_seed = pd.DataFrame(rows)

    table = per_seed.pivot_table(index="condition", columns="segment", values="pearson_r", aggfunc="mean")
    table = table.reindex(index=CONDITIONS, columns=list(SEGMENTS.keys()))
    print(f"OUT_DIR = {OUT_DIR}\n")
    print("=== mean Pearson r (k vs relative slope of activity over episode), pooled across seeds ===")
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

    out_path = os.path.join(OUT_DIR, "pullback_slope_correlations.csv")
    per_seed.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT_DIR = sys.argv[1]
    main()
