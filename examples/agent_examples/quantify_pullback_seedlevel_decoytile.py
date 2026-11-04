"""Same as quantify_pullback_seedlevel.py, pointed at the decoy-tiled
campaign's pullback_overtime_episodes.csv (Thesis2/quantitative/loop/
overrepresentation_experiment/) instead of the original campaign's.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\loop\overrepresentation_experiment"
EARLY_WINDOW = 10
LAST_N = 5
USE_FIRST_HALF = True  # True: first LAST_N episodes of each window; False: last LAST_N
K_ROWS = 10
CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc",
              "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle"]


def build_grid_single_seed(ep_df, condition, seed):
    sub = ep_df[(ep_df["condition"] == condition) & (ep_df["seed"] == seed)]
    grid = np.full((K_ROWS, 2 * EARLY_WINDOW), np.nan)
    for k in range(K_ROWS):
        pre = sub[sub["era"] == "early_pre"].set_index("episode")[f"k{k}_activity"].reindex(range(EARLY_WINDOW))
        post = sub[sub["era"] == "early_post"].set_index("episode")[f"k{k}_activity"].reindex(range(EARLY_WINDOW))
        grid[k] = np.concatenate([pre.values, post.values])
    return grid


def normalize_rows(grid):
    row_min = np.nanmin(grid, axis=1, keepdims=True)
    row_max = np.nanmax(grid, axis=1, keepdims=True)
    span = np.where(row_max - row_min > 1e-12, row_max - row_min, 1.0)
    return (grid - row_min) / span


def normalize_post_segment(grid):
    """Normalize each row using ONLY the LAST_N episodes of its own
    post-shift segment's min/max, not the full post-shift range - avoids
    the pre-shift episode-0 cold-start transient dominating the row's
    scale, and avoids early post-shift episodes that can still carry
    transient structure of their own."""
    if USE_FIRST_HALF:
        post = grid[:, EARLY_WINDOW:EARLY_WINDOW + LAST_N]
    else:
        post = grid[:, EARLY_WINDOW + EARLY_WINDOW - LAST_N:]
    row_min = np.nanmin(post, axis=1, keepdims=True)
    row_max = np.nanmax(post, axis=1, keepdims=True)
    span = np.where(row_max - row_min > 1e-12, row_max - row_min, 1.0)
    return (post - row_min) / span


def normalize_pre_segment(grid):
    """Mirror of normalize_post_segment(): normalize each row using ONLY
    the LAST_N episodes of its own pre-shift segment - reorientation-from-
    blank-slate dynamics within the back half of the pre-shift episodes,
    as a comparison point against the post-shift window's reorientation-
    after-a-known-shift dynamics."""
    if USE_FIRST_HALF:
        pre = grid[:, :LAST_N]
    else:
        pre = grid[:, EARLY_WINDOW - LAST_N:EARLY_WINDOW]
    row_min = np.nanmin(pre, axis=1, keepdims=True)
    row_max = np.nanmax(pre, axis=1, keepdims=True)
    span = np.where(row_max - row_min > 1e-12, row_max - row_min, 1.0)
    return (pre - row_min) / span


def onset_episode(y_post):
    above = y_post >= 0.5
    if above[0]:
        return 0.0
    idx = np.argmax(above)
    if not above[idx]:
        return np.nan
    y0, y1 = y_post[idx - 1], y_post[idx]
    if y1 == y0:
        return float(idx)
    frac = (0.5 - y0) / (y1 - y0)
    return float(idx - 1) + frac


def _correlate_onsets(norm_post, label, cond, seed):
    ks, onsets = [], []
    n_dropped = 0
    for k in range(K_ROWS):
        onset = onset_episode(norm_post[k])
        if np.isnan(onset):
            n_dropped += 1
            continue
        ks.append(k)
        onsets.append(onset)
    if len(ks) >= 3:
        r, p = stats.pearsonr(ks, onsets)
        rho, p_rho = stats.spearmanr(ks, onsets)
    else:
        r, p, rho, p_rho = np.nan, np.nan, np.nan, np.nan
    return {
        "condition": cond, "seed": seed, "norm": label, "n_rows_used": len(ks), "n_rows_dropped": n_dropped,
        "pearson_r": r, "pearson_p": p, "spearman_rho": rho, "spearman_p": p_rho,
    }


def per_seed_correlations(ep_df, conditions, seeds):
    rows = []
    for cond in conditions:
        for seed in seeds:
            grid = build_grid_single_seed(ep_df, cond, seed)
            norm_global = normalize_rows(grid)[:, EARLY_WINDOW:]
            rows.append(_correlate_onsets(norm_global, "global", cond, seed))
            norm_pre_local = normalize_pre_segment(grid)
            rows.append(_correlate_onsets(norm_pre_local, "pre_local", cond, seed))
            norm_post_local = normalize_post_segment(grid)
            rows.append(_correlate_onsets(norm_post_local, "post_local", cond, seed))
    return pd.DataFrame(rows)


def main():
    ep_df = pd.read_csv(os.path.join(OUT_DIR, "pullback_overtime_episodes.csv"))
    seeds = sorted(ep_df["seed"].unique())
    per_seed = per_seed_correlations(ep_df, CONDITIONS, seeds)
    per_seed.to_csv(os.path.join(OUT_DIR, "pullback_seedlevel_correlations.csv"), index=False)
    print(per_seed.to_string(index=False))

    summary = per_seed.groupby(["condition", "norm"]).agg(
        mean_pearson_r=("pearson_r", "mean"),
        sem_pearson_r=("pearson_r", "sem"),
        n_seeds_positive_r=("pearson_r", lambda s: int((s > 0).sum())),
        n_seeds_total=("pearson_r", "count"),
        mean_spearman_rho=("spearman_rho", "mean"),
    ).reset_index()
    summary["condition"] = pd.Categorical(summary["condition"], categories=CONDITIONS, ordered=True)
    summary = summary.sort_values(["condition", "norm"])
    summary.to_csv(os.path.join(OUT_DIR, "pullback_seedlevel_summary.csv"), index=False)
    print("\n=== per-condition summary (across seeds) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved pullback_seedlevel_correlations.csv and pullback_seedlevel_summary.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
