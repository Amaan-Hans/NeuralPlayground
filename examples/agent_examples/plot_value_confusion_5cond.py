"""Confusion-style heatmap for has_value decoding: for each of the 3 pairs
needed for the 5-condition view x 2 tile types, fit a classifier per seed
(held-out split, same methodology as check_value_perseed_5conditions.py),
pool predictions across all 5 seeds' held-out test sets, and report the
row-normalized fraction predicted has_value=1 for each of the 4 TRUE groups
(rm_real, rm_control, bl_real, bl_control) - not just bl_real/rm_real, so a
pair where the classifier can't actually separate real value-landmarks from
their own controls (or from baseline) shows up directly as similar rates
across rows, rather than being hidden in a single scalar.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

REWARD_PRED_SCRIPTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\reward_prediction\scripts"
sys.path.insert(0, REWARD_PRED_SCRIPTS)
from common_decode import SEED, _drop_low_variance, get_feature_columns_by_scale  # noqa: E402

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
SEEDS = [42, 7, 1, 2, 3]
GROUPS = ["rm_real", "bl_real"]  # controls removed - see build_population()'s comment

PAIRS = {
    "single_tile": {
        "rotation ON, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"), "baseline", "reward_modulated"),
        "rotation ON, LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"), "baseline_lc", "reward_modulated_lc"),
        "rotation OFF, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle"), "baseline", "reward_modulated"),
    },
    "mixed_tile": {
        "rotation ON, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"), "baseline", "reward_modulated"),
        "rotation ON, LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"), "baseline_lc", "reward_modulated_lc"),
        "rotation OFF, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_decoytile"), "baseline", "reward_modulated"),
    },
}

PAIR_TITLE = {
    "rotation OFF, no LC": "Trained: No Shuffling",
    "rotation ON, no LC": "Trained: Shuffling",
    "rotation ON, LC": "Trained: Shuffling + LC Gating",
}


def build_population(df, baseline_cond, rm_cond):
    # Reals only - controls confirmed decorative, see plot_permanence_confusion_baseline.py.
    rm = df[df["condition"] == rm_cond]
    bl = df[df["condition"] == baseline_cond]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    rm_real["group"] = "rm_real"
    bl_real["group"] = "bl_real"
    pop = pd.concat([rm_real, bl_real], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def load_seed(campaign_root, baseline_cond, rm_cond, seed):
    frames = []
    for cond in (baseline_cond, rm_cond):
        path = os.path.join(campaign_root, f"seed_{seed}", cond, "allenvs_place_cells.csv")
        frames.append(pd.read_csv(path))
    return build_population(pd.concat(frames, ignore_index=True), baseline_cond, rm_cond)


def pooled_confusion(campaign_root, baseline_cond, rm_cond):
    """Pool (true_group, predicted_label) pairs across all 5 seeds' held-out
    test sets, return a {group: [n_pred_0, n_pred_1]} count dict."""
    counts = {g: np.zeros(2, dtype=int) for g in GROUPS}
    for seed in SEEDS:
        pop = load_seed(campaign_root, baseline_cond, rm_cond, seed)
        theta_cols = get_feature_columns_by_scale(pop)["Theta"]
        X = pop[theta_cols].to_numpy(dtype="float64")
        y = pop["has_value"].to_numpy()
        location_id = pop["group"] + "_" + pop["env_id"].astype(str) + "_" + pop["state_id"].astype(str)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train_idx, test_idx = next(gss.split(np.arange(len(pop)), y, groups=location_id))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        test_groups = pop["group"].to_numpy()[test_idx]

        X_train_f, X_test_f, _ = _drop_low_variance(X_train, X_test, verbose=False)
        scaler = StandardScaler().fit(X_train_f)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)
        preds = clf.predict(scaler.transform(X_test_f))

        for g in GROUPS:
            mask = test_groups == g
            n1 = int(preds[mask].sum())
            n0 = int(mask.sum()) - n1
            counts[g] += np.array([n0, n1])
    return counts


def main():
    results = {}
    for tile_type, pairs in PAIRS.items():
        for pair_label, (root, bl_cond, rm_cond) in pairs.items():
            counts = pooled_confusion(root, bl_cond, rm_cond)
            results[(tile_type, pair_label)] = counts
            for g in GROUPS:
                n0, n1 = counts[g]
                print(f"[{tile_type:11s} {pair_label:20s}] {g:12s} n={n0+n1:4d} "
                      f"pred_no_value={n0/(n0+n1):.3f} pred_has_value={n1/(n0+n1):.3f}")

    pairs_order = ["rotation OFF, no LC", "rotation ON, no LC", "rotation ON, LC"]
    tile_order = ["single_tile", "mixed_tile"]
    tile_display = {"single_tile": "Single floor tile", "mixed_tile": "Mixed tile"}
    row_display = {"rm_real": "Reward-\nmodulated", "bl_real": "Baseline"}

    fig, axes = plt.subplots(2, 3, figsize=(15, 6.2), dpi=150)
    for row, tile_type in enumerate(tile_order):
        for col, pair_label in enumerate(pairs_order):
            ax = axes[row, col]
            counts = results[(tile_type, pair_label)]
            total = sum(counts[g].sum() for g in GROUPS)
            mat = np.array([counts[g] for g in GROUPS]) / total  # whole matrix sums to 1
            # Each row sums to exactly 0.5 (equal n per true class) - fix vmax at that
            # theoretical ceiling so shading is comparable across all 6 panels.
            VMAX = 0.5

            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=VMAX, aspect="auto")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted:\nno value", "Predicted:\nhas value"], fontsize=9.5)
            ax.set_yticks(range(2)); ax.set_yticklabels([row_display[g] for g in GROUPS], fontsize=9.5)
            for i in range(2):
                for j in range(2):
                    val = mat[i, j]
                    color = "white" if val > 0.6 * VMAX else "#222222"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=color)
            title = PAIR_TITLE[pair_label]
            if row == 0:
                ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(tile_display[tile_type] + "\nTrue condition", fontsize=11, fontweight="bold")
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.suptitle("Confusion matrices for value-landmark decoding from place-cell activity",
                  fontsize=15, fontweight="bold", y=1.04)
    fig.text(0.5, 0.965, "Logistic-regression decoder, held out by spatial location, pooled across 5 seeds (N = 320 per panel)",
              ha="center", fontsize=10.5, color="#444444")
    cbar = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cbar.set_label("Proportion of samples", fontsize=10.5)

    out_path = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\value_confusion_matrices_5cond_realsonly.png"
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
