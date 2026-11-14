"""Same confusion-matrix style as plot_value_confusion_5cond.py (reals only,
whole-matrix normalized, research-paper labels), but for the cross-protocol
transfer test: classifier fit on the FULL random-walk population (all 5
seeds pooled, no held-out split - the loop data it's tested on was never
seen during fitting at all), evaluated on the loop probe's pooled snapshot
population. Two separate figures: pre-shift and post-shift.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REWARD_PRED_SCRIPTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\reward_prediction\scripts"
sys.path.insert(0, REWARD_PRED_SCRIPTS)
from common_decode import _drop_low_variance, get_feature_columns_by_scale  # noqa: E402

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
SEEDS = [42, 7, 1, 2, 3]
GROUPS = ["rm_real", "bl_real"]

LOOP_PLACE_FIELDS = {
    "single_tile": os.path.join(THESIS, "loop_value_decoding_original_place_fields"),
    "mixed_tile": os.path.join(THESIS2, "quantitative", "loop", "place_fields"),
}

# pair_label -> (campaign_root, baseline_cond, rm_cond, loop_baseline_label, loop_rm_label)
PAIRS = {
    "single_tile": {
        "rotation OFF, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle"), "baseline", "reward_modulated", "baseline_noshuffle", "rm_noshuffle"),
        "rotation ON, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"), "baseline", "reward_modulated", "baseline", "rm"),
        "rotation ON, LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"), "baseline_lc", "reward_modulated_lc", "baseline_lc", "rm_lc"),
    },
    "mixed_tile": {
        "rotation OFF, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_decoytile"), "baseline", "reward_modulated", "baseline_noshuffle", "rm_noshuffle"),
        "rotation ON, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"), "baseline", "reward_modulated", "baseline", "rm"),
        "rotation ON, LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"), "baseline_lc", "reward_modulated_lc", "baseline_lc", "rm_lc"),
    },
}

PAIR_TITLE = {
    "rotation OFF, no LC": "Trained: No Shuffling",
    "rotation ON, no LC": "Trained: Shuffling",
    "rotation ON, LC": "Trained: Shuffling + LC Gating",
}


def build_population(df, baseline_cond, rm_cond):
    rm = df[df["condition"] == rm_cond]
    bl = df[df["condition"] == baseline_cond]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    rm_real["group"] = "rm_real"
    bl_real["group"] = "bl_real"
    pop = pd.concat([rm_real, bl_real], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def build_population_from_loop(df, loop_bl_label, loop_rm_label):
    rm = df[df["loop_label"] == loop_rm_label]
    bl = df[df["loop_label"] == loop_bl_label]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    rm_real["group"] = "rm_real"
    bl_real["group"] = "bl_real"
    pop = pd.concat([rm_real, bl_real], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def load_randomwalk_pooled(campaign_root, baseline_cond, rm_cond):
    frames = []
    for seed in SEEDS:
        for cond in (baseline_cond, rm_cond):
            path = os.path.join(campaign_root, f"seed_{seed}", cond, "allenvs_place_cells.csv")
            frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    return build_population(df, baseline_cond, rm_cond)


def load_loop_pooled(tile_type, loop_bl_label, loop_rm_label):
    """Pools pre-shift AND post-shift together - pre vs post numbers were
    checked and found near-identical in every panel, so there's no
    informative distinction to keep them separate for."""
    base = LOOP_PLACE_FIELDS[tile_type]
    frames = []
    for seed in SEEDS:
        for label in (loop_bl_label, loop_rm_label):
            for half in ("pre", "post"):
                path = os.path.join(base, f"{label}_seed{seed}_{half}.csv")
                df = pd.read_csv(path)
                df["loop_label"] = label
                frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return build_population_from_loop(df, loop_bl_label, loop_rm_label)


def transfer_confusion(train_pop, test_pop):
    theta_cols = get_feature_columns_by_scale(train_pop)["Theta"]
    X_train = train_pop[theta_cols].to_numpy(dtype="float64")
    y_train = train_pop["has_value"].to_numpy()
    X_train_f, _, keep = _drop_low_variance(X_train, X_train, verbose=False)
    scaler = StandardScaler().fit(X_train_f)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)

    X_test = test_pop[theta_cols].to_numpy(dtype="float64")[:, keep]
    preds = clf.predict(scaler.transform(X_test))
    test_groups = test_pop["group"].to_numpy()

    counts = {}
    for g in GROUPS:
        mask = test_groups == g
        n1 = int(preds[mask].sum())
        n0 = int(mask.sum()) - n1
        counts[g] = np.array([n0, n1])
    return counts


def plot_combined(results, out_path):
    tile_order = ["single_tile", "mixed_tile"]
    tile_display = {"single_tile": "Single floor tile", "mixed_tile": "Mixed tile"}
    row_display = {"rm_real": "Reward-\nmodulated", "bl_real": "Baseline"}
    pairs_order = ["rotation OFF, no LC", "rotation ON, no LC", "rotation ON, LC"]
    VMAX = 0.5

    fig, axes = plt.subplots(2, 3, figsize=(15, 6.2), dpi=150)
    for row, tile_type in enumerate(tile_order):
        for col, pair_label in enumerate(pairs_order):
            ax = axes[row, col]
            counts = results[(tile_type, pair_label)]
            total = sum(counts[g].sum() for g in GROUPS)
            mat = np.array([counts[g] for g in GROUPS]) / total

            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=VMAX, aspect="auto")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted:\nno value", "Predicted:\nhas value"], fontsize=9.5)
            ax.set_yticks(range(2)); ax.set_yticklabels([row_display[g] for g in GROUPS], fontsize=9.5)
            for i in range(2):
                for j in range(2):
                    val = mat[i, j]
                    color = "white" if val > 0.6 * VMAX else "#222222"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=color)
            if row == 0:
                ax.set_title(PAIR_TITLE[pair_label], fontsize=11.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(tile_display[tile_type] + "\nTrue condition", fontsize=11, fontweight="bold")
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.suptitle("Confusion matrices: random-walk decoder transferred to the loop probe",
                  fontsize=14.5, fontweight="bold", y=1.04)
    fig.text(0.5, 0.965, "Logistic-regression decoder fit on random-walk data only, evaluated on the loop probe's held-out population (pooled across 5 seeds, pre- and post-shift combined)",
              ha="center", fontsize=10, color="#444444")
    cbar = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cbar.set_label("Proportion of samples", fontsize=10.5)

    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


def main():
    results = {}

    for tile_type, pairs in PAIRS.items():
        for pair_label, (root, bl_cond, rm_cond, loop_bl, loop_rm) in pairs.items():
            train_pop = load_randomwalk_pooled(root, bl_cond, rm_cond)
            test_pop = load_loop_pooled(tile_type, loop_bl, loop_rm)
            counts = transfer_confusion(train_pop, test_pop)
            results[(tile_type, pair_label)] = counts
            for g in GROUPS:
                n0, n1 = counts[g]
                print(f"[{tile_type:11s} {pair_label:20s}] {g:8s} n={n0+n1:4d} "
                      f"pred_no_value={n0/(n0+n1):.3f} pred_has_value={n1/(n0+n1):.3f}")

    plot_combined(results, r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\value_confusion_transfer_loop.png")


if __name__ == "__main__":
    main()
