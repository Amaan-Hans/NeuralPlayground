"""Baseline-ONLY test of the permanence hypothesis, fully decoupled from
reward/value (single network throughout, no cross-network confound at all -
baseline never sees reward, so this isolates whether periodic
reshuffling-driven position/identity STABILITY alone is a learnable cue).

Label is NOT has_value - it's "semantically meaningful" in the user's
framing: is_landmark==1 rows (value-landmark positions - placed once,
NEVER reshuffled, regardless of rotation setting) vs is_control_landmark==1
rows (control-landmark positions - under rotation ON, reshuffled every
control_shuffle_interval episodes via reshuffle_control_landmarks(); under
rotation OFF, never reshuffled either - same permanence as landmarks).

Prediction under the permanence hypothesis: rotation ON should show real
separability (landmarks are the only ones that stayed put all of training);
rotation OFF should collapse toward chance (both groups are equally
permanent, so there is no permanence cue left to exploit - whatever
separability remains must come from something else, e.g. raw position/
id-range, per Finding 1 in project_value_decodability_methodology).

Pools ALL 5 seeds into one classifier per (tile_type, rotation) cell (not
per-seed) - "feed all the data" - same held-out-by-location split as the
project's standard has_value methodology, just with this different label.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

REWARD_PRED_SCRIPTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\reward_prediction\scripts"
sys.path.insert(0, REWARD_PRED_SCRIPTS)
from common_decode import SEED, _drop_low_variance, get_feature_columns_by_scale  # noqa: E402

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
SEEDS = [42, 7, 1, 2, 3]

# tile_type -> rotation -> campaign_root (baseline condition only)
ROOTS = {
    "single_tile": {
        "rotation ON (shuffle)": os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"),
        "rotation OFF (no shuffle)": os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle"),
    },
    "mixed_tile": {
        "rotation ON (shuffle)": os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"),
        "rotation OFF (no shuffle)": os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_decoytile"),
    },
}


def load_pooled_baseline(campaign_root):
    frames = []
    for seed in SEEDS:
        path = os.path.join(campaign_root, f"seed_{seed}", "baseline", "allenvs_place_cells.csv")
        df = pd.read_csv(path)
        df["seed"] = seed
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["condition"] == "baseline"]

    landmark = df[df["is_landmark"] == 1].copy()
    control = df[df["is_control_landmark"] == 1].copy()
    landmark["group"] = "landmark_permanent"
    control["group"] = "control_shuffled_or_not"
    pop = pd.concat([landmark, control], ignore_index=True)
    pop["label"] = (pop["group"] == "landmark_permanent").astype(int)
    return pop


def fit_eval(pop):
    theta_cols = get_feature_columns_by_scale(pop)["Theta"]
    X = pop[theta_cols].to_numpy(dtype="float64")
    y = pop["label"].to_numpy()
    location_id = pop["group"] + "_" + pop["seed"].astype(str) + "_" + pop["env_id"].astype(str) + "_" + pop["state_id"].astype(str)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(np.arange(len(pop)), y, groups=location_id))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    test_groups = pop["group"].to_numpy()[test_idx]

    X_train_f, X_test_f, _ = _drop_low_variance(X_train, X_test, verbose=False)
    scaler = StandardScaler().fit(X_train_f)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)
    probs = clf.predict_proba(scaler.transform(X_test_f))[:, 1]
    preds = probs > 0.5

    acc = accuracy_score(y_test, preds)
    bal_acc = balanced_accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    counts = {}
    for g in ("landmark_permanent", "control_shuffled_or_not"):
        mask = test_groups == g
        n1 = int(preds[mask].sum())
        n0 = int(mask.sum()) - n1
        counts[g] = np.array([n0, n1])

    return {"accuracy": acc, "balanced_accuracy": bal_acc, "auc": auc, "n_test": len(test_idx)}, counts


def main():
    results = {}
    for tile_type, rotations in ROOTS.items():
        for rotation_label, root in rotations.items():
            pop = load_pooled_baseline(root)
            metrics, counts = fit_eval(pop)
            results[(tile_type, rotation_label)] = (metrics, counts)
            print(f"[{tile_type:11s} {rotation_label:26s}] n={len(pop):5d} "
                  f"acc={metrics['accuracy']:.3f} bal_acc={metrics['balanced_accuracy']:.3f} "
                  f"auc={metrics['auc']:.3f} n_test={metrics['n_test']}")
            for g, (n0, n1) in counts.items():
                print(f"    {g:24s} pred_control={n0/(n0+n1):.3f} pred_landmark={n1/(n0+n1):.3f}")

    tile_order = ["single_tile", "mixed_tile"]
    tile_display = {"single_tile": "Single floor tile", "mixed_tile": "Mixed tile"}
    rotation_order = ["rotation ON (shuffle)", "rotation OFF (no shuffle)"]
    group_display = ["landmark_permanent", "control_shuffled_or_not"]
    group_labels = ["landmark\n(never shuffled)", "control\n(shuffled if ON)"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=150)
    for row, tile_type in enumerate(tile_order):
        for col, rotation_label in enumerate(rotation_order):
            ax = axes[row, col]
            metrics, counts = results[(tile_type, rotation_label)]
            mat = np.array([counts[g] / counts[g].sum() for g in group_display])

            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["pred: control", "pred: landmark"], fontsize=9)
            ax.set_yticks(range(2)); ax.set_yticklabels(group_labels, fontsize=9)
            for i in range(2):
                for j in range(2):
                    val = mat[i, j]
                    color = "white" if val > 0.6 else "#222222"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=color)
            if row == 0:
                ax.set_title(f"{rotation_label}", fontsize=11.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(tile_display[tile_type], fontsize=11.5, fontweight="bold")
            ax.set_xlabel(f"AUC={metrics['auc']:.3f}  bal_acc={metrics['balanced_accuracy']:.3f}", fontsize=9.5)
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.suptitle("Baseline-only decoding: permanent landmarks vs (sometimes-)shuffled controls\n"
                  "no reward/value anywhere - tests whether position/identity STABILITY alone is decodable\n"
                  "(held-out test, all 5 seeds pooled)",
                  fontsize=13, fontweight="bold", y=1.04)
    cbar = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.03)
    cbar.set_label("fraction of true group", fontsize=10)

    out_path = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\permanence_confusion_baseline_only.png"
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
