"""Per-seed breakdown of the has_value random-walk decoder, for both
campaigns (original Thesis, no decoys; decoytile Thesis2, with decoys).

The existing has_value_all_8_cells*.py scripts pool all 5 seeds into ONE
train/test split per {rotation, LC} pair, giving a single balanced_accuracy
number per pair - no way to see seed-to-seed variance from that output.
This instead fits and evaluates a separate classifier PER SEED (same
methodology: Theta features, drop-low-variance, StandardScaler,
LogisticRegression(class_weight="balanced"), GroupShuffleSplit held out by
state location), so each pair gets 5 independent balanced_accuracy values
(one per seed) instead of 1 pooled value. 4 pairs x 5 seeds x 2 campaigns
= 40 individual balanced-accuracy fits total.
"""
import os
import sys

import numpy as np
import pandas as pd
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

CAMPAIGNS = {
    "no_decoy": {
        "rotation ON, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"), "baseline", "reward_modulated"),
        "rotation ON, LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"), "baseline_lc", "reward_modulated_lc"),
        "rotation OFF, no LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle"), "baseline", "reward_modulated"),
        "rotation OFF, LC": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_lc"), "baseline_lc", "reward_modulated_lc"),
    },
    "decoy": {
        "rotation ON, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"), "baseline", "reward_modulated"),
        "rotation ON, LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"), "baseline_lc", "reward_modulated_lc"),
        "rotation OFF, no LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_decoytile"), "baseline", "reward_modulated"),
        "rotation OFF, LC": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_lc_decoytile"), "baseline_lc", "reward_modulated_lc"),
    },
}


def load_seed_population(campaign_root, baseline_cond, rm_cond, seed):
    frames = []
    for cond in (baseline_cond, rm_cond):
        path = os.path.join(campaign_root, f"seed_{seed}", cond, "allenvs_place_cells.csv")
        df = pd.read_csv(path)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    rm = df[df["condition"] == rm_cond]
    bl = df[df["condition"] == baseline_cond]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    rm_control = rm[rm["is_control_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    bl_control = bl[bl["is_control_landmark"] == 1].copy()
    rm_real["group"], rm_control["group"] = "rm_real", "rm_control"
    bl_real["group"], bl_control["group"] = "bl_real", "bl_control"
    pop = pd.concat([rm_real, rm_control, bl_real, bl_control], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def fit_eval_seed(pop):
    theta_cols = get_feature_columns_by_scale(pop)["Theta"]
    X = pop[theta_cols].to_numpy(dtype="float64")
    y = pop["has_value"].to_numpy()
    location_id = pop["group"] + "_" + pop["env_id"].astype(str) + "_" + pop["state_id"].astype(str)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(np.arange(len(pop)), y, groups=location_id))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    X_train_f, X_test_f, _ = _drop_low_variance(X_train, X_test, verbose=False)
    scaler = StandardScaler().fit(X_train_f)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)
    preds = clf.predict(scaler.transform(X_test_f))
    probs = clf.predict_proba(scaler.transform(X_test_f))[:, 1]

    return {
        "accuracy": accuracy_score(y_test, preds),
        "balanced_accuracy": balanced_accuracy_score(y_test, preds),
        "auc": roc_auc_score(y_test, probs),
        "n_test": len(test_idx),
    }


def main():
    all_rows = []
    for campaign_name, pairs in CAMPAIGNS.items():
        for pair_label, (root, bl_cond, rm_cond) in pairs.items():
            for seed in SEEDS:
                pop = load_seed_population(root, bl_cond, rm_cond, seed)
                metrics = fit_eval_seed(pop)
                row = {"campaign": campaign_name, "pair": pair_label, "seed": seed, **metrics}
                all_rows.append(row)
                print(f"[{campaign_name} | {pair_label} | seed={seed}] "
                      f"acc={metrics['accuracy']:.3f} bal_acc={metrics['balanced_accuracy']:.3f} "
                      f"auc={metrics['auc']:.3f} n_test={metrics['n_test']}")

    df = pd.DataFrame(all_rows)

    print(f"\n{'=' * 70}\nPER PAIR, per campaign: mean +/- std / variance across 5 seeds\n{'=' * 70}")
    grouped = df.groupby(["campaign", "pair"])["balanced_accuracy"].agg(["mean", "std", "var"])
    grouped_acc = df.groupby(["campaign", "pair"])["accuracy"].agg(["mean", "std", "var"])
    print("-- balanced_accuracy --")
    print(grouped.round(4).to_string())
    print("\n-- accuracy --")
    print(grouped_acc.round(4).to_string())

    print(f"\n{'=' * 70}\nOVERALL per campaign (pooled across the 4 pairs x 5 seeds = 20 fits each)\n{'=' * 70}")
    overall = df.groupby("campaign")[["accuracy", "balanced_accuracy", "auc"]].agg(["mean", "std", "var"])
    print(overall.round(4).to_string())

    out_path = os.path.join(os.path.dirname(__file__), "results_has_value_perseed_variance.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
