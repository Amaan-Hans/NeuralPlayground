"""Same cross-protocol transfer test as check_randomwalk_to_loop_transfer_decoytile.py,
for the ORIGINAL (no-decoy) campaign: train has_value on random-walk training
trajectories only (allenvs_place_cells.csv, no held-out split - testing transfer
to a dataset never seen at all), freeze, apply to the loop-probe's whole-room
snapshot population (place_fields/*.csv, newly probed via the cluster job batch
submit_loop_value_decoding.py / probe_loop_value_decoding_cluster.py).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REWARD_PRED_SCRIPTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\reward_prediction\scripts"
sys.path.insert(0, REWARD_PRED_SCRIPTS)
from common_decode import _drop_low_variance, get_feature_columns_by_scale  # noqa: E402

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
LOOP_PLACE_FIELDS = os.path.join(THESIS, "loop_value_decoding_original_place_fields")
SEEDS = [42, 7, 1, 2, 3]

# label -> (random-walk campaign_root, baseline_cond, rm_cond, loop-probe label prefix)
PAIRS = {
    "rotation ON, no LC": (
        os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"),
        "baseline", "reward_modulated", "baseline", "rm",
    ),
    "rotation ON, LC": (
        os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"),
        "baseline_lc", "reward_modulated_lc", "baseline_lc", "rm_lc",
    ),
    "rotation OFF, no LC": (
        os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle"),
        "baseline", "reward_modulated", "baseline_noshuffle", "rm_noshuffle",
    ),
    "rotation OFF, LC": (
        os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_lc"),
        "baseline_lc", "reward_modulated_lc", "baseline_lc_noshuffle", "rm_lc_noshuffle",
    ),
}


def load_randomwalk_population(campaign_root, baseline_cond, rm_cond):
    frames = []
    for seed in SEEDS:
        for cond in (baseline_cond, rm_cond):
            path = os.path.join(campaign_root, f"seed_{seed}", cond, "allenvs_place_cells.csv")
            df = pd.read_csv(path)
            df["seed"] = seed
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


def load_loop_population(baseline_label, rm_label, half):
    frames = []
    for seed in SEEDS:
        for label in (baseline_label, rm_label):
            path = os.path.join(LOOP_PLACE_FIELDS, f"{label}_seed{seed}_{half}.csv")
            df = pd.read_csv(path)
            df["seed"] = seed
            df["loop_label"] = label
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    rm = df[df["loop_label"] == rm_label]
    bl = df[df["loop_label"] == baseline_label]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    rm_control = rm[rm["is_control_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    bl_control = bl[bl["is_control_landmark"] == 1].copy()
    rm_real["group"], rm_control["group"] = "rm_real", "rm_control"
    bl_real["group"], bl_control["group"] = "bl_real", "bl_control"
    return pd.concat([rm_real, rm_control, bl_real, bl_control], ignore_index=True)


def run_pair(label, campaign_root, baseline_cond, rm_cond, loop_baseline_label, loop_rm_label):
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    train_pop = load_randomwalk_population(campaign_root, baseline_cond, rm_cond)
    theta_cols = get_feature_columns_by_scale(train_pop)["Theta"]

    X_train = train_pop[theta_cols].to_numpy(dtype="float64")
    y_train = train_pop["has_value"].to_numpy()
    X_train_f, _, keep = _drop_low_variance(X_train, X_train, verbose=False)
    scaler = StandardScaler().fit(X_train_f)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)

    home_probs = clf.predict_proba(scaler.transform(X_train_f))[:, 1]
    home_preds = home_probs > 0.5
    print(f"[random-walk home, n={len(train_pop)}] in-sample predicted positive rate:")
    for g in ["rm_real", "rm_control", "bl_real", "bl_control"]:
        mask = (train_pop["group"] == g).to_numpy()
        print(f"  {g:12s} n={mask.sum():4d}  rate={home_preds[mask].mean():.3f}")

    rows = []
    for half in ("pre", "post"):
        test_pop = load_loop_population(loop_baseline_label, loop_rm_label, half)
        missing = [c for c in theta_cols if c not in test_pop.columns]
        if missing:
            print(f"  WARNING: {len(missing)} theta columns missing in loop test population (e.g. {missing[:3]})")
        X_test = test_pop[theta_cols].to_numpy(dtype="float64")
        X_test_f = X_test[:, keep]
        test_probs = clf.predict_proba(scaler.transform(X_test_f))[:, 1]
        test_preds = test_probs > 0.5

        print(f"\n[loop probe, half={half}, n={len(test_pop)}] classifier TRAINED ON RANDOM WALK ONLY, "
              f"never seen loop data:")
        for g in ["rm_real", "rm_control", "bl_real", "bl_control"]:
            mask = (test_pop["group"] == g).to_numpy()
            rate = test_preds[mask].mean() if mask.sum() else float("nan")
            prob_mean = test_probs[mask].mean() if mask.sum() else float("nan")
            print(f"  {g:12s} n={mask.sum():4d}  rate={rate:.3f}  mean P(valuable)={prob_mean:.3f}")
            rows.append({"test": label, "half": half, "group": g, "n": int(mask.sum()),
                         "predicted_positive_rate": float(rate), "mean_prob": float(prob_mean)})
    return rows


def main():
    all_rows = []
    for label, (root, bl_cond, rm_cond, loop_bl, loop_rm) in PAIRS.items():
        all_rows.extend(run_pair(label, root, bl_cond, rm_cond, loop_bl, loop_rm))

    out_df = pd.DataFrame(all_rows)
    print(f"\n{'=' * 70}\nSUMMARY (rate_rm_real / rate_bl_real by test x half)\n{'=' * 70}")
    pivot = out_df.pivot_table(index=["test", "half"], columns="group", values="predicted_positive_rate")
    pivot = pivot.reindex(columns=["rm_real", "rm_control", "bl_real", "bl_control"])
    print(pivot.round(3).to_string())

    out_path = os.path.join(os.path.dirname(__file__), "results_randomwalk_to_loop_transfer_original.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
