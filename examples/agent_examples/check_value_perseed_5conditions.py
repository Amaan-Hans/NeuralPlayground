"""Per-seed AUC for has_value decodability, random-walk (within-protocol
held-out split) AND cross-protocol transfer (fit on random-walk, test on
loop pre/post), restricted to the 3 pairs needed for the 5-condition view
(baseline_noshuffle, baseline, rm, baseline_lc, rm_lc - rotation OFF+LC and
the *_noshuffle RM side are excluded: any reward condition without
reshuffling lets control landmarks become static, uninformative cues, so
only baseline_noshuffle is kept as a reference point).

AUC (not per-group predicted-positive rate) is the summary metric here -
one threshold-independent number per fit that directly answers "how
decodable is value," without needing a breakdown into bl_real/rm_real rates.

Both campaigns, correctly labeled per the verified ground truth (checked
directly against each run's saved params.dict/arg_env_params/decoy_object_id):
  - "single_tile" = Thesis / *_ctrlshuffle25_rewardobj* (NO "_decoytile" in
    the folder name) -> decoy_object_id=30, one fixed id tiles every
    remainder state.
  - "mixed_tile" = Thesis2 / *_ctrlshuffle25_rewardobj*_decoytile -> decoy_
    object_id=None, each remainder state gets an independent random id.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

REWARD_PRED_SCRIPTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\reward_prediction\scripts"
sys.path.insert(0, REWARD_PRED_SCRIPTS)
from common_decode import SEED, _drop_low_variance, get_feature_columns_by_scale  # noqa: E402

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
SEEDS = [42, 7, 1, 2, 3]

LOOP_PLACE_FIELDS = {
    "single_tile": os.path.join(THESIS, "loop_value_decoding_original_place_fields"),
    "mixed_tile": os.path.join(THESIS2, "quantitative", "loop", "place_fields"),
}

PAIRS = {
    "single_tile": {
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
    },
    "mixed_tile": {
        "rotation ON, no LC": (
            os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"),
            "baseline", "reward_modulated", "baseline", "rm",
        ),
        "rotation ON, LC": (
            os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"),
            "baseline_lc", "reward_modulated_lc", "baseline_lc", "rm_lc",
        ),
        "rotation OFF, no LC": (
            os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_noshuffle_decoytile"),
            "baseline", "reward_modulated", "baseline_noshuffle", "rm_noshuffle",
        ),
    },
}


def build_population(df, baseline_cond, rm_cond):
    # Reals only (no rm_control/bl_control) - the control-id-range rows were
    # confirmed decorative (trivially separable from landmarks on raw
    # identity alone, see plot_permanence_confusion_baseline.py), and
    # including them let the classifier solve an easier mixed problem
    # instead of the one contrast that actually matters: bl_real vs rm_real,
    # same id-range (0-9) in both, differing only by training condition.
    rm = df[df["condition"] == rm_cond]
    bl = df[df["condition"] == baseline_cond]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    rm_real["group"] = "rm_real"
    bl_real["group"] = "bl_real"
    pop = pd.concat([rm_real, bl_real], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def load_randomwalk_seed(campaign_root, baseline_cond, rm_cond, seed):
    frames = []
    for cond in (baseline_cond, rm_cond):
        path = os.path.join(campaign_root, f"seed_{seed}", cond, "allenvs_place_cells.csv")
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    return build_population(df, baseline_cond, rm_cond)


def load_loop_seed(tile_type, loop_bl_label, loop_rm_label, seed, half):
    base = LOOP_PLACE_FIELDS[tile_type]
    frames = []
    for label in (loop_bl_label, loop_rm_label):
        path = os.path.join(base, f"{label}_seed{seed}_{half}.csv")
        df = pd.read_csv(path)
        df["loop_label"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return build_population_from_loop(df, loop_bl_label, loop_rm_label)


def build_population_from_loop(df, loop_bl_label, loop_rm_label):
    # Reals only - see build_population()'s comment for why controls are dropped.
    rm = df[df["loop_label"] == loop_rm_label]
    bl = df[df["loop_label"] == loop_bl_label]
    rm_real = rm[rm["is_landmark"] == 1].copy()
    bl_real = bl[bl["is_landmark"] == 1].copy()
    rm_real["group"] = "rm_real"
    bl_real["group"] = "bl_real"
    pop = pd.concat([rm_real, bl_real], ignore_index=True)
    pop["has_value"] = (pop["group"] == "rm_real").astype(int)
    return pop


def within_protocol_metrics(pop):
    theta_cols = get_feature_columns_by_scale(pop)["Theta"]
    X = pop[theta_cols].to_numpy(dtype="float64")
    y = pop["has_value"].to_numpy()
    location_id = pop["group"] + "_" + pop["env_id"].astype(str) + "_" + pop["state_id"].astype(str)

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
    auc = roc_auc_score(y_test, probs)

    rates = {}
    for g in ("bl_real", "rm_real"):
        mask = test_groups == g
        rates[g] = preds[mask].mean() if mask.sum() else float("nan")
    return auc, rates


def transfer_metrics(train_pop, test_pop):
    theta_cols = get_feature_columns_by_scale(train_pop)["Theta"]
    X_train = train_pop[theta_cols].to_numpy(dtype="float64")
    y_train = train_pop["has_value"].to_numpy()
    X_train_f, _, keep = _drop_low_variance(X_train, X_train, verbose=False)
    scaler = StandardScaler().fit(X_train_f)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train_f), y_train)

    missing = [c for c in theta_cols if c not in test_pop.columns]
    if missing:
        print(f"  WARNING: {len(missing)} theta cols missing in loop test pop")
    X_test = test_pop[theta_cols].to_numpy(dtype="float64")
    X_test_f = X_test[:, keep]
    probs = clf.predict_proba(scaler.transform(X_test_f))[:, 1]
    preds = probs > 0.5
    y_test = test_pop["has_value"].to_numpy()
    auc = roc_auc_score(y_test, probs)

    rates = {}
    for g in ("bl_real", "rm_real"):
        mask = (test_pop["group"] == g).to_numpy()
        rates[g] = preds[mask].mean() if mask.sum() else float("nan")
    return auc, rates


def main():
    within_rows = []
    transfer_rows = []

    for tile_type, pairs in PAIRS.items():
        for pair_label, (root, bl_cond, rm_cond, loop_bl, loop_rm) in pairs.items():
            for seed in SEEDS:
                pop = load_randomwalk_seed(root, bl_cond, rm_cond, seed)

                w_auc, w_rates = within_protocol_metrics(pop)
                within_rows.append({"tile_type": tile_type, "pair": pair_label, "seed": seed, "auc": w_auc,
                                     "bl_real_rate": w_rates["bl_real"], "rm_real_rate": w_rates["rm_real"]})
                print(f"[within  {tile_type:11s} {pair_label:20s} seed={seed}] auc={w_auc:.3f} "
                      f"bl_real={w_rates['bl_real']:.3f} rm_real={w_rates['rm_real']:.3f}")

                for half in ("pre", "post"):
                    test_pop = load_loop_seed(tile_type, loop_bl, loop_rm, seed, half)
                    t_auc, t_rates = transfer_metrics(pop, test_pop)
                    transfer_rows.append({"tile_type": tile_type, "pair": pair_label, "seed": seed,
                                           "half": half, "auc": t_auc,
                                           "bl_real_rate": t_rates["bl_real"], "rm_real_rate": t_rates["rm_real"]})
                    print(f"[transfer {tile_type:11s} {pair_label:20s} seed={seed} {half}] auc={t_auc:.3f} "
                          f"bl_real={t_rates['bl_real']:.3f} rm_real={t_rates['rm_real']:.3f}")

    within_df = pd.DataFrame(within_rows)
    transfer_df = pd.DataFrame(transfer_rows)
    out1 = os.path.join(os.path.dirname(__file__), "results_value_within_auc_perseed_5cond.csv")
    out2 = os.path.join(os.path.dirname(__file__), "results_value_transfer_auc_perseed_5cond.csv")
    within_df.to_csv(out1, index=False)
    transfer_df.to_csv(out2, index=False)
    print(f"\nSaved {out1}\nSaved {out2}")


if __name__ == "__main__":
    main()
