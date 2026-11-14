"""Short-window version of probe_loop_shift.py's model-recovery test: run
the scripted square-loop probe (mid-walk landmark/reward shift) for only
10 pre-shift + 10 post-shift episodes instead of the original 250+250,
across the 4 shuffling-enabled conditions (baseline, rm, baseline_lc, rm_lc)
x 2 tile types (single_tile, mixed_tile) x 5 seeds = 40 runs total. The
*_noshuffle conditions are deliberately excluded - consistent with every
other analysis this session, since reward training without control-landmark
reshuffling lets objects become static, non-value-dependent cues, which
isn't a meaningful "does value help" comparison.

Runs strictly sequentially (one process at a time) - this GPU cannot run 2
concurrent probe processes without a memory-pressure stall (confirmed
earlier this project).

Reporting convention (confirmed with user): run 20 total episodes per
probe (episodes 0-9 pre-shift, 10-19 post-shift), but only REPORT episodes
5-9 (last 5 pre-shift, "warmed up") and episodes 10-14 (first 5 post-shift,
immediately after the shift) - the tightest window bracketing the shift
itself. All 4 categories (landmark/control/reward/filler) are saved; the
headline recovery metric is landmark accuracy, since the approach-path
value landmarks are exactly what moves at the shift.
"""
import os
import sys

import pandas as pd

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
import probe_loop_shift as pls  # noqa: E402

# Short window, confirmed with user.
pls.N_EPISODES_TOTAL = 20
pls.SHIFT_AT_EPISODE = 10

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
SEEDS = [42, 7, 1, 2, 3]
OUT_DIR = os.path.join(AGENT_EXAMPLES_DIR, "loop_recovery_results")

# tile_type -> condition -> (campaign_root, condition_subfolder)
CAMPAIGNS = {
    "single_tile": {
        "baseline": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"), "baseline"),
        "rm": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj"), "reward_modulated"),
        "baseline_lc": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"), "baseline_lc"),
        "rm_lc": (os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc"), "reward_modulated_lc"),
    },
    "mixed_tile": {
        "baseline": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"), "baseline"),
        "rm": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile"), "reward_modulated"),
        "baseline_lc": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"), "baseline_lc"),
        "rm_lc": (os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_lc_decoytile"), "reward_modulated_lc"),
    },
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    total = sum(len(conds) for conds in CAMPAIGNS.values()) * len(SEEDS)
    done = 0
    for tile_type, conds in CAMPAIGNS.items():
        for cond, (root, sub) in conds.items():
            for seed in SEEDS:
                done += 1
                label = f"{tile_type}_{cond}_seed{seed}"
                out_path = os.path.join(OUT_DIR, f"{label}_episodes.csv")
                if os.path.exists(out_path):
                    print(f"[{done}/{total}] skip (exists): {label}")
                    continue
                save_path = os.path.join(root, f"seed_{seed}", sub)
                print(f"[{done}/{total}] running {label} ...", flush=True)
                pls.run_probe(save_path, label, OUT_DIR)

    print("\nAll runs complete. Building summary...")
    rows = []
    for tile_type, conds in CAMPAIGNS.items():
        for cond in conds:
            for seed in SEEDS:
                label = f"{tile_type}_{cond}_seed{seed}"
                df = pd.read_csv(os.path.join(OUT_DIR, f"{label}_episodes.csv"))
                pre_window = df[df.episode.between(5, 9)]
                post_window = df[df.episode.between(10, 14)]
                row = {"tile_type": tile_type, "condition": cond, "seed": seed}
                for cat in pls.CATEGORIES:
                    row[f"pre_acc_{cat}"] = pre_window[f"acc_{cat}"].mean()
                    row[f"post_acc_{cat}"] = post_window[f"acc_{cat}"].mean()
                rows.append(row)
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(OUT_DIR, "summary_pre5_post5.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved {summary_path}")
    print(summary.groupby(["tile_type", "condition"])[["pre_acc_landmark", "post_acc_landmark"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
