"""Submit whittington_2020_loop_square_sparse_finetune_run.py jobs via
submitit, exactly like submit_loop_finetune.py does for the ring-loop
fine-tune. Each (seed, condition-label) pair becomes one job: loads that
seed's already-trained MIXED-TILE, rotation-ON checkpoint (from the
ctrlshuffle25_rewardobj_decoytile campaign) and continues training it on
the sparse 2-landmark square-loop structure for TEM_N_EPISODES episodes
(default 5000, shift at 2500).

Restricted to the 4 rotation-ON condition labels only (baseline, rm,
baseline_lc, rm_lc) - the noshuffle conditions are deliberately out of
scope for this campaign (consistent with every other analysis this
project has restricted to rotation-ON comparisons).

Output goes to experiments/random/seed_<seed>_loop_square_sparse_finetune/<cond_label>/ -
a brand-new tag, never collides with any existing experiment directory.

Usage
-----
    cd examples/agent_examples
    python submit_loop_square_sparse_finetune.py --seeds 42 --local   # smoke test on the cluster's own login node
    python submit_loop_square_sparse_finetune.py                       # all 5 seeds x 4 conditions = 20 jobs
"""
import argparse
import os
import subprocess
import sys

import submitit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXPERIMENTS_RANDOM = os.path.join(REPO_ROOT, "experiments", "random")

# cond_label -> (source campaign dir name under experiments/random/seed_<seed>_..., condition subdir)
# Mirrors submit_loop_finetune.py's CAMPAIGNS_DECOYTILE, restricted to the 4 rotation-ON labels.
CAMPAIGNS = {
    "baseline": ("ctrlshuffle25_rewardobj_decoytile", "baseline"),
    "rm": ("ctrlshuffle25_rewardobj_decoytile", "reward_modulated"),
    "baseline_lc": ("ctrlshuffle25_rewardobj_lc_decoytile", "baseline_lc"),
    "rm_lc": ("ctrlshuffle25_rewardobj_lc_decoytile", "reward_modulated_lc"),
}


def run_finetune_job(env_overrides: dict):
    env = os.environ.copy()
    env.update(env_overrides)
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(
        [sys.executable, "whittington_2020_loop_square_sparse_finetune_run.py"], cwd=HERE, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(f"whittington_2020_loop_square_sparse_finetune_run.py failed (env={env_overrides})")
    return env_overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1, 2, 3],
                         help="Which mixed-tile-campaign seeds to fine-tune (must already have all 4 "
                              "rotation-ON conditions trained under ctrlshuffle25_rewardobj_decoytile).")
    parser.add_argument("--conditions", nargs="+", default=None, choices=list(CAMPAIGNS))
    parser.add_argument("--n-episodes", type=int, default=5000)
    parser.add_argument("--shift-at-episode", type=int, default=2500)
    parser.add_argument("--shift-direction", type=int, default=1, choices=[1, -1],
                         help="1 = forward (original convention, onto the always-clear reserved slot); "
                              "-1 = backward. Reverse runs are saved under a separate "
                              "loop_square_sparse_finetune_reverse tag so they never collide with the "
                              "forward campaign's output.")
    parser.add_argument("--active-landmarks", default="0,1", choices=["0,1", "0", "1"],
                         help="Which value landmarks are actually placed (0=far/dist-3, 1=near/dist-1) - "
                              "the ablation lever for testing which cue drives zero-shot reward "
                              "localization. '0,1' = both (default/original), '1' = far landmark removed, "
                              "'0' = near landmark removed. Each non-default choice gets its own output "
                              "tag (_nofar / _nonear) so campaigns never collide.")
    parser.add_argument("--disable-value", action="store_true",
                         help="Lesion the live value signal (agent.use_reward=False post-load) while "
                              "keeping the rm/rm_lc checkpoint's trained weights and LC gating intact - "
                              "tests whether the zero-shot advantage needs the LIVE signal or just the "
                              "weights trained under it. Only meaningful for rm/rm_lc (baseline/baseline_lc "
                              "already have use_reward=False, so running them would be a no-op - use the "
                              "existing forward-campaign results for those instead). Saved under a "
                              "separate _novalue tag.")
    parser.add_argument("--local", action="store_true", help="Run locally (no Slurm) for a smoke test.")
    parser.add_argument("--partition", default="bigbatch")
    parser.add_argument("--qos", default="mss_bigbatch")
    parser.add_argument("--time-hours", type=float, default=8.0)
    parser.add_argument("--cpus-per-task", type=int, default=4)
    parser.add_argument("--mem-gb", type=int, default=16)
    parser.add_argument("--gres", default="")
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args()

    conditions = args.conditions or list(CAMPAIGNS.keys())
    if args.disable_value:
        conditions = [c for c in conditions if c in ("rm", "rm_lc")]
    finetune_tag = "loop_square_sparse_finetune" if args.shift_direction == 1 else "loop_square_sparse_finetune_reverse"
    ablation_suffix = {"0,1": "", "1": "_nofar", "0": "_nonear"}[args.active_landmarks]
    finetune_tag += ablation_suffix
    if args.disable_value:
        finetune_tag += "_novalue"

    log_dir = args.log_dir or os.path.join(REPO_ROOT, "experiments", "submitit_logs")
    os.makedirs(log_dir, exist_ok=True)

    if args.local:
        executor = submitit.DebugExecutor(folder=log_dir)
    else:
        executor = submitit.AutoExecutor(folder=log_dir, cluster="slurm")
        executor.update_parameters(
            slurm_partition=args.partition,
            slurm_qos=args.qos,
            slurm_gres=args.gres if args.gres else None,
            slurm_time=int(args.time_hours * 60),
            slurm_cpus_per_task=args.cpus_per_task,
            slurm_mem=f"{args.mem_gb}G",
            slurm_job_name="tem_sqsparse",
            tasks_per_node=1,
        )

    jobs = []
    for seed in args.seeds:
        for cond_label in conditions:
            campaign_dir, condition = CAMPAIGNS[cond_label]
            base_checkpoint_dir = os.path.join(EXPERIMENTS_RANDOM, f"seed_{seed}_{campaign_dir}", condition)
            save_root = os.path.join(EXPERIMENTS_RANDOM, f"seed_{seed}_{finetune_tag}", cond_label)
            # Pre-create the shared per-seed parent directory HERE, once, from
            # this single login-node process - the 4 sibling per-condition
            # jobs for the same seed otherwise all race to create it from
            # different compute nodes simultaneously, which has been observed
            # to raise a spurious FileNotFoundError from os.makedirs on this
            # cluster's networked filesystem.
            os.makedirs(os.path.dirname(save_root), exist_ok=True)
            if os.path.isdir(save_root) and os.listdir(save_root):
                print(f"skip (already has content): {save_root}")
                continue
            env_overrides = {
                "TEM_BASE_CHECKPOINT_DIR": base_checkpoint_dir,
                "TEM_SAVE_ROOT": save_root,
                "TEM_SEED": str(seed),
                "TEM_N_EPISODES": str(args.n_episodes),
                "TEM_SHIFT_AT_EPISODE": str(args.shift_at_episode),
                "TEM_SHIFT_DIRECTION": str(args.shift_direction),
                "TEM_ACTIVE_LANDMARKS": args.active_landmarks,
                "TEM_DISABLE_VALUE": "1" if args.disable_value else "0",
            }
            job = executor.submit(run_finetune_job, env_overrides)
            jobs.append((f"seed={seed} cond={cond_label}", job))
            print(f"Submitted [seed={seed} cond={cond_label}] base={base_checkpoint_dir} -> job id {job.job_id}")

    print(f"\n{len(jobs)} job(s) submitted. Logs: {log_dir}")
    if args.local:
        for label, job in jobs:
            job.result()
            print(f"  done: {label}")
    else:
        print("Jobs queued on Slurm — check progress with `squeue -u $USER`.")


if __name__ == "__main__":
    main()
