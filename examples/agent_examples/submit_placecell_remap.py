"""Submit whittington_2020_placecell_remap_run.py jobs via submitit - the
full suite, all 4 rotation-ON conditions (baseline, rm, baseline_lc, rm_lc)
x 5 seeds = 20 jobs. Each reads that seed/condition's already-finished
sqsparse finetune campaign's pre_shift_checkpoint (never writes into it) and
checks whether the place cells tuned to the pre-shift reward position remap
to the new reward position after the shift.

Validated locally first (seed 42, baseline + rm_lc, 2500 warmup + 60
post-shift episodes) - both showed genuine remapping (same top-15 cells
reactivate at the new reward position, not just a different population
taking over). This submits the same script to the cluster to cover all 5
seeds x all 4 conditions.

Usage
-----
    cd examples/agent_examples
    python submit_placecell_remap.py --gres "" --time-hours 8
"""
import argparse
import os
import subprocess
import sys

import submitit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXPERIMENTS_RANDOM = os.path.join(REPO_ROOT, "experiments", "random")

# cond_label -> (source finetune campaign dir name, condition subdir) - same
# mapping submit_loop_square_sparse_finetune.py used, since we're reading
# ITS output (pre_shift_checkpoint) as input here.
FINETUNE_TAG = "loop_square_sparse_finetune"
CONDITIONS = ["baseline", "rm", "baseline_lc", "rm_lc"]


def run_remap_job(env_overrides: dict):
    env = os.environ.copy()
    env.update(env_overrides)
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(
        [sys.executable, "whittington_2020_placecell_remap_run.py"], cwd=HERE, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(f"whittington_2020_placecell_remap_run.py failed (env={env_overrides})")
    return env_overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1, 2, 3])
    parser.add_argument("--conditions", nargs="+", default=None, choices=CONDITIONS)
    parser.add_argument("--warmup-episodes", type=int, default=2500)
    parser.add_argument("--post-episodes", type=int, default=60)
    parser.add_argument("--local", action="store_true", help="Run locally (no Slurm) for a smoke test.")
    parser.add_argument("--partition", default="bigbatch")
    parser.add_argument("--qos", default="mss_bigbatch")
    parser.add_argument("--time-hours", type=float, default=8.0)
    parser.add_argument("--cpus-per-task", type=int, default=4)
    parser.add_argument("--mem-gb", type=int, default=16)
    parser.add_argument("--gres", default="")
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args()

    conditions = args.conditions or CONDITIONS
    remap_tag = "loop_square_sparse_placecell_remap"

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
            slurm_job_name="tem_remap",
            tasks_per_node=1,
        )

    jobs = []
    for seed in args.seeds:
        for cond_label in conditions:
            pre_shift_dir = os.path.join(
                EXPERIMENTS_RANDOM, f"seed_{seed}_{FINETUNE_TAG}", cond_label, "pre_shift_checkpoint"
            )
            if not os.path.isdir(pre_shift_dir):
                print(f"SKIP [seed={seed} cond={cond_label}]: no pre_shift_checkpoint at {pre_shift_dir}")
                continue
            save_root = os.path.join(EXPERIMENTS_RANDOM, f"seed_{seed}_{remap_tag}", cond_label)
            # Pre-create the shared per-seed parent directory once from this
            # single login-node process - same NFS-race fix as
            # submit_loop_square_sparse_finetune.py (4 sibling condition jobs
            # for the same seed otherwise race to create it simultaneously).
            os.makedirs(os.path.dirname(save_root), exist_ok=True)
            if os.path.isdir(save_root) and os.listdir(save_root):
                print(f"skip (already has content): {save_root}")
                continue
            env_overrides = {
                "TEM_PRE_SHIFT_CHECKPOINT_DIR": pre_shift_dir,
                "TEM_SAVE_ROOT": save_root,
                "TEM_SEED": str(seed),
                "TEM_COND": cond_label,
                "TEM_WARMUP_EPISODES": str(args.warmup_episodes),
                "TEM_POST_EPISODES": str(args.post_episodes),
            }
            job = executor.submit(run_remap_job, env_overrides)
            jobs.append((f"seed={seed} cond={cond_label}", job))
            print(f"Submitted [seed={seed} cond={cond_label}] -> job id {job.job_id}")

    print(f"\n{len(jobs)} job(s) submitted. Logs: {log_dir}")
    if args.local:
        for label, job in jobs:
            job.result()
            print(f"  done: {label}")
    else:
        print("Jobs queued on Slurm — check progress with `squeue -u $USER`.")


if __name__ == "__main__":
    main()
