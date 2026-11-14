"""Submit probe_loop_value_decoding_cluster.py (original/no-decoy campaign's
whole-room has_value snapshot probe) to bigbatch, one job per campaign
label (8 jobs total - baseline/rm/baseline_lc/rm_lc/baseline_noshuffle/
rm_noshuffle/baseline_lc_noshuffle/rm_lc_noshuffle), each job running all 5
seeds x 2 halves for that label as its own Slurm allocation, in parallel
with the others (subject to the account's 6-concurrent-jobs cap - the
remaining jobs just queue, submitit/Slurm doesn't need special handling for
that). Mirrors submit_experiments.py's own bigbatch conventions exactly
(partition bigbatch, QoS mss_bigbatch, gres '' - this cluster's default
gpu:1 gres string fails outright, see Useful_info/PIPELINE_REBUILD_GUIDE.md).

Run this FROM the cluster (tem_env active, inside examples/agent_examples/).
Returns immediately; jobs run asynchronously. Check with `squeue -u $USER`.

Once all 8 jobs finish (confirm via squeue / log files under
experiments/submitit_logs/), run probe_loop_value_decoding_cluster.py once
more with NO env var set (plain `python probe_loop_value_decoding_cluster.py`,
can run directly - it's cheap/CPU-only once the place_fields CSVs already
exist, just a classifier fit+permutation test, not a fresh GPU probe) to
produce the final value_decoding_pre_post.csv aggregation.
"""
import os

import submitit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

LABELS = [
    "baseline", "rm", "baseline_lc", "rm_lc",
    "baseline_noshuffle", "rm_noshuffle", "baseline_lc_noshuffle", "rm_lc_noshuffle",
]


def run_one_label(label: str):
    import subprocess
    import sys
    env = os.environ.copy()
    env["TEM_PROBE_ONLY_LABEL"] = label
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(
        [sys.executable, "probe_loop_value_decoding_cluster.py"], cwd=HERE, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(f"probe_loop_value_decoding_cluster.py failed for label={label}")
    return label


def main():
    log_dir = os.path.join(REPO_ROOT, "experiments", "submitit_logs")
    os.makedirs(log_dir, exist_ok=True)

    executor = submitit.AutoExecutor(folder=log_dir, cluster="slurm")
    executor.update_parameters(
        slurm_partition="bigbatch",
        slurm_qos="mss_bigbatch",
        slurm_gres=None,  # default gpu:1 gres string fails on this cluster - omit entirely
        slurm_time=180,  # minutes; 5 seeds x 2 halves, ~260s/unit observed locally -> ~45min + headroom
        slurm_cpus_per_task=4,
        slurm_mem="16G",
        slurm_job_name="loop_value_decode",
        tasks_per_node=1,
    )

    jobs = []
    for label in LABELS:
        job = executor.submit(run_one_label, label)
        jobs.append((label, job))
        print(f"Submitted label={label} -> job id {job.job_id}")

    print(f"\n{len(jobs)} job(s) submitted. Logs: {log_dir}")
    print("Check progress with `squeue -u $USER`.")
    print("Once all finish, run `python probe_loop_value_decoding_cluster.py` "
          "(no env var) to produce the final value_decoding_pre_post.csv.")


if __name__ == "__main__":
    main()
