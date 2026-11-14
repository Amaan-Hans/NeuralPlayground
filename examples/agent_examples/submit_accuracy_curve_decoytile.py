"""Submit probe_accuracy_curve_decoytile_cluster.py (decoytile campaign's
x_gt object-prediction accuracy curve) to bigbatch, one job per campaign
label (8 jobs total), each running all 5 seeds for that label. Same
bigbatch conventions as submit_loop_value_decoding.py - see that file's
docstring for the full rationale.

Run this FROM the cluster (tem_env active, inside examples/agent_examples/).
Returns immediately; jobs run asynchronously. Check with `squeue -u $USER`.
No separate aggregation step needed afterward - each job's 5 CSVs are
already the final per-condition output, just like the original campaign's
accuracy_curve_results/ locally.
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
        [sys.executable, "probe_accuracy_curve_decoytile_cluster.py"], cwd=HERE, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(f"probe_accuracy_curve_decoytile_cluster.py failed for label={label}")
    return label


def main():
    log_dir = os.path.join(REPO_ROOT, "experiments", "submitit_logs")
    os.makedirs(log_dir, exist_ok=True)

    executor = submitit.AutoExecutor(folder=log_dir, cluster="slurm")
    executor.update_parameters(
        slurm_partition="bigbatch",
        slurm_qos="mss_bigbatch",
        slurm_gres=None,
        slurm_time=120,  # minutes; 5 seeds x 500 episodes each, no pre/post doubling unlike the loop probe
        slurm_cpus_per_task=4,
        slurm_mem="16G",
        slurm_job_name="acc_curve_decoytile",
        tasks_per_node=1,
    )

    jobs = []
    for label in LABELS:
        job = executor.submit(run_one_label, label)
        jobs.append((label, job))
        print(f"Submitted label={label} -> job id {job.job_id}")

    print(f"\n{len(jobs)} job(s) submitted. Logs: {log_dir}")
    print("Check progress with `squeue -u $USER`.")


if __name__ == "__main__":
    main()
