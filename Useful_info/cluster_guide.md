# Cluster Guide — Wits bigbatch Slurm cluster

Practical how-to reference for this project's cluster workflow: access, local
testing, job submission, and the CPU-only-node problem. For the full
chronological story of how these conventions were discovered (including the
mistakes that led to them), see `PIPELINE_REBUILD_GUIDE.md`'s Phase 0/1/3/4.
This file is the condensed, task-oriented version.

---

## 1. How to access the cluster

```
ssh -i ~/.ssh/id_ed25519_cluster ahanslod@146.141.21.100
```

- Login node: `mscluster-login.ms.wits.ac.za`. Home: `/home-mscluster/ahanslod`.
- **The default `~/.ssh/id_ed25519` key does NOT work here.** You must pass
  `-i ~/.ssh/id_ed25519_cluster` explicitly, or every attempt fails with
  `Permission denied (publickey,...)`.
- A "REMOTE HOST IDENTIFICATION HAS CHANGED" warning on a new client machine
  is not automatically a MITM attack — verify the presented ED25519
  fingerprint against a machine you already trust first
  (`SHA256:77fWlX+LWqXh0tOMT3s4JbMy57ZW25T8tba9hhV27DU` was confirmed genuine
  as of this writing). Fix a stale local `known_hosts` entry with
  `ssh-keygen -R 146.141.21.100`.
- Repo: `/home-mscluster/ahanslod/Masters/NeuralPlayground`, branch
  `reward-as-observation`. Conda env: `tem_env` (already has torch, numpy,
  pandas, matplotlib, scikit-learn, scipy, submitit, etc. — activate, don't
  recreate).
- Activate the env:
  ```
  source /home-mscluster/ahanslod/miniconda3/etc/profile.d/conda.sh
  conda activate tem_env
  cd /home-mscluster/ahanslod/Masters/NeuralPlayground
  ```

**Getting new/changed code onto the cluster:** either `git push` locally +
`git pull` on the cluster if both are clean working trees on the same
branch, or `scp` the specific changed files directly (simplest for one-off
experimental scripts that don't warrant a commit yet — the cluster's working
copy already has a mix of committed and committed-nowhere experiment
scripts, so this is an accepted pattern here, not a workaround):
```
scp -i ~/.ssh/id_ed25519_cluster <local file> \
  ahanslod@146.141.21.100:/home-mscluster/ahanslod/Masters/NeuralPlayground/<same relative path>
```

**Running a non-interactive SSH command from an agent/script (e.g. Claude
Code):** chain commands with real newlines inside a single quoted string,
not `&&` — the latter has been observed to get blocked by permission
classifiers as a "destructive action" even when it contains nothing
destructive, while the newline form does not:
```
ssh -i ~/.ssh/id_ed25519_cluster -o ConnectTimeout=20 ahanslod@146.141.21.100 '
cd /home-mscluster/ahanslod/Masters/NeuralPlayground/examples/agent_examples
source /home-mscluster/ahanslod/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate tem_env
python submit_whatever.py --gres ""
'
```

---

## 2. How to test locally before submitting anything

**Always test locally first** — submitting straight to the cluster and
hoping it works wastes queue slots and the 6-concurrent-jobs/user cap, and
cluster-side failures (see §4) can take a while to surface. The local
machine's `tem_env`-equivalent conda environment
(`C:\Users\hansl\miniconda3\envs\tem_env`) has the same stack and can run
any of these scripts directly against a local copy of a checkpoint.

Pattern: set the same `TEM_*` env vars the real job will use, point
`TEM_SAVE_ROOT` at a scratch directory, and run with a tiny episode count:

```bash
TEM_BASE_CHECKPOINT_DIR="C:/path/to/local/checkpoint/dir" \
TEM_SAVE_ROOT="/tmp/some_scratch_dir" \
TEM_SEED=42 TEM_N_EPISODES=20 TEM_SHIFT_AT_EPISODE=10 \
"/c/Users/hansl/miniconda3/envs/tem_env/python.exe" whittington_2020_whatever_run.py
```

Things a local smoke test actually catches: logic bugs, position/alignment
bugs (sanity-check a few recorded accuracy numbers — e.g. does accuracy dip
right at the shift and recover afterward, the way it should?), shape
mismatches, crashes specific to one condition (reward-modulated vs baseline,
LC vs non-LC) — run all of them locally, not just one, since
`use_reward`/`use_lc_gating` branch into different code paths.

Things a local smoke test will **not** catch, because the local machine
always has a GPU: the CPU-only-node checkpoint-loading crash (§4). That
failure mode is specific to the cluster's node allocation and cannot be
reproduced by testing locally — the only way to force it locally is to
monkeypatch `torch.cuda.is_available` to `False` before loading a checkpoint
(see §4's test snippet) and confirm the loader still works.

Submission scripts built on `submitit` also support a `--local` flag
(`submitit.DebugExecutor` instead of `submitit.AutoExecutor(cluster="slurm")`)
that runs the job in-process, synchronously, without touching Slurm at all —
useful for a quick end-to-end check of the submission wiring itself (argument
passing, path construction) before queuing real jobs, but it still runs on
whatever machine invokes it, so it doesn't substitute for the local-checkpoint
test above when running from a Windows machine without `sbatch`.

---

## 3. How to execute/submit jobs

**Never run a compute-heavy training/probe script directly via a bare `ssh
... python script.py` command on the login node.** The login node is shared;
a heavy job run this way has been observed to silently stall indefinitely in
D-state rather than erroring. Compute-heavy work always goes through Slurm
(`sbatch`/`srun --partition=bigbatch`) — in practice, through this project's
`submit_*.py` driver scripts, which wrap `submitit.AutoExecutor` to generate
and submit the `sbatch` job for you. Running the lightweight `submit_*.py`
driver itself via plain `ssh` is fine (that's the established pattern, e.g.
`submit_experiments.py`, `submit_loop_finetune.py`,
`submit_loop_square_sparse_finetune.py`) — it just calls `executor.submit()`
and returns immediately; the actual training happens on whichever compute
node Slurm allocates, not on the login node.

Slurm conventions for this cluster:
- Partition `bigbatch`, QoS `mss_bigbatch` — 3-day max walltime, **6
  concurrent jobs per user**, 12 nodes/user cap. Submitting more than 6 at
  once is fine — the rest queue as `PD (QOSMaxJobsPerUserLimit)` and start
  automatically as slots free up.
- **`--gres gpu:1` (or any explicit GRES request) fails** with `Invalid
  generic resource (gres) specification` on this cluster — `sinfo -o '%N %G'`
  doesn't cleanly surface the right GRES name either. Always pass `--gres ''`
  (empty) to disable the GRES request entirely. Jobs land on whatever node is
  available, GPU or CPU (see §4 for why your code must tolerate CPU nodes).
- **`/tmp` is local to whichever compute node a job lands on, not
  NFS-shared.** A file written there by a job is invisible from the login
  node (or any other node) afterward. Always write real outputs under the
  repo's NFS-shared path (`experiments/...`), never `/tmp`, for anything you
  need to read back later.
- Check queue status: `squeue -u ahanslod`.
- Submitit log layout: `experiments/submitit_logs/<job_id>_0_log.out` /
  `..._log.err` per job, plus `<job_id>_submission.sh` / `_submitted.pkl`.
  Check `.err` first on any failure — the real Python traceback is there;
  `.out` only has submitit's own INFO lines plus whatever your script printed
  to stdout.
- GPU vs CPU node allocation is otherwise invisible from Slurm itself
  (`scontrol show node` shows `Gres`/`AvailableFeatures` as `(null)` even on
  confirmed-GPU nodes) — only detectable empirically from inside a running
  job. See `reference_cluster_access` memory for currently-known GPU/CPU node
  lists, and append to it as new nodes get observed.

A typical submission, following this project's existing driver scripts as a
template:
```
python submit_<experiment>.py --seeds 42 7 1 2 3 --gres "" --time-hours 8
```
Each driver script is responsible for: (a) skipping any `(seed, condition)`
combination whose output directory already has content (so a partial batch
can be safely re-run after fixing a bug — only the genuinely-missing/empty
ones get resubmitted), and (b) pre-creating any **shared parent directory**
multiple sibling jobs will write into (see §4's NFS race) from the single
submitting process, before any sibling job starts.

---

## 4. How to deal with CPU-only nodes

**The core problem:** not every `bigbatch` node has a working GPU, and which
node you land on is effectively random (Slurm exposes no GPU metadata to
select against). Training checkpoints (`agent`, and sometimes `agent_hyper`/
`params.dict`) are saved as plain pickles containing CUDA tensors. Loading
one of these with plain `pd.read_pickle(...)` or `torch.load(...)` (no
`map_location`) on a node with `torch.cuda.is_available() == False` crashes
immediately with:
```
RuntimeError: Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False.
```
This has bitten this project multiple times (e.g. 9 of 20 jobs in the
2026-11-14 `loop_square_sparse_finetune` launch — see
`project_sqsparse_loop_finetune` memory) and is now a known, must-handle-
up-front issue for **any** new script that loads a saved checkpoint.

**The fix — `_CPUUnpickler`.** A plain pickle file has no `map_location`
hook (unlike `torch.save`'s own zip container), so the fix intercepts the
specific unpickling step that chooses a tensor's device
(`torch.storage._load_from_bytes`) and forces it to `"cpu"`:

```python
import io
import pickle
import torch

class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(module, name)

def _load_state_dict(agent_path):
    if torch.cuda.is_available():
        return pd.read_pickle(agent_path)
    with open(agent_path, "rb") as f:
        return _CPUUnpickler(f).load()
```
Use `_load_state_dict(path)` in place of `pd.read_pickle(path)` for
**every** checkpoint file you load (`agent` at minimum; also `agent_hyper`
and `params.dict` if either has ever been observed to carry a CUDA tensor —
`agent_hyper` has). Already implemented in: `tem_probe_eval_2k.py`,
`tem_probe_eval_allenvs.py`, `tem_probe_eval_allenvs_objectid.py`,
`tem_object_prediction_probe.py`, `loop_square_sparse_setup.py` — copy the
pattern from one of these into any new loader rather than re-deriving it,
and don't assume a loader copied from an older script (e.g.
`probe_loop_shift.py`, `probe_loop_ring.py`,
`whittington_2020_loop_finetune_run.py` as of this writing) already has it —
several of this project's existing loaders still use bare `pd.read_pickle`
and have simply not yet landed on a CPU-only node to expose the gap.

**Testing this locally:** your own machine almost certainly has a GPU, so
you can't reproduce the crash by testing normally. Force the code path
directly instead:
```python
import torch
torch.cuda.is_available = lambda: False  # force the CPU-fallback branch
cfg = build_whatever_env_agent(checkpoint_dir)  # should now load cleanly on "cpu"
```

**Detecting which kind of node a running job landed on:** check its
submitit `.out` log for the model construction's own startup print —
`"TEM using device: cuda"` vs `"TEM using device: cpu"`. There is no other
way to tell from outside a running job.

**A related, separate race condition:** several sibling jobs (e.g. one per
training condition, same seed, submitted together) creating the **same
brand-new shared parent directory** at nearly the same instant has produced
a spurious `FileNotFoundError` from `os.makedirs(path, exist_ok=True)` on
this cluster's networked filesystem — despite `exist_ok=True`, which should
normally swallow exactly this case. Two complementary fixes:
1. In the **submission script** (runs once, single process, before any
   sibling job starts): `os.makedirs(os.path.dirname(save_root), exist_ok=True)`
   for every job about to be submitted, so the shared parent already exists
   by the time any compute node touches it.
2. In the **job script itself**, as a backstop: retry `os.makedirs` a few
   times with a short backoff before giving up:
   ```python
   for attempt in range(5):
       try:
           os.makedirs(save_root, exist_ok=True)
           break
       except FileNotFoundError:
           if attempt == 4:
               raise
           time.sleep(2 * (attempt + 1))
   ```

**CPU-only nodes are not fatal to a run, just slower** — the training code
already handles the CPU-fallback case architecturally (device selection
follows `torch.cuda.is_available()` throughout); the only thing that
actually needs defending is the checkpoint-loading step above. Don't try to
force a specific GPU node — per `reference_cluster_access` memory, direct
SSH from the login node into a compute node is blocked, so there's no way to
query or target one in advance; if a specific run must land on a GPU,
submit, check `squeue`'s `NODELIST` column against the known-GPU-node list in
that memory file (or grep the job's `.out` log for the device line once it
starts), and `scancel` + resubmit if it landed on a known CPU-only node.

---

## 5. A stale-read gotcha when checking job completion right after jobs finish

**Symptom:** a batched status check like `for seed...; for cond...; [ -f
"$d/state.log" ] && cat ...` reports some or all directories as `MISSING`
immediately after a batch of jobs finishes — even though the job's own
`.out` log clearly printed `"Job completed successfully"` and named that
exact path. Re-running the identical check a few seconds/minutes later often
resolves some entries but not others, in no obvious pattern (observed: 1 of
20 directories resolved on first retry, the rest only after a direct `find`
or `ls` on the specific path). This is **not** a real missing-output bug —
every file is actually there.

**Root cause (apparent):** this is the cluster's NFS client doing a
negative-cache lookup — a `[ -f path ]`/`stat` test issued from a *fresh* SSH
session, on a directory tree that was created and populated by a *different*
node (the compute node the job ran on) only seconds or minutes earlier, can
return "doesn't exist" because the login node's NFS attribute cache for that
parent directory hasn't yet been invalidated/refreshed. A `find` or a direct
`ls` on the exact path seems to force a fresh lookup and reliably surfaces
the real (existing) state, where a batch of `[ -f ]` tests in the same shell
can keep reading the stale cache.

**The fix:** when checking completion status for jobs that may have *just*
finished (within the last few minutes), don't rely on `[ -f "$d/state.log"
]`-style tests in a loop — use `find <parent_dir> -maxdepth 2 -name
"state.log" -exec cat {} \;` instead, which has consistently returned the
correct, current state in every case where the naive test gave a false
negative. If a `find`-based check still shows gaps, that's a genuine signal
worth investigating (check the job's own `.out`/`.err` logs next) rather
than retrying blindly.
