"""Does the live TD value signal stay linearly decodable from TEM's internal
recurrent state (g_inf, p_inf) as a function of how many steps have passed
since the agent last touched a landmark, and does this differ between `rm`
(value, no LC) and `rm_lc` (value + LC)?

Motivation: `rm_lc`'s zero-shot reward-localization advantage collapses
completely when the live value signal is disabled (TEM_DISABLE_VALUE=1),
even though `rm`'s trained weights are otherwise the same kind of object
(see check_value_pullback_sqsparse.py / experiment_changes.md's "value-lesion"
entry). That rules out "it's baked into the weights" and confirms the LIVE
signal does the work - but doesn't say WHY LC lets the network use that
signal so much better than value alone (rm: ~0% zero-shot vs rm_lc: ~21%,
despite BOTH receiving the exact same injected scalar at the exact same
steps). This script tests one candidate mechanism: maybe LC gating helps
the hippocampal/entorhinal state actually RETAIN a clean, linearly-readable
trace of which landmark was last touched (and its value) over subsequent
steps, while non-LC training lets that trace get diluted/overwritten by
intervening non-landmark observations' own Hebbian writes.

IMPORTANT CAVEAT discovered while designing this (keep in mind when reading
results): the value scalar is NOT a one-off pulse that could simply decay.
`held_landmark` is sticky (same id persists until the NEXT landmark is
touched), and `_value_for_history()` recomputes a fresh `v` from
`td.V[held_landmark]` for EVERY step, including steps far from the landmark
itself. So the raw INPUT fed into x_c's value channel never goes away - it
is identical whether the agent is 1 step or 11 steps past the landmark.
Any decodability "decay" found here therefore cannot be explained by "the
input faded" - it would have to come from a difference in how the trained
weights PROCESS/MAINTAIN that (always-available) input into g_inf/p_inf as
a function of distance from the landmark observation itself. A flat,
near-ceiling decodability-vs-lag curve in BOTH conditions would mean the
architecture just mechanically reads the live input into g/p every step
regardless of distance - in which case the real bottleneck for zero-shot
reward localization must be something else (e.g. spatial generalization of
that value to the REWARD position specifically, not raw availability of
value in g/p broadly), and that is itself a useful, honestly-reported
negative result for this particular hypothesis.

Design
------
Load the pre_shift_checkpoint (already fully trained, no shift involved -
this script never shifts anything), run WARMUP_EPISODES of real
agent.update() training to rebuild Hebbian/TD/optimizer state (same
rationale as inspect_raw_predictions_sqsparse.py - checkpoints only persist
weights/config, not that transient run-state), then PROBE_EPISODES more
while logging, for every (episode, rollout-step, env) sample:
  - held_landmark id (0=far, 1=near) from agent.held_landmark_history
  - lag = number of consecutive prior steps (this one inclusive) this same
    id has been held (0 = the landmark-touch step itself)
  - v_t = the exact scalar agent._value_for_history() computed for that
    step (what actually got written into x_c's value channel)
  - g_inf, p_inf (agent.last_forward[step].g_inf/.p_inf, concatenated
    across frequency modules) - TEM's own internal state for that step

Then, per (seed, cond, lag bin), fit a linear probe (Ridge) decoding v_t
from g_inf and from p_inf separately, train/test split by episode so
within-episode step correlation can't leak, and report R^2 by lag.
"""
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
from loop_square_sparse_setup import (  # noqa: E402
    BATCH_SIZE, LOOP_START, SQUARE_LOOP, build_square_env_agent,
    pick_control_states, place_loop_objects,
)
from neuralplayground.agents.whittington_2020_extras import (  # noqa: E402
    whittington_2020_parameters as parameters,
)

CHECKPOINTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_loop_finetune\checkpoints"
OUT_DIR = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_value_decoding"
SEEDS = [42, 7, 1, 2, 3]
CONDS = ["rm", "rm_lc"]
WARMUP_EPISODES = 300
PROBE_EPISODES = 200
TRAIN_FRAC = 0.7          # episode-level split, not row-level - avoids within-episode leakage
TRAJECTORY_SEED = 42
MAX_LAG_FOR_REPORT = 11   # near landmark (id=1) can be held for up to ~11 steps before switching


def run_collect(seed, cond):
    save_path = os.path.join(CHECKPOINTS, f"seed_{seed}", cond, "pre_shift_checkpoint")
    cfg = build_square_env_agent(save_path)
    env, agent = cfg["env"], cfg["agent"]
    agent.tem.train()
    n_rollout = agent.pars["n_rollout"]
    n_p_list = agent.pars["n_p"]
    n_g_list = agent.pars["n_g"]
    agent.pars = parameters.rescale_schedule_for_train_it(agent.pars, WARMUP_EPISODES + PROBE_EPISODES + 1)

    random.seed(TRAJECTORY_SEED)
    np.random.seed(TRAJECTORY_SEED)
    obs, state = env.reset(random_state=False, custom_state=list(LOOP_START))
    control_states = pick_control_states(cfg["non_value_states"], random)
    place_loop_objects(env, cfg, control_states)
    obs = [env.environments[j].make_object_observation(np.array(LOOP_START)) for j in range(BATCH_SIZE)]

    loop_idx = 0

    def run_episode():
        nonlocal obs, loop_idx
        while agent.n_walk < n_rollout:
            actions = agent.batch_act(obs)
            loop_action = SQUARE_LOOP[loop_idx % len(SQUARE_LOOP)]
            env0_state_pre = obs[0][0]
            for i in range(BATCH_SIZE):
                actions[i] = loop_action
                agent.prev_actions[i] = loop_action
            obs, state, reward = env.step(actions, normalize_step=True)
            if obs[0][0] != env0_state_pre:
                loop_idx += 1
        try:
            agent.update()
        except RuntimeError as e:
            if "does not require grad" in str(e):
                return False
            raise
        return True

    print(f"\n=== [{cond} seed={seed}] warming up {WARMUP_EPISODES} episodes ===", flush=True)
    for ep in range(1, WARMUP_EPISODES + 1):
        run_episode()
        if ep % 100 == 0:
            print(f"  warmup ep {ep}/{WARMUP_EPISODES}", flush=True)

    current_held = [None] * BATCH_SIZE
    current_lag = [0] * BATCH_SIZE
    rows_v = []
    rows_g = []
    rows_p = []

    print(f"[{cond} seed={seed}] probing {PROBE_EPISODES} episodes ...", flush=True)
    for ep in range(1, PROBE_EPISODES + 1):
        ok = run_episode()
        if not ok:
            continue
        held_slice = agent.held_landmark_history[-n_rollout:]
        v_steps = agent._value_for_history(held_slice)
        forward_steps = agent.last_forward
        for local_i in range(n_rollout):
            g_cat = np.concatenate(
                [forward_steps[local_i].g_inf[f].detach().cpu().numpy() for f in range(len(n_g_list))], axis=-1
            )
            p_cat = np.concatenate(
                [forward_steps[local_i].p_inf[f].detach().cpu().numpy() for f in range(len(n_p_list))], axis=-1
            )
            v_vals = v_steps[local_i].detach().cpu().numpy()
            for j in range(BATCH_SIZE):
                held_id = held_slice[local_i][j]
                if held_id is None:
                    continue
                # held_landmark updates on ANY observed obj_id < n_landmarks
                # (10), not just our 2 placed cue landmarks - the loop's
                # filler slots were never decoy-tiled for this probe setup, so
                # they keep env.reset()'s random object id, which occasionally
                # lands in [0, 10) by chance. The state machine below tracks
                # the REAL held id/lag (so a stray hit correctly breaks
                # continuity even if the id reverts to 0/1 right after) - we
                # just skip RECORDING a training sample on the noise ids
                # themselves, since td.V[stray_id] is a meaningless,
                # undertrained entry we don't care about decoding.
                if current_held[j] != held_id:
                    current_held[j] = held_id
                    current_lag[j] = 0
                else:
                    current_lag[j] += 1
                if held_id not in (0, 1):
                    continue
                rows_v.append((ep, held_id, current_lag[j], float(v_vals[j])))
                rows_g.append(g_cat[j])
                rows_p.append(p_cat[j])
        if ep % 50 == 0:
            print(f"  probe ep {ep}/{PROBE_EPISODES}", flush=True)

    meta = pd.DataFrame(rows_v, columns=["episode", "held_id", "lag", "v"])
    G = np.stack(rows_g, axis=0)
    P = np.stack(rows_p, axis=0)
    return meta, G, P


def decode_identity_at_lag(meta, X, lag):
    """Logistic-regression accuracy decoding WHICH landmark (0=far, 1=near)
    was touched, from X, restricted to a single lag value, train/test split
    by episode.

    NOTE on why this replaces a "decode the value scalar, by lag" design:
    once trained, the near landmark (id=1, closest to reward) converges to
    being the MAX entry in its env's TD table essentially always, so the
    normalized v = v_t / v_max is a near-exact constant (1.0) for every
    held_id=1 sample regardless of lag - R^2 is undefined (zero target
    variance), confirmed empirically (every lag bin came back NaN). Because
    the walk is a fixed deterministic loop (no stochastic choice), lag,
    physical position, and held landmark identity are all in lockstep too -
    there's no independently-varying continuous target to decode against at
    a single lag. held_id (0 vs 1) is the one thing that still has genuine,
    non-degenerate class variation, and only at lag 0-1 (where the far
    landmark's 2-step hold hasn't yet been overtaken by the near one) is it
    class-balanced enough to decode cleanly.
    """
    mask = meta["lag"].values == lag
    sub = meta[mask].reset_index(drop=True)
    Xs = X[mask]
    if sub["held_id"].nunique() < 2:
        return {"lag": lag, "acc": np.nan, "n_train": 0, "n_test": 0, "n_class0": 0, "n_class1": 0}
    episodes = np.sort(sub["episode"].unique())
    n_train = max(1, int(len(episodes) * TRAIN_FRAC))
    train_eps = set(episodes[:n_train])
    is_train = sub["episode"].isin(train_eps).values
    y = sub["held_id"].values
    n_tr, n_te = is_train.sum(), (~is_train).sum()
    if n_tr < 20 or n_te < 10 or len(set(y[is_train])) < 2 or len(set(y[~is_train])) < 2:
        return {"lag": lag, "acc": np.nan, "n_train": int(n_tr), "n_test": int(n_te),
                "n_class0": int((y == 0).sum()), "n_class1": int((y == 1).sum())}
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(Xs[is_train], y[is_train])
    acc = model.score(Xs[~is_train], y[~is_train])
    return {"lag": lag, "acc": acc, "n_train": int(n_tr), "n_test": int(n_te),
            "n_class0": int((y == 0).sum()), "n_class1": int((y == 1).sum())}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = []
    for seed in SEEDS:
        for cond in CONDS:
            meta, G, P = run_collect(seed, cond)
            for lag in (0, 1):
                for feat_name, X in [("g_inf", G), ("p_inf", P)]:
                    row = decode_identity_at_lag(meta, X, lag)
                    row["seed"] = seed
                    row["cond"] = cond
                    row["feature"] = feat_name
                    all_rows.append(row)
            meta.to_csv(os.path.join(OUT_DIR, f"meta_seed{seed}_{cond}.csv"), index=False)

    out = pd.DataFrame(all_rows)
    out.to_csv(os.path.join(OUT_DIR, "value_identity_decoding.csv"), index=False)
    print("\nSaved value_identity_decoding.csv")
    print(out.pivot_table(index=["feature", "lag"], columns="cond", values="acc", aggfunc="mean"))


if __name__ == "__main__":
    main()
