"""Cluster job: does the place-cell (p_inf) code anchored to the pre-shift
reward position remap to the new reward position after the sparse
square-loop's mid-training shift, or stay fixed to the old physical state?

One seed x one condition per job (env-var driven, same convention as
whittington_2020_loop_square_sparse_finetune_run.py). Reads ONLY the
already-finished sqsparse finetune campaign's pre_shift_checkpoint (never
writes into it) - TEM weights as of episode 2500, before the shift. Since
save_checkpoint() never persisted Hebbian memory/optimizer/TD-table state,
this re-warms them with real agent.update() training on the (unchanged)
pre-shift layout for WARMUP_EPISODES before applying the same apply_shift()
used by the real training run and continuing for POST_EPISODES more -
validated locally (seed 42, baseline/rm_lc) before this cluster submission.

Records population place-cell rate maps (mean p_inf per loop position),
averaged over a settled window immediately before the shift (PRE) and a
settled window late in the post-shift run (POST). Identifies the top-N
cells by firing rate at the pre-shift reward position ("reward cells") and
reports whether those SAME cells go on to fire at the NEW reward position
(remap_ratio) or stay firing at the OLD one (stay_ratio).

Env vars
--------
TEM_PRE_SHIFT_CHECKPOINT_DIR : path to the sqsparse finetune run's
                               pre_shift_checkpoint directory (required).
TEM_SAVE_ROOT                : output directory for this run's rate maps/summary
                               (required) - must not already exist with content.
TEM_SEED                     : trajectory seed (default 42).
TEM_COND                     : condition label, for logging/output only (default "unknown").
TEM_WARMUP_EPISODES          : default 2500.
TEM_POST_EPISODES            : default 60.
"""
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
from loop_square_sparse_setup import (  # noqa: E402
    BATCH_SIZE, LOOP_START, SQUARE_LOOP, build_square_env_agent,
    pick_control_states, place_loop_objects, apply_shift,
)
from neuralplayground.agents.whittington_2020_extras import (  # noqa: E402
    whittington_2020_parameters as parameters,
)

PRE_SHIFT_CHECKPOINT_DIR = os.environ["TEM_PRE_SHIFT_CHECKPOINT_DIR"]
SAVE_ROOT = os.environ["TEM_SAVE_ROOT"]
TRAJECTORY_SEED = int(os.environ.get("TEM_SEED", "42"))
COND = os.environ.get("TEM_COND", "unknown")
WARMUP_EPISODES = int(os.environ.get("TEM_WARMUP_EPISODES", "2500"))
POST_EPISODES = int(os.environ.get("TEM_POST_EPISODES", "60"))
PRE_RECORD = 50
POST_RECORD = 30
TOP_N = 15


def main():
    if os.path.isdir(SAVE_ROOT) and os.listdir(SAVE_ROOT):
        raise RuntimeError(f"TEM_SAVE_ROOT already has content: {SAVE_ROOT} - refusing to overwrite.")
    for attempt in range(5):
        try:
            os.makedirs(SAVE_ROOT, exist_ok=True)
            break
        except FileNotFoundError:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

    print(f"[{COND} seed={TRAJECTORY_SEED}] loading {PRE_SHIFT_CHECKPOINT_DIR}", flush=True)
    cfg = build_square_env_agent(PRE_SHIFT_CHECKPOINT_DIR)
    env, agent = cfg["env"], cfg["agent"]
    agent.tem.train()
    n_rollout = agent.pars["n_rollout"]
    n_loop_states = cfg["n_loop_states"]
    n_p_list = agent.pars["n_p"]
    total_p = sum(n_p_list)
    agent.pars = parameters.rescale_schedule_for_train_it(agent.pars, WARMUP_EPISODES + POST_EPISODES + 1)

    random.seed(TRAJECTORY_SEED)
    np.random.seed(TRAJECTORY_SEED)
    obs, state = env.reset(random_state=False, custom_state=list(LOOP_START))
    control_states = pick_control_states(cfg["non_value_states"], random)
    place_loop_objects(env, cfg, control_states)
    obs = [env.environments[j].make_object_observation(np.array(LOOP_START)) for j in range(BATCH_SIZE)]

    loop_idx = 0

    def run_episode():
        nonlocal obs, loop_idx
        loop_idx_log = []
        while agent.n_walk < n_rollout:
            loop_idx_log.append(loop_idx % n_loop_states)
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
                return None
            raise
        return loop_idx_log[-n_rollout:]

    def accumulate_rate_map(loop_idx_log, rate_sum, rate_count):
        forward_steps = agent.last_forward
        for local_i, step in enumerate(forward_steps):
            pos = (loop_idx_log[local_i] - 1) % n_loop_states
            p_vec_all = np.concatenate([step.p_inf[f].detach().cpu().numpy() for f in range(len(n_p_list))], axis=-1)
            for j in range(BATCH_SIZE):
                rate_sum[pos] += p_vec_all[j]
                rate_count[pos] += 1

    print(f"[{COND} seed={TRAJECTORY_SEED}] warming up {WARMUP_EPISODES} episodes (pre-shift layout)", flush=True)
    pre_sum = np.zeros((n_loop_states, total_p))
    pre_count = np.zeros(n_loop_states, dtype=np.int64)
    for ep in range(1, WARMUP_EPISODES + 1):
        loop_idx_log = run_episode()
        if loop_idx_log is not None and ep > WARMUP_EPISODES - PRE_RECORD:
            accumulate_rate_map(loop_idx_log, pre_sum, pre_count)
        if ep % 500 == 0:
            print(f"  [{COND} seed={TRAJECTORY_SEED}] warmup ep {ep}/{WARMUP_EPISODES}", flush=True)
    pre_map = pre_sum / np.maximum(pre_count, 1)[:, None]

    reward_pos_pre = cfg["unique_path_states"].index(cfg["reward_xy"])
    print(f"[{COND} seed={TRAJECTORY_SEED}] applying shift (old reward loop_pos={reward_pos_pre})", flush=True)
    apply_shift(env, agent, cfg)
    reward_pos_post = cfg["unique_path_states"].index(cfg["new_reward_xy"])
    print(f"[{COND} seed={TRAJECTORY_SEED}] new reward loop_pos={reward_pos_post}", flush=True)

    post_sum = np.zeros((n_loop_states, total_p))
    post_count = np.zeros(n_loop_states, dtype=np.int64)
    for ep in range(1, POST_EPISODES + 1):
        loop_idx_log = run_episode()
        if loop_idx_log is not None and ep > POST_EPISODES - POST_RECORD:
            accumulate_rate_map(loop_idx_log, post_sum, post_count)
        if ep % 20 == 0:
            print(f"  [{COND} seed={TRAJECTORY_SEED}] post-shift ep {ep}/{POST_EPISODES}", flush=True)
    post_map = post_sum / np.maximum(post_count, 1)[:, None]

    reward_cells = np.argsort(pre_map[reward_pos_pre])[::-1][:TOP_N]
    pre_at_old = pre_map[reward_pos_pre, reward_cells].mean()
    post_at_old = post_map[reward_pos_pre, reward_cells].mean()
    post_at_new = post_map[reward_pos_post, reward_cells].mean()
    pre_pop_mean_old = pre_map[reward_pos_pre].mean()
    post_pop_mean_old = post_map[reward_pos_pre].mean()
    post_pop_mean_new = post_map[reward_pos_post].mean()
    remap_ratio = float(post_at_new / pre_at_old) if pre_at_old else float("nan")
    stay_ratio = float(post_at_old / pre_at_old) if pre_at_old else float("nan")

    print(f"[{COND} seed={TRAJECTORY_SEED}] top-{TOP_N} reward cells: {reward_cells.tolist()}", flush=True)
    print(f"[{COND} seed={TRAJECTORY_SEED}] pre@old={pre_at_old:.4f} post@old={post_at_old:.4f} "
          f"post@new={post_at_new:.4f} remap_ratio={remap_ratio:.3f} stay_ratio={stay_ratio:.3f}", flush=True)

    pd.DataFrame(pre_map, columns=[f"p{i}" for i in range(total_p)]).to_csv(
        os.path.join(SAVE_ROOT, "placecell_premap.csv"), index_label="loop_pos")
    pd.DataFrame(post_map, columns=[f"p{i}" for i in range(total_p)]).to_csv(
        os.path.join(SAVE_ROOT, "placecell_postmap.csv"), index_label="loop_pos")
    pd.DataFrame([{
        "cond": COND, "seed": TRAJECTORY_SEED, "reward_pos_pre": reward_pos_pre,
        "reward_pos_post": reward_pos_post, "reward_cells": str(reward_cells.tolist()),
        "pre_at_old": pre_at_old, "post_at_old": post_at_old, "post_at_new": post_at_new,
        "pre_pop_mean_old": pre_pop_mean_old, "post_pop_mean_old": post_pop_mean_old,
        "post_pop_mean_new": post_pop_mean_new, "remap_ratio": remap_ratio, "stay_ratio": stay_ratio,
    }]).to_csv(os.path.join(SAVE_ROOT, "summary.csv"), index=False)

    with open(os.path.join(SAVE_ROOT, "state.log"), "w") as f:
        f.write("finished")
    print(f"[{COND} seed={TRAJECTORY_SEED}] Done. Results in: {SAVE_ROOT}")


if __name__ == "__main__":
    main()
