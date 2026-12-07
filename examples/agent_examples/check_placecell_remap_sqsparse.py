"""Do the place cells (p_inf) that fire at the reward position before the
shift remap to fire at the NEW reward position afterward, or stay anchored
to the old physical location?

Same warmup protocol validated in inspect_raw_predictions_sqsparse.py (real
agent.update() training from the pre_shift_checkpoint's TEM weights, since
Hebbian memory/optimizer/TD state were never persisted) - 2500 pre-shift
episodes to reach steady state, then real post-shift episodes. Instead of
reading raw object-id predictions, this accumulates agent.last_forward's
step.p_inf (list of per-frequency-module place-cell tensors, concatenated)
into a per-loop-position rate map, averaged over a settled window:
  - PRE map: last PRE_RECORD episodes before the shift.
  - POST map: last POST_RECORD episodes of the post-shift run (after
    POST_EPISODES - POST_RECORD transient episodes to let things resettle).

"Reward cells" = the top N cells by firing rate at the pre-shift reward
position, identified from the PRE map alone. We then check those SAME cell
indices' firing rate at the OLD reward position (post-shift) vs the NEW
reward position (post-shift) - true remapping means high at NEW, nearly
silent at OLD; no remapping means they stay locked to OLD; a third option
(replaced, not moved) would show BOTH roughly as weak post-shift at this
specific cell selection, with some OTHER cells taking over the new position.
"""
import os
import random
import sys

import numpy as np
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

CHECKPOINTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_loop_finetune\checkpoints"
OUT_DIR = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_loop_finetune"
SEED = 42
WARMUP_EPISODES = 2500
PRE_RECORD = 50     # average the pre-shift map over the last 50 warmup episodes
POST_EPISODES = 60
POST_RECORD = 30    # average the post-shift map over the last 30 of those 60
TRAJECTORY_SEED = 42
TOP_N = 15


def run(cond):
    save_path = os.path.join(CHECKPOINTS, f"seed_{SEED}", cond, "pre_shift_checkpoint")
    cfg = build_square_env_agent(save_path)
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

    print(f"\n=== [{cond}] warming up {WARMUP_EPISODES} episodes (pre-shift layout) ===", flush=True)
    pre_sum = np.zeros((n_loop_states, total_p))
    pre_count = np.zeros(n_loop_states, dtype=np.int64)
    for ep in range(1, WARMUP_EPISODES + 1):
        loop_idx_log = run_episode()
        if loop_idx_log is not None and ep > WARMUP_EPISODES - PRE_RECORD:
            accumulate_rate_map(loop_idx_log, pre_sum, pre_count)
        if ep % 500 == 0:
            print(f"  warmup ep {ep}/{WARMUP_EPISODES}", flush=True)
    pre_map = pre_sum / np.maximum(pre_count, 1)[:, None]

    reward_pos_pre = cfg["unique_path_states"].index(cfg["reward_xy"])
    print(f"[{cond}] applying shift (old reward loop_pos={reward_pos_pre}) ...", flush=True)
    apply_shift(env, agent, cfg)
    reward_pos_post = cfg["unique_path_states"].index(cfg["new_reward_xy"])
    print(f"[{cond}] new reward loop_pos={reward_pos_post}", flush=True)

    post_sum = np.zeros((n_loop_states, total_p))
    post_count = np.zeros(n_loop_states, dtype=np.int64)
    for ep in range(1, POST_EPISODES + 1):
        loop_idx_log = run_episode()
        if loop_idx_log is not None and ep > POST_EPISODES - POST_RECORD:
            accumulate_rate_map(loop_idx_log, post_sum, post_count)
        if ep % 20 == 0:
            print(f"  post-shift ep {ep}/{POST_EPISODES}", flush=True)
    post_map = post_sum / np.maximum(post_count, 1)[:, None]

    reward_cells = np.argsort(pre_map[reward_pos_pre])[::-1][:TOP_N]
    pre_at_old = pre_map[reward_pos_pre, reward_cells].mean()
    post_at_old = post_map[reward_pos_pre, reward_cells].mean()
    post_at_new = post_map[reward_pos_post, reward_cells].mean()
    pre_pop_mean_old = pre_map[reward_pos_pre].mean()
    post_pop_mean_old = post_map[reward_pos_pre].mean()
    post_pop_mean_new = post_map[reward_pos_post].mean()

    print(f"\n[{cond}] top-{TOP_N} 'reward cells' (by pre-shift firing at old reward pos {reward_pos_pre}):")
    print(f"  cell indices: {reward_cells.tolist()}")
    print(f"  mean rate PRE  @ old pos {reward_pos_pre}: {pre_at_old:.4f}  (population mean there: {pre_pop_mean_old:.4f})")
    print(f"  mean rate POST @ old pos {reward_pos_pre}: {post_at_old:.4f}  (population mean there: {post_pop_mean_old:.4f})")
    print(f"  mean rate POST @ new pos {reward_pos_post}: {post_at_new:.4f}  (population mean there: {post_pop_mean_new:.4f})")
    remap_ratio = post_at_new / pre_at_old if pre_at_old else np.nan
    stay_ratio = post_at_old / pre_at_old if pre_at_old else np.nan
    print(f"  remap_ratio (post@new / pre@old) = {remap_ratio:.3f}   stay_ratio (post@old / pre@old) = {stay_ratio:.3f}")

    import pandas as pd
    pd.DataFrame(pre_map, columns=[f"p{i}" for i in range(total_p)]).to_csv(
        os.path.join(OUT_DIR, f"placecell_premap_{cond}_seed{SEED}.csv"), index_label="loop_pos")
    pd.DataFrame(post_map, columns=[f"p{i}" for i in range(total_p)]).to_csv(
        os.path.join(OUT_DIR, f"placecell_postmap_{cond}_seed{SEED}.csv"), index_label="loop_pos")

    return {
        "cond": cond, "reward_pos_pre": reward_pos_pre, "reward_pos_post": reward_pos_post,
        "reward_cells": reward_cells.tolist(), "pre_at_old": pre_at_old, "post_at_old": post_at_old,
        "post_at_new": post_at_new, "pre_pop_mean_old": pre_pop_mean_old,
        "post_pop_mean_old": post_pop_mean_old, "post_pop_mean_new": post_pop_mean_new,
        "remap_ratio": remap_ratio, "stay_ratio": stay_ratio,
    }


if __name__ == "__main__":
    import pandas as pd
    results = [run(cond) for cond in ["baseline", "rm_lc"]]
    pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "placecell_remap_summary.csv"), index=False)
    print("\nSaved placecell_remap_summary.csv")
