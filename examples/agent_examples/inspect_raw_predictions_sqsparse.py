"""Spot-check the episodes.csv accuracy numbers against the LITERAL raw
predicted-vs-actual object ids, since the original cluster run only ever
persisted aggregated per-episode accuracy/confusion counts - no raw per-step
id pairs were saved anywhere, so they've never actually been eyeballed.

Caveat: save_checkpoint() only pickles agent.tem.state_dict() (+hyper) - not
Hebbian memory, optimizer state, or the TD table. So resuming from
pre_shift_checkpoint can't byte-replay the original run's exact trajectory.
To get close to the same operating point, this re-warms Hebbian/TD/optimizer
state with WARMUP_EPISODES of real agent.update() on the unchanged pre-shift
layout (same layout the loaded TEM weights were already trained on, so this
should reconverge quickly) before applying the same apply_shift() and
printing raw ids for the first POST_EPISODES after.
"""
import os
import random
import sys

import numpy as np
import torch

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
from loop_square_sparse_setup import (  # noqa: E402
    BATCH_SIZE, LOOP_START, SQUARE_LOOP, build_square_env_agent, categorize,
    pick_control_states, place_loop_objects, apply_shift,
)
from neuralplayground.agents.whittington_2020_extras import (  # noqa: E402
    whittington_2020_parameters as parameters,
)

CHECKPOINTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_loop_finetune\checkpoints"
SEED = 42
WARMUP_EPISODES = 2500
POST_EPISODES = 10
TRAJECTORY_SEED = 42


def run(cond):
    save_path = os.path.join(CHECKPOINTS, f"seed_{SEED}", cond, "pre_shift_checkpoint")
    cfg = build_square_env_agent(save_path)
    env, agent = cfg["env"], cfg["agent"]
    agent.tem.train()
    n_rollout = agent.pars["n_rollout"]
    n_landmarks, n_special, reward_object_id = cfg["n_landmarks"], cfg["n_special"], cfg["reward_object_id"]
    agent.pars = parameters.rescale_schedule_for_train_it(agent.pars, WARMUP_EPISODES + POST_EPISODES + 1)

    random.seed(TRAJECTORY_SEED)
    np.random.seed(TRAJECTORY_SEED)
    obs, state = env.reset(random_state=False, custom_state=list(LOOP_START))
    control_states = pick_control_states(cfg["non_value_states"], random)
    place_loop_objects(env, cfg, control_states)
    obs = [env.environments[j].make_object_observation(np.array(LOOP_START)) for j in range(BATCH_SIZE)]

    loop_idx = 0
    reward_xy_pre = cfg["reward_xy"]

    def run_episode():
        nonlocal obs, loop_idx
        loop_idx_log = []
        while agent.n_walk < n_rollout:
            loop_idx_log.append(loop_idx % cfg["n_loop_states"])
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

    print(f"\n=== [{cond}] warming up {WARMUP_EPISODES} episodes on pre-shift layout ===", flush=True)
    for ep in range(1, WARMUP_EPISODES + 1):
        run_episode()
        if ep % 50 == 0:
            print(f"  warmup ep {ep}/{WARMUP_EPISODES}", flush=True)

    print(f"=== [{cond}] applying shift, then printing raw reward-position predictions ===", flush=True)
    apply_shift(env, agent, cfg)
    reward_xy_post = cfg["new_reward_xy"]
    reward_loop_idx_post = None  # computed per-step from pos_to_state match below

    for ep in range(1, POST_EPISODES + 1):
        loop_idx_log = run_episode()
        if loop_idx_log is None:
            print(f"  ep {ep}: skipped (no grad yet)")
            continue
        forward_steps = agent.last_forward
        env0 = env.environments[0]
        new_reward_sid = int(env0.pos_to_state(np.array(reward_xy_post)))
        printed = 0
        for local_i, step in enumerate(forward_steps):
            pos = (loop_idx_log[local_i] - 1) % cfg["n_loop_states"]
            x_actual = step.x.detach().cpu().numpy()
            x_pred = step.x_gen[2].detach().cpu().numpy()
            true_ids = np.argmax(x_actual, axis=-1)
            pred_ids = np.argmax(x_pred, axis=-1)
            for j in range(min(BATCH_SIZE, 3)):  # just env slots 0-2 for readability
                true_cat = categorize(int(true_ids[j]), n_landmarks, n_special, reward_object_id)
                if true_cat != "reward":
                    continue
                pred_cat = categorize(int(pred_ids[j]), n_landmarks, n_special, reward_object_id)
                print(f"  ep {ep} env{j} loop_pos={pos} true_id={true_ids[j]} (reward_object_id={reward_object_id}) "
                      f"pred_id={pred_ids[j]} true_cat=reward pred_cat={pred_cat} "
                      f"{'CORRECT' if pred_ids[j]==reward_object_id else 'WRONG'}")
                printed += 1
        if printed == 0:
            print(f"  ep {ep}: no reward-position samples in env slots 0-2 this episode")


if __name__ == "__main__":
    for cond in ["baseline", "rm_lc"]:
        run(cond)
