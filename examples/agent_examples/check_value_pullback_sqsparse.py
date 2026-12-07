"""Does the sparse square-loop finetune's TD(0) value head actually back
value up toward the reward, for the two reward-using conditions (rm, rm_lc)?

V is keyed by held-landmark id (see td_value_head.py's actual usage in
whittington_2020.py's batch_act(), not its own docstring, which is stale -
keys are landmark object ids, context persists across non-landmark steps).
This V is fed back into the model as a side-channel (x_c) during inference -
so if V(landmark 1, 1 state before reward) > V(landmark 0, 3 states before
reward), the agent has a real, usable, distance-graded reward-proximity
signal available to it; if V is flat/noisy/inverted, the value channel isn't
actually encoding "how close is reward" and can't be helping inference.

Checkpoints never persisted agent.td.V (same reason as check_value_pullback.py
for the ring campaign) - so this rebuilds V from scratch via a scripted walk
(agent.batch_act() + env.step(), no TEM forward, no gradient - TD(0) backup
happens inside batch_act() alone) using each run's saved TEM weights, for
both the pre-shift checkpoint (pre-shift loop layout) and the final
checkpoint (post-shift loop layout, so V has to re-learn after the move).

Runs all 5 seeds x {rm, rm_lc} x {pre, post}, reports V[landmark 1] vs
V[landmark 0] per run (does value correctly grade by distance-to-reward).
"""
import os
import random
import sys

import numpy as np
import torch

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
from loop_square_sparse_setup import (  # noqa: E402
    BATCH_SIZE, LANDMARK_DISTANCES, LOOP_START, SQUARE_LOOP, N_LOOP_STATES,
    build_square_env_agent, pick_control_states, place_loop_objects,
)

CHECKPOINTS = r"C:\Users\hansl\Desktop\Projects\Masters_research\NeuralPlayground\Thesis2\sqsparse_loop_finetune\checkpoints"
SEEDS = [42, 7, 1, 2, 3]
CONDS = ["rm", "rm_lc"]
N_EPISODES = 250
TRAJECTORY_SEED = 42


def run_value_buildup(save_path, phase, label):
    cfg = build_square_env_agent(save_path)
    env, agent = cfg["env"], cfg["agent"]
    n_rollout = agent.pars["n_rollout"]

    assert agent.use_reward and agent.td is not None, f"{label}: agent has no TD value head"

    if phase == "pre":
        landmark_states = cfg["landmark_states"]
        reward_xy = cfg["reward_xy"]
        non_value_pool = cfg["non_value_states"]
        start_xy = list(LOOP_START)
    else:
        # Use the ALREADY-shifted layout directly as "current" - we're
        # testing whether V correctly re-learns the post-shift distances,
        # not replaying the shift transition itself.
        landmark_states = cfg["shifted_landmark_states"]
        reward_xy = cfg["new_reward_xy"]
        non_value_pool = cfg["non_value_states_post"]
        start_xy = list(LOOP_START)
    cfg["landmark_states"] = landmark_states
    cfg["reward_xy"] = reward_xy
    cfg["non_value_states"] = non_value_pool
    # reward_state_ids must match the layout actually used this run.
    reward_sid0 = int(env.environments[0].pos_to_state(np.array(reward_xy)))

    random.seed(TRAJECTORY_SEED)
    np.random.seed(TRAJECTORY_SEED)
    obs, state = env.reset(random_state=False, custom_state=start_xy)
    control_states = pick_control_states(non_value_pool, random)
    place_loop_objects(env, cfg, control_states)
    for j in range(BATCH_SIZE):
        agent.reward_state_ids[j] = reward_sid0
    obs = [env.environments[j].make_object_observation(np.array(start_xy)) for j in range(BATCH_SIZE)]
    agent.n_walk = 0
    agent.obs_history, agent.walk_actions, agent.held_landmark_history = [], [], []

    loop_idx = 0
    with torch.no_grad():
        for episode in range(N_EPISODES):
            while agent.n_walk < n_rollout:
                agent.batch_act(obs)
                loop_action = SQUARE_LOOP[loop_idx % len(SQUARE_LOOP)]
                env0_state_pre = obs[0][0]
                for i in range(BATCH_SIZE):
                    agent.prev_actions[i] = loop_action
                obs, state, reward = env.step([loop_action] * BATCH_SIZE, normalize_step=True)
                if obs[0][0] != env0_state_pre:
                    loop_idx += 1
            agent.n_walk = 0
            agent.obs_history, agent.walk_actions, agent.held_landmark_history = [], [], []

    v_per_landmark = np.mean(np.stack([agent.td.V[j][:len(LANDMARK_DISTANCES)] for j in range(BATCH_SIZE)]), axis=0)
    return v_per_landmark


def main():
    rows = []
    for seed in SEEDS:
        for cond in CONDS:
            for phase, dirname in [("pre", "pre_shift_checkpoint"), ("post", "final")]:
                save_path = os.path.join(CHECKPOINTS, f"seed_{seed}", cond, dirname)
                label = f"seed={seed} cond={cond} phase={phase}"
                try:
                    v = run_value_buildup(save_path, phase, label)
                except Exception as e:
                    print(f"[{label}] FAILED: {e}", flush=True)
                    continue
                v0, v1 = v[0], v[1]
                correct_order = v1 > v0
                print(f"[{label}] V(landmark0, dist=3)={v0:.4f}  V(landmark1, dist=1)={v1:.4f}  "
                      f"{'OK closer>further' if correct_order else 'WRONG/FLAT'}", flush=True)
                rows.append({"seed": seed, "cond": cond, "phase": phase, "V_dist3": v0, "V_dist1": v1,
                             "correct_order": correct_order})

    import pandas as pd
    df = pd.DataFrame(rows)
    out_csv = os.path.join(CHECKPOINTS, "..", "value_pullback_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    print("\n=== summary: fraction of runs with correct V ordering (closer landmark > further landmark) ===")
    print(df.groupby(["cond", "phase"])["correct_order"].mean())
    print("\n=== mean V by distance ===")
    print(df.groupby(["cond", "phase"])[["V_dist3", "V_dist1"]].mean())


if __name__ == "__main__":
    main()
