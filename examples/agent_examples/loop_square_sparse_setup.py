"""Shared geometry/placement/shift machinery for the sparse-2-landmark
square-loop continued-training experiment. Modeled directly on
probe_loop_ring.py's equivalent functions (value_block, build_*_env_agent,
pick_control_states, place_*_objects, reshuffle_*_controls, apply_shift,
categorize) - same explicit, direct object-array-write design (NOT
generate_objects()'s own random sampling), just:
  - SQUARE_LOOP (14 states, same shape as probe_loop_shift.py /
    whittington_2020_loop_run.py) instead of the ring's 20-state RING_LOOP.
  - All 16 envs forced to uniform 10x10 rooms (same as the ring convention),
    so the square sits well inside the walls with margin instead of using
    this project's original varying 8-11-wide room batch.
  - Only 2 value landmarks, at FIXED distances 3 and 1 before reward (not
    contiguous - the 1 state between them, and everything else off the
    value block, is part of the general control/filler pool) - "value obj,
    random obj, value obj, reward obj" per the user's own description.
  - N_CONTROLS=4 (scaled down from the ring's 5-of-13-non-reserved (~38%)
    proportion to this loop's 10 non-reserved states: round(0.385*10)=4).
  - Reserved-open slot right after reward (never a control), so the
    mid-training shift always has clear space to move the whole block into.

Shift direction: FORWARD by 1 loop-state (continuing in the direction of
travel), matching the ring-finetune convention - arbitrary choice for a
symmetric loop, but this is the direction the reserved-open slot is
positioned for.
"""
import io
import pickle
import random

import numpy as np
import pandas as pd
import torch


class _CPUUnpickler(pickle.Unpickler):
    """Like the default Unpickler, but remaps CUDA tensor storage to CPU.

    The saved 'agent' file is a plain pickle (not torch.save's own zip
    container), so torch.load() can't parse it directly, and plain
    pickle.load (what pd.read_pickle uses) has no map_location - it fails
    outright if a tensor was saved from CUDA and the current node has no
    GPU, since tensor unpickling internally calls
    torch.storage._load_from_bytes, which defaults to the original device.
    This intercepts exactly that step and forces CPU. Same pattern already
    used by tem_probe_eval_2k.py / tem_probe_eval_allenvs.py /
    tem_probe_eval_allenvs_objectid.py / tem_object_prediction_probe.py -
    needed here too since this cluster's node allocation is GPU/CPU at
    random (see reference_cluster_access memory) and these checkpoints were
    saved from a GPU run.
    """

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(module, name)


def _load_state_dict(agent_path):
    if torch.cuda.is_available():
        return pd.read_pickle(agent_path)
    with open(agent_path, "rb") as f:
        return _CPUUnpickler(f).load()

TRAJECTORY_SEED_DEFAULT = 42
CATEGORIES = ["landmark", "control", "reward", "filler"]
BATCH_SIZE = 16
ROOM_SIZE = 10.0
REWARD_LOCATION = [3.0, 3.0]

_DOWN, _RIGHT, _UP, _LEFT = [0, -1], [1, 0], [0, 1], [-1, 0]
SQUARE_LOOP = [_DOWN] * 4 + [_RIGHT] * 3 + [_UP] * 4 + [_LEFT] * 3
LOOP_START = (-0.5, -0.5)

N_LOOP_LANDMARKS = 2        # ids 0-1, at FIXED, SPACED-OUT distances before reward (not contiguous)
LANDMARK_DISTANCES = [3, 1]  # landmark i sits at loop index (reward_idx - LANDMARK_DISTANCES[i]); id 0
                              # furthest (3 before reward), id 1 closest (1 before, immediately adjacent)
RESERVED_OPEN_OFFSET = 1    # loop index (reward_idx + 1) always kept filler/empty - the shift's clear target
N_LOOP_CONTROLS = 4         # ids 10-13 (n_landmarks + i), on a random 4 of the ~10 non-reserved loop states
CONTROL_SHUFFLE_INTERVAL = 25


def _simulate_path(start, actions, step_size=1):
    path = []
    pos = np.array(start, dtype=float)
    for a in actions:
        a = np.array(a, dtype=float)
        a_rev = np.array([0.0, -a[1]]) if a[0] == 0 else a
        norm = np.linalg.norm(a_rev)
        if norm > 0:
            a_rev = a_rev / norm
        pos = pos + step_size * a_rev
        path.append(tuple(pos))
    return path


def _nearest_state_xy(target, room_w, room_d, state_density=1):
    res_w, res_d = int(state_density * room_w), int(state_density * room_d)
    x_arr = np.linspace(-room_w / 2 + 0.5 / state_density, room_w / 2 - 0.5 / state_density, res_w)
    y_arr = np.linspace(-room_d / 2 + 0.5 / state_density, room_d / 2 - 0.5 / state_density, res_d)
    xy = np.stack(np.meshgrid(x_arr, y_arr), axis=-1).reshape(-1, 2)
    diff = np.sum((xy - np.array(target, dtype=float)) ** 2, axis=-1)
    return tuple(xy[np.argmin(diff)])


_full_path = [LOOP_START] + _simulate_path(LOOP_START, SQUARE_LOOP, step_size=1)
assert np.allclose(_full_path[-1], _full_path[0]), f"loop not closed: {_full_path[0]} vs {_full_path[-1]}"
UNIQUE_PATH_STATES = _full_path[:-1]  # 14 distinct states
N_LOOP_STATES = len(UNIQUE_PATH_STATES)

_reward_xy = _nearest_state_xy(REWARD_LOCATION, room_w=ROOM_SIZE, room_d=ROOM_SIZE)
REWARD_LOOP_IDX = next((i for i, p in enumerate(UNIQUE_PATH_STATES) if np.allclose(p, _reward_xy)), None)
assert REWARD_LOOP_IDX is not None, (
    f"Reward-adjacent state {_reward_xy} is not on the square loop path {UNIQUE_PATH_STATES} - "
    f"the loop needs repositioning so it actually reaches the reward."
)
assert np.allclose(UNIQUE_PATH_STATES[REWARD_LOOP_IDX], (2.5, 2.5)), (
    f"expected loop index {REWARD_LOOP_IDX} to be (2.5, 2.5), got {UNIQUE_PATH_STATES[REWARD_LOOP_IDX]}"
)


def value_block(reward_idx, n_loop_states):
    """The reserved loop indices for a given reward position: 2 landmark
    slots at fixed distances before it, the reward itself, and the always-
    open slot right after it. Shifting the whole block forward by 1 is just
    calling this with reward_idx+1 - every offset is relative to reward_idx,
    so the relative spacing and the new open slot both carry over."""
    landmark_indices = [(reward_idx - d) % n_loop_states for d in LANDMARK_DISTANCES]
    reserved_open_idx = (reward_idx + RESERVED_OPEN_OFFSET) % n_loop_states
    return landmark_indices, reward_idx % n_loop_states, reserved_open_idx


def _load_model_from_save(save_path):
    import importlib.util
    import os
    model_file = os.path.join(save_path, "whittington_2020_model.py")
    spec = importlib.util.spec_from_file_location("tem_model_saved_" + save_path, model_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


def build_square_env_agent(save_path, shift_direction=1, active_landmarks=(0, 1)):
    """shift_direction=1 moves the value block FORWARD by 1 loop-state (the
    original convention, onto the always-clear RESERVED_OPEN_OFFSET slot);
    shift_direction=-1 moves it BACKWARD by 1 instead. apply_shift()'s own
    logic (wipe all old value-block positions to decoy/random, then place
    the new block) handles either direction correctly without change - the
    backward direction just doesn't land its new reward on a slot that was
    deliberately kept clear, since RESERVED_OPEN_OFFSET only guarantees
    clearance on the forward side.

    active_landmarks selects which of the 2 value landmarks (0=far/dist-3,
    1=near/dist-1) actually get placed as a distinct landmark object - the
    ablation lever for testing which cue (if either) drives the zero-shot
    reward-localization effect. The landmark keeps its ORIGINAL id even when
    the other one is removed (so e.g. active_landmarks=(1,) still places the
    near landmark as object id 1, not renumbered to 0) - the id is what the
    TD value table and the network's trained weights are keyed to, so
    relabelling it would confound "cue removed" with "cue mislabelled".
    A removed landmark's loop position is folded entirely into the general
    non_value_states pool (eligible for reshuffling control-landmark
    selection, exactly like its neighbours) rather than left as inert fixed
    filler - the truest version of "this cue doesn't exist"."""
    import os
    training_dict = pd.read_pickle(os.path.join(save_path, "params.dict"))
    agent_params = dict(training_dict["agent_params"])
    env_params = dict(training_dict["env_params"])
    discrete_env_params = dict(env_params["arg_env_params"])
    state_dict = _load_state_dict(os.path.join(save_path, "agent"))
    _load_model_from_save(save_path)

    # Force all BATCH_SIZE envs to uniform ROOM_SIZE x ROOM_SIZE.
    env_params["batch_size"] = BATCH_SIZE
    env_params["arena_x_limits"] = [[-ROOM_SIZE / 2, ROOM_SIZE / 2]] * BATCH_SIZE
    env_params["arena_y_limits"] = [[-ROOM_SIZE / 2, ROOM_SIZE / 2]] * BATCH_SIZE
    env_params["arg_env_params"] = discrete_env_params
    agent_params["batch_size"] = BATCH_SIZE
    agent_params["room_widths"] = [ROOM_SIZE] * BATCH_SIZE
    agent_params["room_depths"] = [ROOM_SIZE] * BATCH_SIZE
    agent_params["state_densities"] = [1] * BATCH_SIZE

    landmark_idx_all, reward_idx, open_idx = value_block(REWARD_LOOP_IDX, N_LOOP_STATES)
    active_landmark_idx = [landmark_idx_all[i] for i in active_landmarks]
    landmark_states = [UNIQUE_PATH_STATES[i] for i in active_landmark_idx]
    reward_xy = UNIQUE_PATH_STATES[reward_idx]
    value_block_indices = set(active_landmark_idx) | {reward_idx, open_idx}
    non_value_states = [UNIQUE_PATH_STATES[i] for i in range(N_LOOP_STATES) if i not in value_block_indices]

    new_landmark_idx_all, new_reward_idx, new_open_idx = value_block(REWARD_LOOP_IDX + shift_direction, N_LOOP_STATES)
    new_active_landmark_idx = [new_landmark_idx_all[i] for i in active_landmarks]
    shifted_landmark_states = [UNIQUE_PATH_STATES[i] for i in new_active_landmark_idx]
    new_reward_xy = UNIQUE_PATH_STATES[new_reward_idx]
    new_value_block_indices = set(new_active_landmark_idx) | {new_reward_idx, new_open_idx}
    non_value_states_post = [
        UNIQUE_PATH_STATES[i] for i in range(N_LOOP_STATES) if i not in new_value_block_indices
    ]

    env = training_dict["env_class"](**env_params)
    agent = training_dict["agent_class"](**agent_params)
    agent.tem.load_state_dict(state_dict)

    n_landmarks = discrete_env_params.get("n_landmarks", 10)
    n_control_landmarks = discrete_env_params.get("n_control_landmarks", 0)
    n_special = n_landmarks + n_control_landmarks
    reward_object_id = env.environments[0].reward_object_id

    return {
        "env": env, "agent": agent, "unique_path_states": UNIQUE_PATH_STATES, "n_loop_states": N_LOOP_STATES,
        "landmark_states": landmark_states, "reward_xy": reward_xy, "non_value_states": non_value_states,
        "non_value_states_post": non_value_states_post, "open_xy": UNIQUE_PATH_STATES[open_idx],
        "shifted_landmark_states": shifted_landmark_states, "new_reward_xy": new_reward_xy,
        "n_landmarks": n_landmarks, "n_control_landmarks": n_control_landmarks, "n_special": n_special,
        "reward_object_id": reward_object_id, "training_dict": training_dict,
        "active_landmarks": list(active_landmarks),
    }


def pick_control_states(pool, rng):
    return rng.sample(pool, N_LOOP_CONTROLS)


def place_loop_objects(env, cfg, control_states):
    """Explicit landmark/reward/control placement, every env slot identical.
    MUST be called AFTER env.reset() - DiscreteObjectEnvironment.reset()
    unconditionally calls self.objects = self.generate_objects() (random
    layout), so anything written before reset() gets silently wiped out."""
    landmark_states = cfg["landmark_states"]
    reward_xy = cfg["reward_xy"]
    n_landmarks = cfg["n_landmarks"]
    reward_object_id = cfg["reward_object_id"]

    for j in range(BATCH_SIZE):
        env_j = env.environments[j]
        poss_objects = np.eye(env_j.n_objects)
        for xy in cfg["non_value_states"] + [cfg["open_xy"]]:
            sid = int(env_j.pos_to_state(np.array(xy)))
            if env_j.decoy_object_id is not None:
                env_j.objects[sid, :] = poss_objects[env_j.decoy_object_id]
        for true_id, xy in zip(cfg["active_landmarks"], landmark_states):
            sid = int(env_j.pos_to_state(np.array(xy)))
            env_j.objects[sid, :] = poss_objects[true_id]
        if reward_object_id is not None:
            reward_sid = int(env_j.pos_to_state(np.array(reward_xy)))
            env_j.objects[reward_sid, :] = poss_objects[reward_object_id]
        for i, xy in enumerate(control_states):
            sid = int(env_j.pos_to_state(np.array(xy)))
            env_j.objects[sid, :] = poss_objects[n_landmarks + i]


def reshuffle_loop_controls(env, cfg, old_control_states, pool, rng):
    new_control_states = pick_control_states(pool, rng)
    n_landmarks = cfg["n_landmarks"]

    for j in range(BATCH_SIZE):
        env_j = env.environments[j]
        poss_objects = np.eye(env_j.n_objects)
        for xy in old_control_states:
            sid = int(env_j.pos_to_state(np.array(xy)))
            if env_j.decoy_object_id is not None:
                env_j.objects[sid, :] = poss_objects[env_j.decoy_object_id]
        for i, xy in enumerate(new_control_states):
            sid = int(env_j.pos_to_state(np.array(xy)))
            env_j.objects[sid, :] = poss_objects[n_landmarks + i]
    return new_control_states


def apply_shift(env, agent, cfg):
    old_positions = list(cfg["landmark_states"]) + [cfg["reward_xy"]]
    new_landmark_positions = cfg["shifted_landmark_states"]
    new_reward_xy = cfg["new_reward_xy"]
    n_special = cfg["n_special"]

    for j in range(BATCH_SIZE):
        env_j = env.environments[j]
        poss_objects = np.eye(env_j.n_objects)
        for xy in old_positions:
            sid = int(env_j.pos_to_state(np.array(xy)))
            if env_j.decoy_object_id is not None:
                env_j.objects[sid, :] = poss_objects[env_j.decoy_object_id]
            else:
                rand = random.randint(n_special, env_j.n_objects - 1)
                while rand == env_j.reward_object_id:
                    rand = random.randint(n_special, env_j.n_objects - 1)
                env_j.objects[sid, :] = poss_objects[rand]
        for true_id, xy in zip(cfg["active_landmarks"], new_landmark_positions):
            sid = int(env_j.pos_to_state(np.array(xy)))
            env_j.objects[sid, :] = poss_objects[true_id]
        if env_j.reward_object_id is not None:
            reward_sid = int(env_j.pos_to_state(np.array(new_reward_xy)))
            env_j.objects[reward_sid, :] = poss_objects[env_j.reward_object_id]
        env_j.reward_location = list(new_reward_xy)
        agent.reward_state_ids[j] = int(env_j.pos_to_state(np.array(new_reward_xy)))


def snapshot_loop_categories(env, cfg, n_landmarks, n_special, reward_object_id):
    env0 = env.environments[0]
    cats = []
    for xy in cfg["unique_path_states"]:
        sid = int(env0.pos_to_state(np.array(xy)))
        obj_id = int(np.argmax(env0.objects[sid]))
        cats.append(categorize(obj_id, n_landmarks, n_special, reward_object_id))
    return cats


def categorize(obj_id, n_landmarks, n_special, reward_object_id):
    if reward_object_id is not None and obj_id == reward_object_id:
        return "reward"
    if obj_id < n_landmarks:
        return "landmark"
    if obj_id < n_special:
        return "control"
    return "filler"
