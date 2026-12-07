"""Take an already-trained mixed-tile, rotation-ON checkpoint (baseline, rm,
baseline_lc, or rm_lc from the ctrlshuffle25_rewardobj_decoytile campaign)
and continue training it - real gradient + Hebbian + TD updates via
agent.update(), not a frozen probe - on a NEW sparse square-loop structure:
all 16 envs forced to uniform 10x10 rooms, a 14-state square loop (same
shape as probe_loop_shift.py) with only 2 explicit value landmarks at fixed
distances 3 and 1 before reward (not contiguous - "value obj, random obj,
value obj, reward obj"), a reserved-open slot right after reward, and
N_LOOP_CONTROLS control landmarks scattered over the remaining loop states,
reshuffled every CONTROL_SHUFFLE_INTERVAL episodes (rotation always ON here
- this campaign's selection criterion is rotation-ON checkpoints only).

Runs TEM_N_EPISODES total (default 5000): the value block (2 landmarks +
reward) shifts FORWARD by 1 loop-state at TEM_SHIFT_AT_EPISODE (default
2500). A checkpoint is saved into <save_path>/pre_shift_checkpoint/ right
before the shift, then training continues through the shift for the
remaining episodes, ending with a final checkpoint saved into <save_path>/
itself.

Records, per episode: object-prediction accuracy by true category
(landmark/control/reward/filler), using agent.last_forward (the same
forward pass update() already computed that episode's loss from - no extra
forward pass needed). Also accumulates a pooled pre-shift and post-shift
confusion matrix. Saved as <save_path>/episodes.csv and
<save_path>/confusion_{pre,post}.csv.

Loads the trained WEIGHTS only (agent.tem.load_state_dict) - a fresh agent/
optimizer/Hebbian-memory/TD-table is constructed around them. The annealing
schedule is RESCALED to this run's own short TEM_N_EPISODES length (same
convention as whittington_2020_loop_finetune_run.py).

Never writes into TEM_BASE_CHECKPOINT_DIR - only ever reads from it.

Env vars
--------
TEM_BASE_CHECKPOINT_DIR : path to the source checkpoint to load weights from (required).
TEM_SAVE_ROOT           : output directory for this run's checkpoints/logs (required) -
                          must not already exist with content.
TEM_SEED                : trajectory seed for the loop walk / control-shuffle RNG (default 42).
TEM_N_EPISODES          : total fine-tune episodes (default 5000).
TEM_SHIFT_AT_EPISODE    : episode after which the pre-shift checkpoint is saved and the
                          value-block shift is applied (default 2500).
"""
import os
import pickle
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
from loop_square_sparse_setup import (  # noqa: E402
    BATCH_SIZE, CATEGORIES, CONTROL_SHUFFLE_INTERVAL, LOOP_START, N_LOOP_STATES, SQUARE_LOOP,
    apply_shift, build_square_env_agent, categorize, pick_control_states, place_loop_objects,
    reshuffle_loop_controls,
)
from neuralplayground.agents.whittington_2020_extras import (  # noqa: E402
    whittington_2020_parameters as parameters,
)

BASE_CHECKPOINT_DIR = os.environ["TEM_BASE_CHECKPOINT_DIR"]
SAVE_ROOT = os.environ["TEM_SAVE_ROOT"]
TRAJECTORY_SEED = int(os.environ.get("TEM_SEED", "42"))
N_EPISODES_TOTAL = int(os.environ.get("TEM_N_EPISODES", "5000"))
SHIFT_AT_EPISODE = int(os.environ.get("TEM_SHIFT_AT_EPISODE", "2500"))
SHIFT_DIRECTION = int(os.environ.get("TEM_SHIFT_DIRECTION", "1"))
ACTIVE_LANDMARKS = tuple(int(x) for x in os.environ.get("TEM_ACTIVE_LANDMARKS", "0,1").split(","))
DISABLE_VALUE = os.environ.get("TEM_DISABLE_VALUE", "0") == "1"


def save_checkpoint(agent, out_dir, src_model_file, training_dict):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "agent"), "wb") as f:
        pickle.dump(agent.tem.state_dict(), f)
    with open(os.path.join(out_dir, "agent_hyper"), "wb") as f:
        pickle.dump(agent.tem.hyper, f)
    with open(os.path.join(out_dir, "params.dict"), "wb") as f:
        pickle.dump(training_dict, f)
    shutil.copy(src_model_file, os.path.join(out_dir, "whittington_2020_model.py"))


def main():
    if os.path.isdir(SAVE_ROOT) and os.listdir(SAVE_ROOT):
        raise RuntimeError(
            f"TEM_SAVE_ROOT already has content: {SAVE_ROOT} - refusing to risk overwriting "
            f"a prior run. Use a fresh directory."
        )
    # Several sibling jobs (one per condition, same seed) race to create the
    # same brand-new parent directory at nearly the same instant - observed
    # on the cluster's networked filesystem as a spurious FileNotFoundError
    # from os.makedirs despite exist_ok=True (a transient automount/metadata
    # race, not a real missing-path problem - a short retry clears it).
    for attempt in range(5):
        try:
            os.makedirs(SAVE_ROOT, exist_ok=True)
            break
        except FileNotFoundError:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

    print(f"Loading base checkpoint from: {BASE_CHECKPOINT_DIR}", flush=True)
    cfg = build_square_env_agent(BASE_CHECKPOINT_DIR, shift_direction=SHIFT_DIRECTION, active_landmarks=ACTIVE_LANDMARKS)
    env, agent = cfg["env"], cfg["agent"]
    agent.tem.train()

    if DISABLE_VALUE:
        # Lesion the LIVE value signal while leaving everything else (trained
        # weights, LC gating, agent.td's own internal bookkeeping) untouched:
        # update()'s `if self.use_reward:` check is what decides whether
        # v_steps gets computed and appended to model_input - flipping the
        # flag post-construction skips exactly that step, so Model.inference()
        # receives v=None and x_c's dedicated trailing value dimension is
        # never overwritten (see whittington_2020_model.py's inference()
        # docstring - the two-hot identity table never populates it either,
        # so "off" means "whatever a value-naive forward pass produces
        # there", not a special zero override). batch_act()'s own TD update
        # is gated on `self.td is not None`, not on this flag, so it keeps
        # running in the background - harmless, since update() never reads
        # it once this flag is False. agent.use_lc_gating is untouched - the
        # LC gate is a structurally separate mechanism (Hebbian write-rate
        # gating, not value injection) and stays fully active.
        agent.use_reward = False
        print("TEM_DISABLE_VALUE=1: value signal lesioned (LC gating, if any, remains active)", flush=True)
    n_envs = BATCH_SIZE
    n_rollout = agent.pars["n_rollout"]
    n_landmarks, n_special = cfg["n_landmarks"], cfg["n_special"]
    reward_object_id = cfg["reward_object_id"]

    agent.pars = parameters.rescale_schedule_for_train_it(agent.pars, N_EPISODES_TOTAL)

    src_model_file = os.path.join(BASE_CHECKPOINT_DIR, "whittington_2020_model.py")
    training_dict = cfg["training_dict"]

    print(
        f"base={BASE_CHECKPOINT_DIR} save_root={SAVE_ROOT} seed={TRAJECTORY_SEED} "
        f"n_episodes={N_EPISODES_TOTAL} shift_at_episode={SHIFT_AT_EPISODE} shift_direction={SHIFT_DIRECTION} "
        f"active_landmarks={ACTIVE_LANDMARKS} disable_value={DISABLE_VALUE} n_rollout={n_rollout} "
        f"n_loop_states={N_LOOP_STATES} landmark_states={cfg['landmark_states']} reward_xy={cfg['reward_xy']} "
        f"open_xy={cfg['open_xy']} new_reward_xy={cfg['new_reward_xy']}",
        flush=True,
    )

    random.seed(TRAJECTORY_SEED)
    np.random.seed(TRAJECTORY_SEED)
    obs, state = env.reset(random_state=False, custom_state=list(LOOP_START))
    control_states = pick_control_states(cfg["non_value_states"], random)
    place_loop_objects(env, cfg, control_states)
    obs = [env.environments[j].make_object_observation(np.array(LOOP_START)) for j in range(BATCH_SIZE)]
    # Deliberately NOT resetting agent.n_walk here - see
    # whittington_2020_loop_finetune_run.py's identical comment: it starts
    # at -1 from __init__/reset(), and that off-by-one is what makes the
    # first episode's while-loop collect n_rollout+1 raw appends instead of
    # n_rollout, matching obs_history's own leading garbage placeholder
    # entry - both get dropped consistently by the same trailing
    # [-n_rollout:] slice (ours on loop_idx_log, update()'s own on
    # obs_history), so positions stay aligned even on episode 1.

    loop_idx = 0
    rows = []
    confusion = {half: {t: {p: 0 for p in CATEGORIES} for t in CATEGORIES} for half in ("pre", "post")}

    for episode in range(1, N_EPISODES_TOTAL + 1):
        half = "pre" if episode <= SHIFT_AT_EPISODE else "post"
        loop_idx_log = []
        while agent.n_walk < n_rollout:
            loop_idx_log.append(loop_idx % N_LOOP_STATES)
            actions = agent.batch_act(obs)
            loop_action = SQUARE_LOOP[loop_idx % len(SQUARE_LOOP)]
            env0_state_pre = obs[0][0]
            for i in range(n_envs):
                actions[i] = loop_action
                agent.prev_actions[i] = loop_action
            obs, state, reward = env.step(actions, normalize_step=True)
            if obs[0][0] != env0_state_pre:
                loop_idx += 1

        try:
            agent.update()
        except RuntimeError as e:
            if episode == 1 and "does not require grad" in str(e):
                print("  episode 1: first lap visits only new states (no loss term yet) - "
                      "skipping this one gradient step, continuing", flush=True)
            else:
                raise

        # Recording: agent.last_forward is the SAME forward pass update()
        # just computed the (skipped-or-not) loss from - reusing it here
        # costs nothing extra and can never drift from what training itself
        # saw, unlike a separate no_grad replay.
        loop_idx_log = loop_idx_log[-n_rollout:]
        forward_steps = agent.last_forward
        cat_correct = {c: [] for c in CATEGORIES}
        for local_i, step in enumerate(forward_steps):
            pos = (loop_idx_log[local_i] - 1) % N_LOOP_STATES
            x_actual = step.x.detach().cpu().numpy()
            x_pred = step.x_gen[2].detach().cpu().numpy()
            true_ids = np.argmax(x_actual, axis=-1)
            pred_ids = np.argmax(x_pred, axis=-1)
            for j in range(n_envs):
                true_cat = categorize(int(true_ids[j]), n_landmarks, n_special, reward_object_id)
                pred_cat = categorize(int(pred_ids[j]), n_landmarks, n_special, reward_object_id)
                cat_correct[true_cat].append(true_cat == pred_cat)
                confusion[half][true_cat][pred_cat] += 1
        rows.append({
            "episode": episode, "half": half,
            **{f"acc_{c}": (float(np.mean(cat_correct[c])) if cat_correct[c] else float("nan")) for c in CATEGORIES},
            **{f"n_{c}": len(cat_correct[c]) for c in CATEGORIES},
        })

        if episode == SHIFT_AT_EPISODE:
            print(f"  >>> saving pre_shift_checkpoint at episode {episode}, then applying shift <<<", flush=True)
            save_checkpoint(agent, os.path.join(SAVE_ROOT, "pre_shift_checkpoint"), src_model_file, training_dict)
            with open(os.path.join(SAVE_ROOT, "pre_shift_checkpoint", "episode.txt"), "w") as f:
                f.write(str(episode))
            apply_shift(env, agent, cfg)
            new_value_positions = set(cfg["shifted_landmark_states"]) | {cfg["new_reward_xy"]}
            control_states = [xy for xy in control_states if xy not in new_value_positions]

        if episode % CONTROL_SHUFFLE_INTERVAL == 0:
            pool = cfg["non_value_states_post"] if episode >= SHIFT_AT_EPISODE else cfg["non_value_states"]
            control_states = reshuffle_loop_controls(env, cfg, control_states, pool, random)

        if episode % 100 == 0 or episode == 1:
            print(f"  episode {episode}/{N_EPISODES_TOTAL} [{half}-shift]", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(SAVE_ROOT, "episodes.csv"), index=False)
    for half in ("pre", "post"):
        cm = pd.DataFrame(confusion[half]).T.reindex(index=CATEGORIES, columns=CATEGORIES)
        cm.to_csv(os.path.join(SAVE_ROOT, f"confusion_{half}.csv"))

    print("Saving final checkpoint...", flush=True)
    save_checkpoint(agent, SAVE_ROOT, src_model_file, training_dict)
    with open(os.path.join(SAVE_ROOT, "state.log"), "w") as f:
        f.write("finished")
    print(f"Done. Results in: {SAVE_ROOT}")


if __name__ == "__main__":
    main()
