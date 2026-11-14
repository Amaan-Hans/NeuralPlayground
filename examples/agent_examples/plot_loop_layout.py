"""Illustrative diagram (not a data chart) of the full 8x8 room layout for
the single-floor-tile campaign (Thesis, decoy_object_id=30, one fixed id
tiles every remainder state) vs. the mixed-tile campaign (Thesis2,
decoy_object_id=None, each remainder state gets an independently random id)
- the two campaigns this whole project's analyses compare throughout. Each
cell is colored by its object CATEGORY (value landmark / control landmark /
reward / decoy-filler) and labeled with its raw object id, so category
structure and the within-category id variation are both visible at once.

Room layouts are read from the REAL TRAINING environment construction (the
same env_class/env_params saved in params.dict that whittington_2020_run.py
actually trained with) - NOT from probe_loop_shift.py's build_loop_env_agent,
which explicitly overrides `landmark_positions` to force landmarks onto its
fixed loop path for that one probe. Checked directly against both
campaigns' saved params.dict: `landmark_positions` is None in both, so
during real training every value AND control landmark is placed by
`generate_objects()`'s weighted-random-without-replacement draw, biased
toward the reward location via `landmark_bias_scale` (=2.0 here) - randomly
placed each environment instance, not fixed on any path. Note: `.objects`
is left as uninitialized memory until `env.reset()` is called - skipping
that call silently produces garbage ids.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

AGENT_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AGENT_EXAMPLES_DIR)
import probe_loop_shift as pls  # noqa: E402 (only for .categorize())


def build_training_env(save_path, seed=None):
    """Construct the environment exactly as whittington_2020_run.py trained
    it (no landmark_positions override), then reset so .objects is
    populated. seed controls which random layout is drawn (generate_objects
    uses the `random` module, not numpy) - None reuses whatever global state
    is current, matching an arbitrary but real draw."""
    training_dict = pd.read_pickle(os.path.join(save_path, "params.dict"))
    env_params = dict(training_dict["env_params"])
    if seed is not None:
        import random
        random.seed(seed)
    env = training_dict["env_class"](**env_params)
    env.reset(random_state=True)
    return env

THESIS = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis"
THESIS2 = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2"
OUT_PATH = r"C:\Users\hansl\Desktop\Projects\Masters_research\Thesis2\quantitative\tile_layout_by_id.png"

SAVE_PATHS = {
    "single_tile": os.path.join(THESIS, "reward_modulated_experiments_ctrlshuffle25_rewardobj", "seed_42", "baseline"),
    "mixed_tile": os.path.join(THESIS2, "reward_modulated_experiments_ctrlshuffle25_rewardobj_decoytile", "seed_42", "baseline"),
}
TILE_DISPLAY = {"single_tile": "Single floor tile", "mixed_tile": "Mixed tile"}

COLOR_LANDMARK = "#0072B2"
COLOR_REWARD = "#D55E00"
COLOR_CONTROL = "#009E73"
COLOR_FILLER = "#DDDDDD"
CATEGORY_COLOR = {"landmark": COLOR_LANDMARK, "reward": COLOR_REWARD, "control": COLOR_CONTROL, "filler": COLOR_FILLER}
CATEGORY_LABEL = {"landmark": "Value landmark", "reward": "Reward", "control": "Control landmark", "filler": "Decoy / filler"}
CATEGORY_TEXT_COLOR = {"landmark": "white", "reward": "white", "control": "white", "filler": "#222222"}


def plot_floor_panel(ax, env0, n_landmarks, n_special, reward_object_id, room_w, room_d, title):
    n_states = env0.n_states
    positions = env0.xy_combination.reshape(-1, 2)
    obj_ids = np.argmax(env0.objects, axis=1)

    for s in range(n_states):
        x, y = positions[s]
        oid = int(obj_ids[s])
        cat = pls.categorize(oid, n_landmarks, n_special, reward_object_id)
        ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, facecolor=CATEGORY_COLOR[cat],
                                    edgecolor="white", linewidth=1.0, zorder=2))
        ax.text(x, y, str(oid), ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=CATEGORY_TEXT_COLOR[cat], zorder=3)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(-room_w / 2 - 0.5, room_w / 2 + 0.5)
    ax.set_ylim(-room_d / 2 - 0.5, room_d / 2 + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7), dpi=150)
    for ax, tile_type in zip(axes, ["single_tile", "mixed_tile"]):
        env = build_training_env(SAVE_PATHS[tile_type], seed=42)
        env0 = env.environments[0]
        n_special = env0.n_landmarks + env0.n_control_landmarks
        plot_floor_panel(ax, env0, env0.n_landmarks, n_special, env0.reward_object_id,
                          env0.room_width, env0.room_depth, TILE_DISPLAY[tile_type])

    legend_elems = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COLOR_LANDMARK, markersize=14, label="Value landmark")
    ]
    legend_elems += [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=CATEGORY_COLOR[c], markersize=14, label=CATEGORY_LABEL[c])
        for c in ("reward", "control", "filler")
    ]
    fig.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=4, fontsize=10.5, frameon=False)

    fig.suptitle("Object-category and id layout of the room during real training, by tiling condition",
                  fontsize=15.5, fontweight="bold", y=1.04)
    fig.text(0.5, 0.97,
              "Each cell is colored by object category and labeled with its raw object id (seed 42, baseline)\n"
              "Value + control landmarks are placed by weighted-random sampling, biased toward the reward (landmark_bias_scale=2.0) - not on any fixed path",
              ha="center", fontsize=10, color="#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.9])
    tmp_path = OUT_PATH + "_tmp.png"
    plt.savefig(tmp_path, bbox_inches="tight")
    os.replace(tmp_path, OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
