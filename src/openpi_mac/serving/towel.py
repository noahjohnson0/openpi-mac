"""Bimanual towel policy transforms. Joint positions are radians and gripper gaps are metres."""

import numpy as np


CAMERAS = {"high": "base_0_rgb", "left_wrist": "left_wrist_0_rgb", "right_wrist": "right_wrist_0_rgb"}
JOINTS = [*range(6), *range(7, 13)]
TASK = "fold the towel in four"


def state(obs):
    return np.asarray(obs["state"], dtype=np.float32)


def inputs(obs):
    return {slot: np.asarray(obs[key]) for key, slot in CAMERAS.items()}, state(obs)


def to_delta(state, targets):
    actions = np.array(targets, dtype=np.float32, copy=True)
    actions[..., JOINTS] -= state[JOINTS]
    return actions


def to_absolute(actions, state):
    targets = np.array(actions, dtype=np.float32, copy=True)
    targets[..., JOINTS] += state[JOINTS]
    return targets
