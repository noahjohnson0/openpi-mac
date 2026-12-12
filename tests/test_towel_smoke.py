"""Replay the external towel export contract on a real completed smoke checkpoint."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(not os.getenv("OPENPI_MAC_TOWEL_SMOKE"), reason="requires towel demos and a trained adapter")
def test_towel_export_and_saved_adapter():
    import pyarrow.parquet as pq
    from openpi_mac.mlx_pi.train.data import LeRobotDataset, resolve_data_config
    from openpi_mac.serving.norm import load_norm_stats
    from openpi_mac.serving.policy import load_served_policy

    checkpoint = Path(os.environ["OPENPI_MAC_TOWEL_SMOKE"])
    args = json.loads((checkpoint / "run.json").read_text())
    root = Path(args["dataset"])
    cfg = resolve_data_config(args["config"])
    train = LeRobotDataset(root, cfg, episodes=args["episode"], exclude=args["validation_episode"])
    val = LeRobotDataset(root, cfg, episodes=set(args["validation_episode"]))
    assert train.info["fps"] == 10
    horizon = cfg.serve.action_horizon
    joints = [*range(6), *range(7, 13)]
    states, chunks = [], []
    index = 0
    for ep in train.episodes:
        tbl = pq.read_table(ep.path, columns=["observation.state", "action"])
        state = np.array(tbl["observation.state"].to_pylist(), np.float32)
        command = np.array(tbl["action"].to_pylist(), np.float32)
        assert command.shape == state.shape == (ep.length, 14)
        # Parquet already contains next-step commands. Every target in a chunk is
        # relative to the single observation at its start, even when the tail repeats.
        rows = np.minimum(np.arange(ep.length)[:, None] + np.arange(horizon), ep.length - 1)
        expected = command[rows]
        expected[:, :, joints] -= state[:, None, joints]
        for frame in (0, ep.length - 2, ep.length - 1):
            _, got_state, got, _ = train.sample(index + frame, images=False)
            np.testing.assert_array_equal(got_state, state[frame])
            np.testing.assert_array_equal(got, expected[frame])
        states.append(state)
        chunks.append(expected)
        index += ep.length
    stats = load_norm_stats(checkpoint / "norm_stats.json")
    for name, rows in (("state", states), ("actions", chunks)):
        values = np.concatenate(rows).reshape(-1, 14)
        np.testing.assert_allclose(stats[name].mean, values.mean(0, dtype=np.float64), atol=1e-5)
        for key in ("q01", "q99"):
            assert np.isfinite(getattr(stats[name], key)).all()

    cams, state, _, prompt = val[0]
    assert set(cams) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(c.shape == (224, 224, 3) and c.dtype == np.uint8 for c in cams.values())
    policy = load_served_policy("towel_config:SERVE", args["base"], adapter=checkpoint, seed=0)
    try:
        noise = np.random.default_rng(0).standard_normal((1, horizon, 32), dtype=np.float32)
        actions = policy.infer({"high": cams["base_0_rgb"], "left_wrist": cams["left_wrist_0_rgb"],
                                "right_wrist": cams["right_wrist_0_rgb"], "state": state, "prompt": prompt},
                               noise=noise)["actions"]
        assert actions.shape == (horizon, 14)
        assert np.isfinite(actions).all()
    finally:
        policy.close()
