"""Weight-free tests for RTC guidance and delayed LIBERO execution."""

from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from openpi_mac.mlx_pi.rtc import guidance_scale
from openpi_mac.mlx_pi.rtc import guided_velocity
from openpi_mac.mlx_pi.rtc import prefix_weights
import pytest
from test_serving import _libero_obs
from test_serving import _served

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import libero_realtime


def test_paper_mask_and_clipped_scale():
    np.testing.assert_allclose(prefix_weights(6, 4, 2), [1, 1, 0.36770609, 0.07674574, 0, 0], rtol=1e-5)
    np.testing.assert_array_equal(prefix_weights(6, 2, 9), [1, 1, 0, 0, 0, 0])
    assert guidance_scale(1.0, 5) == 5
    assert guidance_scale(0.5, 5) == 2
    assert guidance_scale(0.1, 5) == 5


def test_guidance_matches_analytic_nondiagonal_vjp():
    matrix = np.array([[1.0, -0.2], [0.4, 0.3]], dtype=np.float32)
    x, y, mask = np.array([1.1, 0.5]), np.array([-1.5, 0.3]), np.array([1.0, 0.3])
    t, scale = 0.6, 3.0
    jacobian = np.eye(2) - t * matrix
    expected = matrix @ x - scale * jacobian.T @ (mask * (y - jacobian @ x))

    def velocity(a):
        return mx.array(matrix) @ a

    got = guided_velocity(velocity, mx.array(x), t, mx.array(y), mx.array(mask), scale)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-6)


def test_served_rtc_controls_overlap_and_preserves_committed_robot_actions():
    policy, _ = _served()
    obs = _libero_obs()
    noise = np.random.default_rng(5).standard_normal((1, 10, 32)).astype(np.float32)
    plain = policy.infer(obs, noise=noise)["actions"]
    previous = plain[5:].copy() + 0.25

    def infer(prior, delay, weight):
        rtc = {"previous_actions": prior, "delay": delay, "guidance_weight": weight}
        return policy.infer({**obs, "rtc": rtc}, noise=noise)["actions"]

    np.testing.assert_array_equal(infer(previous, 0, 0), plain)
    np.testing.assert_array_equal(infer(previous[:0], 2, 5), plain)
    unguided_frozen = infer(previous, 2, 0)
    np.testing.assert_array_equal(unguided_frozen[:2], previous[:2])
    np.testing.assert_array_equal(unguided_frozen[2:], plain[2:])
    guided = infer(previous, 2, 5)
    np.testing.assert_array_equal(guided[:2], previous[:2])
    assert np.isfinite(guided).all()
    assert not np.array_equal(guided[2:], plain[2:])
    with pytest.raises(ValueError, match="nonnegative integer"):
        infer(previous, -1, 5)
    with pytest.raises(ValueError, match="nonnegative"):
        infer(previous, 2, -1)


def run_controller(strategy, delay, stop_after, latency=None, *, horizon=10, stride=5, fixed_handoffs=False):
    actions, observations = [], []
    stats = {"rpc_ms": [], "delays": [], "hold_steps": 0, "stale_chunks": 0}

    def infer(obs):
        observations.append(obs)
        first = 100 * (len(observations) - 1)
        chunk = np.zeros((horizon, 7))
        chunk[:, 0] = np.arange(first, first + horizon)
        chunk[:, -1] = 1
        return {"actions": chunk}

    def step(action):
        actions.append(action)
        return len(actions) == stop_after

    def observe():
        return {"step": len(actions)}

    class MeasuredExecutor:
        def submit(self, request, obs, start):
            future = Future()
            chunk, _ = request(obs, start)
            future.set_result((chunk, latency))
            return future

    with ThreadPoolExecutor(max_workers=1) as pool:
        executor = pool if latency is None else MeasuredExecutor()
        libero_realtime.rollout(infer, observe, step, executor, strategy=strategy, delay=delay,
                               replan_steps=stride, stats=stats, fixed_handoffs=fixed_handoffs)
    return np.asarray(actions), observations, stats


def test_zero_delay_naive_matches_sync():
    sync, sync_obs, _ = run_controller("sync", 0, 12)
    naive, naive_obs, _ = run_controller("naive", 0, 12)
    np.testing.assert_array_equal(naive, sync)
    assert naive_obs == sync_obs == [{"step": 0}, {"step": 5}, {"step": 10}]


@pytest.mark.parametrize("delay", [5, 10, 15, 20])
def test_futurertc_fixed_handoffs_include_startup(delay):
    actions, obs, stats = run_controller("rtc", delay, 51, horizon=50, stride=25, fixed_handoffs=True)
    np.testing.assert_array_equal(actions[:, 0], [*range(25), *range(100 + delay, 125 + delay), 200 + delay])
    assert [o["step"] for o in obs] == [0, 25 - delay, 50 - delay]
    np.testing.assert_array_equal(obs[1]["rtc"]["previous_actions"][:, 0], np.arange(25 - delay, 50))
    np.testing.assert_array_equal(obs[2]["rtc"]["previous_actions"][:, 0], np.arange(125, 150))
    assert stats["hold_steps"] == stats["stale_chunks"] == 0


def test_alignment_and_measured_delay(monkeypatch):
    monkeypatch.setattr(libero_realtime.time, "perf_counter", lambda: 0.0)
    actions, obs, stats = run_controller("rtc", None, 12, latency=0.124)
    np.testing.assert_array_equal(actions[:, 0], [0, 1, 2, 3, 4, 5, 6, 102, 103, 104, 105, 106])
    assert [o["step"] for o in obs] == [0, 5, 10]
    np.testing.assert_array_equal(obs[1]["rtc"]["previous_actions"][:, 0], [5, 6, 7, 8, 9])
    assert obs[1]["rtc"]["delay"] == 0
    assert obs[2]["rtc"]["delay"] == 2
    assert stats["delays"][1:] == [2, 2]


@pytest.mark.parametrize(("delay", "expected", "holds", "stale"), [
    (8, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 108], 3, 0),
    (10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0, 0, 0], 6, 1),
])
def test_exhausted_buffer_uses_hold_and_drops_stale_chunks(delay, expected, holds, stale):
    actions, _, stats = run_controller("naive", delay, len(expected))
    np.testing.assert_array_equal(actions[:, 0], expected)
    np.testing.assert_array_equal(actions[:, -1], 1)
    assert stats["hold_steps"] == holds
    assert stats["stale_chunks"] == stale
