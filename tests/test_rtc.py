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
from openpi_mac.mlx_pi.runtime import lerobot_pixels
from openpi_mac.serving.norm import load_lerobot_norm_stats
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


REFERENCE = np.load(Path(__file__).parent / "data/rtc_reference.npz")


@pytest.mark.parametrize("case", range(len(REFERENCE["cases"])))
def test_sampler_matches_the_published_kinetix_implementation(case):
    """The shipped denoise loop against FlowPolicy.realtime_action on the same field, noise and prefix.

    scripts/dump_rtc_reference.py wrote the arrays. Openpi time is t = 1 - tau and its velocity is the negative.
    """
    from types import SimpleNamespace

    from openpi_mac.mlx_pi.runtime import Policy

    horizon, delay, execute, steps, beta = REFERENCE["cases"][case]
    horizon, delay, execute, steps = int(horizon), int(delay), int(execute), int(steps)
    q, r, c, p, s = (mx.array(REFERENCE[f"{name}_{horizon}"]) for name in "qrcps")

    def velocity(cache, state, x, tau, mods, **_):
        return -(p @ mx.tanh(q @ x @ r + tau * c) @ s)

    policy = SimpleNamespace(model=SimpleNamespace(velocity=velocity), _guided_expert=None, _temb=[i / steps for i in range(steps)],
                             _mods=[None] * steps, cfg=SimpleNamespace(
                                 num_steps=steps, expert_attention="plain", fused_expert_residual=False,
                                 guided_transposes=True))
    noise = mx.array(REFERENCE[f"noise_{case}"])
    plain = Policy._denoise_impl(policy, [], None, 0, None, noise)
    np.testing.assert_allclose(np.asarray(plain), REFERENCE[f"plain_{case}"], atol=2e-5)

    weights = prefix_weights(horizon, horizon - execute, delay)
    np.testing.assert_allclose(weights, REFERENCE[f"weights_{case}"], atol=2e-7)
    scales = mx.array([guidance_scale(1.0 - i / steps, beta) for i in range(steps)])
    guided = Policy._denoise_impl(policy, [], None, 0, None, noise, mx.array(REFERENCE[f"previous_{case}"]),
                                  mx.array(weights)[None, :, None], scales)
    np.testing.assert_allclose(np.asarray(guided), REFERENCE[f"guided_{case}"], atol=2e-5)
    assert np.abs(REFERENCE[f"guided_{case}"] - REFERENCE[f"plain_{case}"]).max() > 0.1


def test_lerobot_resize_uses_float_half_pixel_bilinear():
    image = np.repeat(np.array([[0, 64], [128, 255]], dtype=np.uint8)[..., None], 3, axis=-1)
    got = lerobot_pixels(image, size=4)
    np.testing.assert_allclose(got[1, 1], 2 * ((3 * 64 + 3 * 128 + 255) / (16 * 255)) - 1, atol=1e-6)
    np.testing.assert_array_equal(got[0, 0], -1)
    np.testing.assert_array_equal(got[-1, -1], 1)


def test_lerobot_stats_read_state_from_preprocessor_and_actions_from_postprocessor(tmp_path):
    import json  # noqa: PLC0415

    norm_map = {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}
    for stage, name, key, value in (
        ("pre", "normalizer", "observation.state", [1.0, 2.0]),
        ("post", "unnormalizer", "action", [3.0]),
    ):
        state_file = f"{stage}.safetensors"
        mx.save_safetensors(str(tmp_path / state_file), {f"{key}.mean": mx.array(value),
                                                      f"{key}.std": mx.ones(len(value))})
        config = {"steps": [{"registry_name": f"{name}_processor", "state_file": state_file,
                             "config": {"norm_map": norm_map}}]}
        (tmp_path / f"policy_{stage}processor.json").write_text(json.dumps(config))
    stats = load_lerobot_norm_stats(tmp_path)
    np.testing.assert_array_equal(stats["state"].mean, [1.0, 2.0])
    np.testing.assert_array_equal(stats["actions"].mean, [3.0])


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


@pytest.mark.parametrize("flags", [[], ["--tuned"], ["--kn", "expert"], ["--quant", "expert:8"]])
def test_guided_expert_matches_plain_autodiff(flags, monkeypatch):
    """The stored transposes and separate attention products change the speed of the guided step, not its result."""
    import argparse

    from openpi_mac.inference_options import add_mlx_args, parse_mlx_args, policy_from_options
    from openpi_mac.mlx_pi.config import dummy_config
    from openpi_mac.mlx_pi.model import Pi0, PrefixCache
    from openpi_mac.mlx_pi import runtime
    from openpi_mac.mlx_pi.rtc import TransposedBackward, guided_expert
    from test_serving import _Tok

    mx.random.seed(0)
    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    model = Pi0(dummy_config(dtype="float32"))
    cfg = model.cfg.expert
    monkeypatch.setattr(runtime, "PaligemmaTokenizer", lambda _: _Tok())
    policy_from_options(model, parse_mlx_args(parser, flags), False)
    expert, added = guided_expert(model.expert)
    wrapped = [type(p) is TransposedBackward for layer in expert.layers for block in (layer.self_attn, layer.mlp)
               for p in block.children().values()]
    assert all(wrapped) or flags[:1] == ["--quant"]
    assert len(added) == sum(wrapped)
    assert not any(type(p) is TransposedBackward for layer in model.expert.layers
                   for p in layer.mlp.children().values())
    key_mask = mx.array([[True] * 5 + [False] * 2])
    kv = [tuple(mx.random.normal((1, cfg.num_kv_heads, 7, cfg.head_dim)) for _ in range(2)) for _ in range(cfg.depth)]
    cache = PrefixCache(kv=kv, key_mask=key_mask, length=mx.array([5]), contiguous=True)
    x = mx.random.normal((1, model.cfg.action_horizon, model.cfg.action_dim))
    cotangent = mx.random.normal(x.shape)
    time = mx.random.normal((1, cfg.width))
    mods = model.time_modulations(time)

    def run(**options):
        (v,), (g,) = mx.vjp(lambda a: model.velocity(cache, None, a, time, mods, **options), [x], [cotangent])
        return np.asarray(v), np.asarray(g)

    for got, expected in zip(run(attention_layout="differentiable", expert=expert), run(), strict=True):
        np.testing.assert_allclose(got, expected, atol=2e-5 * max(1, np.abs(expected).max()))


def run_controller(strategy, delay, stop_after, latency=None, *, horizon=10, stride=5, fixed_handoffs=False,
                   prepare_reply=None):
    actions, observations = [], []
    stats = {"rpc_ms": [], "delays": [], "hold_steps": 0, "stale_chunks": 0}

    def infer(obs):
        observations.append(obs)
        first = 100 * (len(observations) - 1)
        chunk = np.zeros((horizon, 7))
        chunk[:, 0] = np.arange(first, first + horizon)
        chunk[:, -1] = 1
        if prepare_reply is not None:
            prepare_reply(obs, chunk)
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
    assert stats["hold_steps"] == stats["stale_chunks"] == stats["prefix_held"] == 0


@pytest.mark.parametrize("horizon", [10, 50])
def test_chunks_last_until_their_successor_whenever_a_schedule_exists(horizon):
    """d <= s <= H - d needs d <= H/2. Beyond that every chunk ends in 2d - H holds."""
    for delay in range(horizon + 1):
        for stride in {1, horizon // 2, horizon - 1}:
            actions, obs, stats = run_controller("naive", delay, 12 * horizon, horizon=horizon, stride=stride)
            starts = [o["step"] for o in obs]
            steps = set(np.diff(starts[1:]))
            if 2 * delay <= horizon:
                assert stats["hold_steps"] == 0
                assert steps == {max(delay, min(stride, horizon - delay), 1)}
            elif delay < horizon:
                assert steps == {max(delay, stride)}
                steady = actions[starts[2]:starts[-1], 0]  # holds are 0, chunk rows from the second request on are not
                assert (steady == 0).sum() == (max(delay, stride) + delay - horizon) * (len(starts) - 3)


def test_stop_and_wait_holds_for_the_delay_before_every_chunk():
    actions, obs, stats = run_controller("stop", 2, 14)
    np.testing.assert_array_equal(actions[:, 0], [0, 1, 2, 3, 4, 0, 0, 100, 101, 102, 103, 104, 0, 0])
    assert [o["step"] for o in obs] == [0, 5, 12]
    assert stats["hold_steps"] == 4 and all("rtc" not in o for o in obs)


def test_motion_separates_handoffs_from_changes_inside_a_chunk():
    motion = libero_realtime.Motion()
    for x, grip, source in ((0.0, -1, 0), (0.1, -1, 0), (0.6, 1, 1), (0.6, 1, 1), (0.0, 1, None), (0.2, 1, 2)):
        motion.command([x, 0, 0, 0, 0, 0, grip], source)
    motion.positions = [[0.0, 0, 0], [0.01, 0, 0], [0.03, 0, 0]]
    out = motion.summary()
    assert out["boundary"]["count"] == 1 and out["inside"]["count"] == 2 and out["hold"]["count"] == 2
    np.testing.assert_allclose(out["boundary"]["position_l2_sum"], 0.5)
    np.testing.assert_allclose(out["inside"]["position_l2_sum"], 0.1)
    assert out["gripper_flips"] == 1 and out["eef_jerk_rms"] is None
    np.testing.assert_allclose([out["path_m"], out["eef_accel_rms"]], [0.03, 0.01 / 0.05 ** 2])


def test_alignment_and_measured_delay(monkeypatch):
    monkeypatch.setattr(libero_realtime.time, "perf_counter", lambda: 0.0)
    actions, obs, stats = run_controller("rtc", None, 12, latency=0.124)
    np.testing.assert_array_equal(actions[:, 0], [0, 1, 2, 3, 4, 5, 6, 102, 103, 104, 105, 106])
    assert [o["step"] for o in obs] == [0, 5, 10]
    np.testing.assert_array_equal(obs[1]["rtc"]["previous_actions"][:, 0], [5, 6, 7, 8, 9])
    assert obs[1]["rtc"]["delay"] == 5
    assert obs[2]["rtc"]["delay"] == 5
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
    assert stats["prefix_held"] == 0


def test_rtc_handoff_after_hold_uses_the_executed_prefix():
    horizon, stride, delay = 20, 18, 17
    handoff = stride + delay

    def prepare_reply(obs, chunk):
        if "rtc" not in obs:
            chunk[:, -1] = np.linspace(-1, 0.75, horizon)
            return
        # Model a reply that continues from the last committed action.
        rtc = obs["rtc"]
        prior = rtc["previous_actions"]
        frozen = min(len(prior), rtc["delay"])
        chunk[:frozen] = prior[:frozen]
        chunk[frozen:] = prior[frozen - 1]

    actions, obs, stats = run_controller(
        "rtc", delay, handoff + 1, horizon=horizon, stride=stride, prepare_reply=prepare_reply,
    )
    held = np.array([0.0] * 6 + [0.75])
    np.testing.assert_array_equal(actions[handoff - 1], held)
    np.testing.assert_array_equal(actions[handoff], held)
    assert obs[1]["rtc"]["delay"] == delay
    np.testing.assert_array_equal(obs[1]["rtc"]["previous_actions"], actions[stride:handoff])
    assert stats["hold_steps"] == stats["prefix_held"] == handoff - horizon


def test_rtc_caps_forecast_and_guides_from_hold_after_stale_reply():
    def prepare_reply(obs, chunk):
        chunk[:, -1] = 0.5 if obs["step"] == 0 else -1

    actions, obs, stats = run_controller("rtc", 25, 38, horizon=20, stride=12, prepare_reply=prepare_reply)
    held = np.array([0.0] * 6 + [0.5])
    assert [o["step"] for o in obs] == [0, 12, 37]
    assert [o["rtc"]["delay"] for o in obs[1:]] == [19, 19]
    np.testing.assert_array_equal(obs[1]["rtc"]["previous_actions"], actions[12:31])
    np.testing.assert_array_equal(obs[2]["rtc"]["previous_actions"], np.tile(held, (19, 1)))
    np.testing.assert_array_equal(actions[-1], held)
    assert stats["prefix_held"] == 11 + 19
    assert stats["hold_steps"] == 18 and stats["stale_chunks"] == 1
    assert stats["delays"] == [25, 25, 25]


def test_tuned_towel_adapter_can_guide_on_fixed_prefix(tmp_path, monkeypatch):
    import argparse

    from openpi_mac.inference_options import add_mlx_args
    from openpi_mac.inference_options import policy_from_options
    from openpi_mac.mlx_pi.config import dummy_config
    from openpi_mac.mlx_pi.lora import add_adapters, save_adapter
    from openpi_mac.mlx_pi.model import Pi0
    from openpi_mac.serving.policy import CONFIGS
    from openpi_mac.serving.policy import ServedPolicy
    from test_serving import _stats
    from test_serving import _Tok

    import dataclasses
    from openpi_mac.mlx_pi import runtime

    model_cfg = dataclasses.replace(dummy_config(dtype="float32"), action_horizon=20)
    model = Pi0(model_cfg)
    weight = np.asarray(model.expert.layers[0].self_attn.q_proj.weight)
    adapter_model = Pi0(model_cfg)
    add_adapters(adapter_model, vlm=None)
    layer = adapter_model.expert.layers[0].self_attn.q_proj
    layer.lora_a = mx.full(layer.lora_a.shape, 0.02)
    layer.lora_b = mx.full(layer.lora_b.shape, 0.03)
    path = tmp_path / "adapter.safetensors"
    # Save the factors only. The base model supplies the other parameters.
    adapter_model.freeze()
    adapter_model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    save_adapter(adapter_model, path, vlm=None, expert="gemma_300m_lora",
                 training_config="towel_fold", discrete_state_input=True)
    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    args = parser.parse_args(["--tuned", "--adapter", str(path), "--steps", "2"])
    monkeypatch.setattr(runtime, "PaligemmaTokenizer", lambda _: _Tok())
    cfg = CONFIGS["towel_fold"]
    policy = policy_from_options(model, args, cfg.discrete_state_input)
    fused_q = np.asarray(model.expert.layers[0].self_attn.qkv_proj.weight)[:weight.shape[0]]
    np.testing.assert_allclose(fused_q - weight, 32 * 0.02 * 0.03, atol=1e-7)

    sp = ServedPolicy(cfg, policy, {"state": _stats(14), "actions": _stats(14)}, seed=0)
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {"high": image, "left_wrist": image, "right_wrist": image, "state": np.zeros(14, np.float32)}
    noise = np.random.default_rng(4).standard_normal((1, 20, 32)).astype(np.float32)
    plain = sp.infer(obs, noise=noise)["actions"]
    prior = plain[5:] + 0.05
    guided = sp.infer({**obs, "rtc": {"previous_actions": prior, "delay": 3}}, noise=noise)["actions"]
    assert np.isfinite(guided).all()
    np.testing.assert_array_equal(guided[:3], prior[:3])
    assert not np.array_equal(guided[3:], plain[3:])


def test_training_v1_adapter_merges_per_head_projections(tmp_path):
    import json

    from mlx.utils import tree_flatten
    from openpi_mac.mlx_pi.lora import load_adapter, merge_adapters
    from openpi_mac.mlx_pi.config import dummy_config
    from openpi_mac.mlx_pi.model import Pi0

    rng = np.random.default_rng(7)
    model = Pi0(dummy_config(dtype="float32"))
    tensors = {}
    expected = {}
    rank = 32
    for i, layer in enumerate(model.expert.layers):
        attn, mlp = layer.self_attn, layer.mlp
        for group, module, projections in (
            ("self_attn", attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for proj in projections:
                name = f"expert.layers.{i}.{group}.{proj}"
                weight = getattr(module, proj).weight
                out_dim, in_dim = weight.shape
                heads = attn.num_kv_heads if proj in ("k_proj", "v_proj") else attn.num_heads
                if proj == "o_proj":
                    ashape, bshape = (heads, in_dim // heads, rank), (heads, rank, out_dim)
                elif group == "self_attn":
                    ashape, bshape = (heads, in_dim, rank), (heads, rank, out_dim // heads)
                else:
                    ashape, bshape = (in_dim, rank), (rank, out_dim)
                a = rng.normal(0, 0.05, ashape).astype(np.float32)
                b = rng.normal(0, 0.05, bshape).astype(np.float32)
                delta = a @ b
                if proj == "o_proj":
                    delta = np.concatenate(list(delta), axis=0)
                elif group == "self_attn":
                    delta = np.concatenate(list(delta), axis=1)
                expected[name] = np.asarray(weight) + delta.T
                tensors[f"{name}.lora_a"], tensors[f"{name}.lora_b"] = mx.array(a), mx.array(b)

    tensors["action_out_proj.bias"] = mx.full((32,), 0.125)
    mx.save_safetensors(str(tmp_path / "adapter.safetensors"), tensors, metadata={
        "format": "openpi_mac.lora.v1", "training_config": "towel_fold",
        "action_horizon": str(model.cfg.action_horizon), "max_token_len": "19",
        "discrete_state_input": "true", "variants": json.dumps({"vlm": None, "expert": "gemma_300m_lora"}),
    })
    assert load_adapter(model, tmp_path) is True
    merge_adapters(model)
    weights = dict(tree_flatten(model.parameters()))
    for name, values in expected.items():
        np.testing.assert_allclose(weights[f"{name}.weight"], values, atol=1e-6)
    np.testing.assert_array_equal(model.action_out_proj.bias, 0.125)
    assert model.cfg.max_token_len == 19
    assert model._training_config == "towel_fold"


def test_rtc_eval_environment_hashes_the_policy_inputs(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import rtc_eval
    from openpi_mac.serving.policy import CONFIGS

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    stats = tmp_path / "assets" / CONFIGS["pi05_libero"].asset_id / "norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text("{}")
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"tokenizer")
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"adapter")
    monkeypatch.setattr(rtc_eval, "TOKENIZER_PATH", tokenizer)
    monkeypatch.setattr(rtc_eval.harness, "environment", lambda: {})
    monkeypatch.setattr(rtc_eval.platform, "system", lambda: "Linux")
    monkeypatch.setattr(rtc_eval.subprocess, "check_output", lambda *a, **k: "0" * 40)
    args = rtc_eval.parse_args(["timing", "--out", str(tmp_path / "out"), "--checkpoint", str(checkpoint),
                                "--norm-stats", str(tmp_path / "assets"), "--adapter", str(adapter)])
    env = rtc_eval.run_environment(args)
    assert set(env["input_assets"]) == {str(checkpoint / "model.safetensors"), str(stats), str(tokenizer), str(adapter)}


def test_rtc_eval_reruns_only_the_named_runs_of_a_phase(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import rtc_eval

    out = str(tmp_path / "out")
    full = rtc_eval.phase_runs(rtc_eval.parse_args(["fixed", "--out", out]))
    assert len(full) == 22 and full[:2] == [("libero_10", "sync", 0), ("libero_spatial", "sync", 0)]
    assert rtc_eval.phase_runs(rtc_eval.parse_args(["real", "--out", out, "--runs", "libero_spatial-rtc-wall"])) == [
        ("libero_spatial", "rtc", None)]
    picked = rtc_eval.parse_args(["fixed", "--out", out, "--runs", "libero_spatial-rtc-8", "libero_10-naive-0"])
    assert rtc_eval.phase_runs(picked) == [("libero_10", "naive", 0), ("libero_spatial", "rtc", 8)]
    for bad in (["fixed", "--out", out, "--runs", "libero_10-rtc-3"], ["smoke", "--out", out, "--runs", "libero_10-rtc-2"]):
        with pytest.raises(SystemExit):
            rtc_eval.parse_args(bad)


def test_rtc_sweep_names_every_setting_it_varies(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import rtc_eval

    args = rtc_eval.parse_args(["sweep", "--out", str(tmp_path / "out"), "--config", "pi05_libero_lerobot", "--suites",
                                "libero_10", "--sweep-delays", "0", "5", "--replan-steps", "25", "d",
                                "--guidance-weight", "10", "--steps", "5", "--action-noise", "0.1"])
    runs = rtc_eval.sweep_runs(args)
    assert [r[1:] for r in runs] == [("naive", 0, 25), ("rtc", 0, 25), ("naive", 0, 1), ("rtc", 0, 1),
                                     ("naive", 5, 25), ("rtc", 5, 25), ("naive", 5, 5), ("rtc", 5, 5)]
    assert rtc_eval.sweep_id(args, *runs[-1]) == "libero_10-h50-rtc-d5-s5-b10-n5-noise0.1"
    with pytest.raises(SystemExit):
        rtc_eval.parse_args(["sweep", "--out", "x", "--sweep-delays", "wall", "--replan-steps", "d"])


def test_rtc_pack_keeps_the_latest_attempt_and_records_the_superseded_one(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import json
    import rtc_pack

    for attempt, runs, status in (("fixed", ("libero_10-rtc-2", "libero_10-rtc-4"), "contended"),
                                  ("fixed-rerun2", ("libero_10-rtc-4",), "official"),
                                  ("fixed-rerun10", ("libero_10-rtc-2",), "official")):
        (tmp_path / attempt).mkdir()
        (tmp_path / attempt / "environment.json").write_text(json.dumps({"git_commit": attempt}))
        for run in runs:
            (tmp_path / attempt / run).mkdir()
            (tmp_path / attempt / run / "run.json").write_text(json.dumps({"measurement_status": status}))
            (tmp_path / attempt / run / "episodes.jsonl").write_text(json.dumps({"success": attempt}) + "\n")
    environments, runs, inference, superseded = rtc_pack.pack(tmp_path, "m5-max")
    assert [e["attempt"] for e in environments] == ["fixed", "fixed-rerun2", "fixed-rerun10"]
    assert [(r["run_id"], r["attempt"], r["env"]["git_commit"], r["episodes"][0]["success"]) for r in runs] == [
        ("libero_10-rtc-2", "fixed-rerun10", "fixed-rerun10", "fixed-rerun10"),
        ("libero_10-rtc-4", "fixed-rerun2", "fixed-rerun2", "fixed-rerun2")]
    assert sorted((r["run_id"], r["attempt"], r["superseded_by"]) for r in superseded) == [
        ("libero_10-rtc-2", "fixed", "fixed-rerun10"), ("libero_10-rtc-4", "fixed", "fixed-rerun2")]
    assert inference == []
