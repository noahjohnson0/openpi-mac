"""Serving layer tests that need no checkpoint: wire format, normalization, transforms, server."""

import asyncio
import dataclasses
import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from openpi_mac.mlx_pi.config import dummy_config
from openpi_mac.mlx_pi.model import Pi0
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import PolicyConfig
from openpi_mac.serving import wire
from openpi_mac.serving.norm import NormStats
from openpi_mac.serving.norm import load_norm_stats
from openpi_mac.serving.norm import normalize
from openpi_mac.serving.norm import unnormalize
from openpi_mac.serving.policy import CONFIGS
from openpi_mac.serving.policy import ServedPolicy
import pytest

OPENPI = Path(__file__).resolve().parents[1] / "third_party/openpi"


def _openpi_msgpack():
    path = OPENPI / "packages/openpi-client/src/openpi_client/msgpack_numpy.py"
    spec = importlib.util.spec_from_file_location("openpi_msgpack_numpy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wire_is_byte_compatible_with_openpi_client():
    ref = _openpi_msgpack()
    msg = {"observation/image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "x": np.float32(1.5),
           "prompt": "pick up the bowl", "nested": {"a": np.ones((3,), np.float64)}}
    assert wire.packb(msg) == ref.packb(msg)
    back = ref.unpackb(wire.packb(msg))
    np.testing.assert_array_equal(back["observation/image"], msg["observation/image"])
    back2 = wire.unpackb(ref.packb(msg))
    assert back2["x"] == np.float32(1.5) and back2["prompt"] == "pick up the bowl"


def _stats(d=7):
    rng = np.random.default_rng(0)
    q01 = rng.uniform(-2, -1, d).astype(np.float32)
    return NormStats(mean=rng.normal(size=d).astype(np.float32), std=rng.uniform(0.5, 2, d).astype(np.float32),
                     q01=q01, q99=(q01 + rng.uniform(1, 3, d)).astype(np.float32))


@pytest.mark.parametrize("quantile", [True, False])
def test_norm_roundtrip(quantile):
    s = _stats()
    x = np.random.default_rng(1).normal(size=(10, 7)).astype(np.float32)
    np.testing.assert_allclose(unnormalize(normalize(x, s, quantile), s, quantile), x, rtol=1e-5, atol=1e-5)


def test_quantile_unnormalize_passes_extra_dims_through():
    s = _stats(7)
    x = np.random.default_rng(2).uniform(-1, 1, (10, 32)).astype(np.float32)
    y = unnormalize(x, s, quantile=True)
    np.testing.assert_array_equal(y[:, 7:], x[:, 7:])
    np.testing.assert_allclose(y[:, :7], (x[:, :7] + 1) / 2 * (s.q99 - s.q01 + 1e-6) + s.q01, rtol=1e-6)
    # q01 -> -1 and q99 -> +1 (openpi's quantile convention).
    np.testing.assert_allclose(normalize(s.q01, s, True), -1, atol=1e-5)
    np.testing.assert_allclose(normalize(s.q99, s, True), 1, atol=1e-5)


def test_load_openpi_norm_stats_json(tmp_path):
    s = _stats(8)
    doc = {"norm_stats": {"state": {k: getattr(s, k).tolist() for k in ("mean", "std", "q01", "q99")}}}
    (tmp_path / "norm_stats.json").write_text(json.dumps(doc))
    got = load_norm_stats(tmp_path)["state"]
    np.testing.assert_allclose(got.q99, s.q99)


class _Tok:
    """Records what the runtime asks to tokenize; ids stay inside the dummy vocab."""

    def __init__(self):
        self.calls = []

    def tokenize(self, prompt, state=None):
        self.calls.append((prompt, state))
        n = 5 if state is None else 9
        toks = np.zeros(16, np.int64)
        toks[:n] = np.arange(1, n + 1)
        return toks, np.arange(16) < n


def _served(config="pi05_libero"):
    mx.random.seed(0)
    cfg = CONFIGS[config]
    model = Pi0(dummy_config(dtype="float32"))
    model.cfg = dataclasses.replace(model.cfg, action_horizon=cfg.action_horizon)
    tok = _Tok()
    pol = Policy(model, tok, PolicyConfig(num_steps=3, discrete_state_input=cfg.discrete_state_input, token_bucket=8))
    stats = {"state": _stats(8), "actions": _stats(cfg.output_dims)}
    return ServedPolicy(cfg, pol, stats, seed=0), tok


def _libero_obs():
    rng = np.random.default_rng(3)
    return {"observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rng.normal(size=8), "prompt": "put the bowl on the plate"}


def test_libero_policy_shapes_and_no_state_in_prompt():
    sp, tok = _served("pi05_libero")
    out = sp.infer(_libero_obs())
    assert out["actions"].shape == (10, 7)
    assert np.isfinite(out["actions"]).all()
    assert tok.calls[-1] == ("put the bowl on the plate", None)  # pi05_libero: discrete_state_input=False


def test_droid_puts_normalized_state_in_prompt():
    sp, tok = _served("pi05_droid")
    rng = np.random.default_rng(4)
    obs = {"observation/exterior_image_1_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
           "observation/wrist_image_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
           "observation/joint_position": rng.normal(size=7), "observation/gripper_position": np.float64(0.3),
           "prompt": "open the drawer"}
    out = sp.infer(obs)
    assert out["actions"].shape == (15, 8)
    state = tok.calls[-1][1]
    assert state is not None and state.shape == (8,)
    raw = np.concatenate([obs["observation/joint_position"], [0.3]]).astype(np.float32)
    np.testing.assert_allclose(state, normalize(raw, sp.norm["state"], True), rtol=1e-6)


def test_fixed_noise_is_deterministic():
    sp, _ = _served()
    noise = np.random.default_rng(5).standard_normal((1, 10, 32)).astype(np.float32)
    a = sp.infer(_libero_obs(), noise=noise)["actions"]
    b = sp.infer(_libero_obs(), noise=noise)["actions"]
    np.testing.assert_array_equal(a, b)


def test_server_speaks_openpi_protocol():
    websockets = pytest.importorskip("websockets")
    from openpi_mac.serving.server import PolicyServer
    from websockets.asyncio.client import connect

    sp, _ = _served()

    async def run():
        server = PolicyServer(sp, "127.0.0.1", 0)
        from websockets.asyncio.server import serve

        async with serve(server._handler, "127.0.0.1", 0, compression=None, max_size=None) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None) as ws:
                meta = wire.unpackb(await ws.recv())
                await ws.send(wire.packb(_libero_obs()))
                reply = wire.unpackb(await ws.recv())
        return meta, reply

    meta, reply = asyncio.run(run())
    assert meta["config"] == "pi05_libero" and meta["action_horizon"] == 10
    assert reply["actions"].shape == (10, 7)
    assert {"infer_ms", "prefill_ms", "denoise_ms"} <= set(reply["policy_timing"])
    assert "infer_ms" in reply["server_timing"]
    del websockets


@pytest.mark.parametrize(("parts", "layout"), [
    (("expert",), ()), ((), ("expert",)), (("expert",), ("expert",)),
    ((), ("vlm",)),
])
def test_kn_layout_and_fusion_match_plain_model(parts, layout):
    from openpi_mac.mlx_pi.runtime import fuse_projections
    from openpi_mac.mlx_pi.runtime import kn_layout

    mx.random.seed(1)
    model = Pi0(dummy_config(dtype="float32"))
    images = {"base_0_rgb": np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)}
    state = np.zeros(8, np.float32)
    noise = np.random.default_rng(1).standard_normal((1, model.cfg.action_horizon, 32)).astype(np.float32)
    ref = Policy(model, _Tok(), PolicyConfig(num_steps=3))(images, "x", state, noise)
    if parts:
        fuse_projections(model, parts=parts)
    if layout:
        assert kn_layout(model, parts=layout) > 0
    out = Policy(model, _Tok(), PolicyConfig(num_steps=3))(images, "x", state, noise)
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("pi05", "opts"), [
    (True, {"expert_attention": "packed"}),
    (False, {"expert_attention": "packed"}),
    (True, {"fused_vlm_norm": True}),
    (True, {"fused_expert_residual": True}),
    (True, {"evaluation": "overlap"}),
])
def test_inference_options_match_plain_policy(pi05, opts):
    from openpi_mac.sample import fixed_inputs

    mx.random.seed(2)
    model = Pi0(dummy_config(pi05=pi05, dtype="float32"))
    plain = Policy(model, _Tok(), PolicyConfig(num_steps=3, token_bucket=8))
    variant = Policy(model, _Tok(), PolicyConfig(num_steps=3, token_bucket=8, **opts))
    for seed in (3, 4):
        images, state, noise = fixed_inputs(seed=seed, cams=2, action_horizon=model.cfg.action_horizon)
        ref = plain(images, "x", state, noise)
        out = variant(images, "x", state, noise)
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_calibrated_int8_policy_matches_dummy_bf16(tmp_path):
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.prefill_quant import has_tensor_units
    from openpi_mac.mlx_pi.prefill_quant import observe_prefill
    from openpi_mac.sample import fixed_inputs

    if not has_tensor_units():
        pytest.skip("requires Metal tensor units")
    mx.random.seed(12)
    model = Pi0(dummy_config(dtype="bfloat16"))
    images, state, noise = fixed_inputs(seed=2, cams=2, action_horizon=model.cfg.action_horizon)
    opts = PolicyConfig(num_steps=3, token_bucket=0)
    expected = Policy(model, _Tok(), opts)(images, "test", state, noise)

    calibration = tmp_path / "maxima.safetensors"
    with observe_prefill(model) as observers:
        observer = Policy(model, _Tok(), dataclasses.replace(opts, compile=False))
        pixels, tokens, mask, _, _ = observer.prepare(images, "test", state)
        mx.eval(observer._prefill(pixels, tokens, mask))
        mx.save_safetensors(str(calibration), {path: site.maximum for path, site in observers.items()})

    policy = Policy(model, _Tok(), dataclasses.replace(
        opts, prefill_quant="metal-int8", prefill_calibration=str(calibration),
    ))
    vision = policy.model.vision
    assert vision.layers[0].self_attn.q_proj.weight.dtype == mx.bfloat16
    assert vision.layers[0].mlp.fc2.weight.dtype == mx.bfloat16
    assert vision.projector.weight.dtype == mx.bfloat16
    assert policy.model.vlm.layers[0].self_attn.q_proj.inverse is not None
    assert policy.model.vlm.layers[0].mlp.down_proj.weight_kn.dtype == mx.bfloat16
    assert policy.model.expert.layers[0].self_attn.q_proj.weight.dtype == mx.bfloat16
    error = metrics(policy(images, "test", state, noise), expected)
    assert error["rel_rms"] < 0.03 and error["cos"] > 0.999, error
