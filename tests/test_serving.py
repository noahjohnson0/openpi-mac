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
    stats = {"state": _stats(cfg.state_dims), "actions": _stats(cfg.output_dims)}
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
    raw = np.concatenate([obs["observation/joint_position"], [0.3]])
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
                prior = reply["actions"][5:]
                await ws.send(wire.packb({**_libero_obs(), "rtc": {"previous_actions": prior, "delay": 2}}))
                guided = wire.unpackb(await ws.recv())
        server.close()
        return meta, reply, guided

    meta, reply, guided = asyncio.run(run())
    assert meta["config"] == "pi05_libero" and meta["action_horizon"] == 10
    assert meta["rtc"]
    assert reply["actions"].shape == (10, 7)
    np.testing.assert_array_equal(guided["actions"][:2], reply["actions"][5:7])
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
    prior = expected[3:, :7]
    guided = policy(images, "test", state, noise, previous_actions=prior, delay=2)
    np.testing.assert_array_equal(guided[:2, :7], prior[:2])
    assert np.isfinite(guided).all()


def test_upstream_image_transforms(monkeypatch):
    monkeypatch.syspath_prepend(str(OPENPI / "packages/openpi-client/src"))
    from openpi_client import image_tools
    from openpi_mac.mlx_pi.runtime import to_model_pixels

    for shape in [(224, 224, 3), (161, 313, 3), (313, 161, 3)]:
        image = np.random.default_rng(1).integers(256, size=shape, dtype=np.uint8)
        resized = image_tools.resize_with_pad(image, 224, 224)
        np.testing.assert_array_equal(to_model_pixels(image), resized.astype(np.float32) / 255 * 2 - 1)


def test_upstream_quantile_transform_and_tokenization(monkeypatch):
    # Execute the pinned NumPy methods without loading the JAX training stack.
    import ast
    import logging

    def upstream_method(filename, cls, name):
        path = OPENPI / "src/openpi" / filename
        tree = ast.parse(path.read_text())
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
        scope = {"np": np, "NormStats": NormStats, "logging": logging}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
        return scope[name]

    norm = upstream_method("transforms.py", "Normalize", "_normalize_quantile")
    inverse = upstream_method("transforms.py", "Unnormalize", "_unnormalize_quantile")
    stats = _stats(8)
    raw = np.linspace(-2, 2, 8)
    np.testing.assert_array_equal(normalize(raw, stats, True), norm(None, raw, stats))
    x = np.tile(raw, (10, 4))
    np.testing.assert_array_equal(unnormalize(x, stats, True), inverse(None, x, stats))

    from openpi_mac.tokenizer import PaligemmaTokenizer
    tokenize = upstream_method("models/tokenizer.py", "PaligemmaTokenizer", "tokenize")

    class Encoder:
        def encode(self, text, add_bos=False):
            return ([1] if add_bos else []) + list(text.encode())

    tok = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tok._tokenizer = Encoder()
    for tok._max_len in (12, 200):
        for state in (None, normalize(raw, stats, True)):
            expected = tokenize(tok, "  pick_up\nthe cup ", state)
            for actual, ref in zip(tok.tokenize("  pick_up\nthe cup ", state), expected, strict=True):
                np.testing.assert_array_equal(actual, ref)


def test_masked_camera_and_bucket_match_trimmed_policy():
    from openpi_mac.mlx_pi.model import Prefix
    from openpi_mac.mlx_pi.runtime import to_model_pixels
    from openpi_mac.sample import fixed_inputs

    model = Pi0(dummy_config(dtype="float32"))
    images, state, noise = fixed_inputs(action_horizon=model.cfg.action_horizon)
    del images["left_wrist_0_rgb"]
    tok = _Tok()
    ids, valid = tok.tokenize("task", state)
    pixels = [mx.array(to_model_pixels(images.get(k, np.zeros((224, 224, 3), np.uint8)))[None])
              for k in model.cfg.image_keys]
    prefix = Prefix(pixels, [mx.array([k in images]) for k in model.cfg.image_keys],
                    mx.array(ids[None], mx.int32), mx.array(valid[None]))
    expected = np.array(model.sample_actions(prefix, mx.zeros((1, 32)), mx.array(noise), num_steps=2))[0]
    for bucket in (0, 8):
        policy = Policy(model, tok, PolicyConfig(token_bucket=bucket, num_steps=2, expert_attention="packed"))
        np.testing.assert_allclose(policy(images, "task", state, noise[0]), expected, atol=2e-5, rtol=1e-4)


def test_upstream_websocket_client_and_health(monkeypatch):
    import urllib.request
    from openpi_mac.serving.server import PolicyServer
    from websockets.asyncio.server import serve

    monkeypatch.syspath_prepend(str(OPENPI / "packages/openpi-client/src"))
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    async def run():
        server = PolicyServer(policy_factory=lambda: _served()[0])
        try:
            async with serve(server._handler, "127.0.0.1", 0, process_request=server._health) as listener:
                port = listener.sockets[0].getsockname()[1]

                def client():
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as response:
                        assert response.read() == b"OK\n"
                    ws = WebsocketClientPolicy("127.0.0.1", port)
                    try:
                        assert ws.get_server_metadata()["action_horizon"] == 10
                        assert ws.infer(_libero_obs())["actions"].shape == (10, 7)
                        with pytest.raises(RuntimeError, match="Inference request failed") as error:
                            ws.infer({})
                        assert "Traceback" not in str(error.value)
                    finally:
                        ws._ws.close()

                await asyncio.wait_for(asyncio.to_thread(client), 15)
        finally:
            server.close()

    asyncio.run(run())


def test_policy_contracts():
    with pytest.raises(ValueError):
        PolicyConfig(num_steps=-1)
    with pytest.raises(ValueError):
        PolicyConfig(token_bucket=-1)
    sp, _ = _served()
    with pytest.raises(ValueError, match="noise"):
        sp.infer(_libero_obs(), noise=np.zeros((3, 32)))
    with pytest.raises(ValueError, match="actions"):
        ServedPolicy(sp.cfg, sp.policy, {"state": _stats(8), "actions": _stats(6)})
    sp.policy.model._training_config = "pi05_droid"
    with pytest.raises(ValueError, match="converted for pi05_droid"):
        ServedPolicy(sp.cfg, sp.policy, sp.norm)
    image = np.zeros((224, 224, 4), np.uint8)
    with pytest.raises(ValueError, match="RGB"):
        sp.infer({**_libero_obs(), "observation/image": image})


def test_converted_config_round_trip(tmp_path):
    from openpi_mac.mlx_pi.convert import load_pretrained, save_converted

    cfg = dataclasses.replace(dummy_config(dtype="float32"), action_horizon=3)
    model = Pi0(cfg)
    model._training_config = "pi05_droid"
    save_converted(model, tmp_path)
    restored = load_pretrained(tmp_path)
    assert restored.cfg == cfg and restored._training_config == "pi05_droid"
    assert load_pretrained(tmp_path, dtype="float16").cfg == dataclasses.replace(cfg, dtype="float16")


def test_wire_validates_numeric_arrays():
    arr = np.arange(4, dtype=np.float32)
    encoded = wire.pack_array(arr)
    for edits in ({b"dtype": "|O"}, {b"shape": [-1]}, {b"data": b""}, {b"shape": [2**32]}):
        with pytest.raises(ValueError):
            wire.unpack_array({**encoded, **edits})


@pytest.mark.parametrize("family", ["libero", "droid"])
def test_upstream_robot_transforms(monkeypatch, family):
    import runpy
    import sys
    from types import ModuleType, SimpleNamespace

    # Only the base protocol and model type names require the upstream training stack.
    package = ModuleType("openpi")
    package.transforms = SimpleNamespace(DataTransformFn=object)
    models = ModuleType("openpi.models")
    models.model = SimpleNamespace(ModelType=SimpleNamespace(PI0=0, PI05=1, PI0_FAST=2))
    monkeypatch.setitem(sys.modules, "openpi", package)
    monkeypatch.setitem(sys.modules, "openpi.models", models)
    ref = runpy.run_path(str(OPENPI / f"src/openpi/policies/{family}_policy.py"))
    obs = ref[f"make_{family}_example"]()
    for key in obs:
        if "image" in key:
            obs[key] = obs[key].transpose(2, 0, 1).astype(np.float32) / 255
    if family == "droid":
        obs["observation/joint_position"][0] = 0.00000049
        obs["observation/gripper_position"] = np.float64(0.2)

    cfg = CONFIGS[f"pi05_{family}"]
    expected = ref[family.capitalize() + "Inputs"](model_type=1)(obs)
    images, state = cfg.inputs(obs)
    assert images.keys() == {k for k, valid in expected["image_mask"].items() if valid}
    for k, im in images.items():
        np.testing.assert_array_equal(im, expected["image"][k])
    np.testing.assert_array_equal(state, expected["state"], strict=True)
    actions = np.arange(320).reshape(10, 32)
    out = ref[family.capitalize() + "Outputs"]()({"actions": actions})
    np.testing.assert_array_equal(actions[..., :cfg.output_dims], out["actions"])


def test_mlx_flags_round_trip():
    import argparse
    from openpi_mac.inference_options import add_mlx_args, inference_arguments

    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    flags = "--dtype bfloat16 --bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap " \
            "--siglip-pad-heads --expert-attention packed --fuse expert --kn vlm --siglip-bf16-gelu"
    chosen = parser.parse_args(flags.split())
    assert parser.parse_args(inference_arguments(chosen)) == chosen
    assert not chosen.siglip_gelu_fp32 and parser.parse_args([]).siglip_gelu_fp32

    int8 = parser.parse_args("--tuned --expert-attention split-kv --prefill-quant metal-int8 "
                             "--prefill-calibration calibration.safetensors --smooth-alpha 0.6 --hadamard-down "
                             "--expert-linear hadamard-int8 --image-keep-ratio 0.75".split())
    assert parser.parse_args(inference_arguments(int8)) == int8


def test_fast_preset_resolves_to_measured_options():
    import argparse
    from openpi_mac.inference_options import add_mlx_args, inference_arguments, parse_mlx_args

    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    calibration = "--prefill-calibration calibration.safetensors"
    measured = "--tuned --expert-attention split-kv --prefill-quant metal-int8 " \
               "--steps 1 --image-keep-ratio 0.75 --expert-linear omlx-affine8"
    fast = parse_mlx_args(parser, f"--fast {calibration}".split())
    explicit = parse_mlx_args(parser, f"{measured} {calibration}".split())
    assert inference_arguments(fast) == inference_arguments(explicit)
    assert parse_mlx_args(parser, f"--fast {measured} {calibration}".split()) == fast
    assert parse_mlx_args(parser, inference_arguments(fast)) == explicit
    assert parse_mlx_args(parser, []) == parser.parse_args([])
    assert parse_mlx_args(parser, []).steps == 10


@pytest.mark.parametrize(("flags", "error"), [
    ("", "--fast requires --prefill-calibration"),
    ("--prefill-calibration calib.safetensors --steps 2", "--fast conflicts with --steps"),
    ("--steps=10 --prefill-calibration calib.safetensors", "--fast conflicts with --steps"),
    ("--prefill-calibration calib.safetensors --image-keep-ratio 1.0", "--fast conflicts with --image-keep-ratio"),
    ("--prefill-calibration calib.safetensors --bucket 32", "--fast conflicts with --bucket"),
])
def test_fast_preset_rejects_invalid_options(flags, error, capsys):
    import argparse
    from openpi_mac.inference_options import add_mlx_args, parse_mlx_args

    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    with pytest.raises(SystemExit):
        parse_mlx_args(parser, ["--fast", *flags.split()])
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("boundary", ["end-to-end", "prepared"])
def test_mlx_benchmark_records_prompt_geometry(monkeypatch, boundary):
    import argparse

    monkeypatch.syspath_prepend(str(OPENPI.parents[1] / "bench"))
    from run import add_mlx_args, time_mlx_policy

    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    args = parser.parse_args(["--dtype", "float32", "--steps", "1"])
    args.cams, args.seed, args.warmup, args.iters = 2, 0, 0, 1
    args.pipeline, args.boundary = False, boundary
    model = Pi0(dummy_config(dtype="float32"))
    config = PolicyConfig(num_steps=1, token_bucket=8, discrete_state_input=False)
    policy = Policy(model, _Tok(), config)
    try:
        _, result = time_mlx_policy(args, policy)
    finally:
        policy.close()
    image_tokens = 2 * model.cfg.vision.num_patches
    assert result["boundary"] == boundary
    assert result["prompt_tokens"] == 5
    assert result["prefix_tokens"] == image_tokens + 5
    assert result["stored_prefix_tokens"] == image_tokens + 8


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="requires Metal kernel dispatch")
def test_metal_shared_modulation_and_short_masked_prefix():
    from openpi_mac.mlx_pi.layers import AdaRMSNorm
    from openpi_mac.mlx_pi.metal import residual_adarms
    from openpi_mac.sample import fixed_inputs

    mx.random.seed(3)
    x, branch = mx.random.normal((2, 10, 72)), mx.random.normal((2, 10, 72))
    mod = mx.random.normal((1, 216))
    norm = AdaRMSNorm(72, 72)
    rounded, fused = residual_adarms(x, branch, mod, mod, norm.eps)
    expected = x + branch * mod[:, None, 144:]
    np.testing.assert_allclose(np.array(rounded), np.array(expected), atol=2e-6)
    np.testing.assert_allclose(np.array(fused), np.array(norm.apply(expected, mod)[0]), atol=3e-6)
    model = Pi0(dataclasses.replace(dummy_config(dtype="float32"), action_horizon=10))
    cfg = PolicyConfig(num_steps=2, token_bucket=8, discrete_state_input=False)
    opts = dataclasses.replace(cfg, fused_expert_residual=True, fused_vlm_norm=True,
                               expert_attention="packed", evaluation="overlap")
    im, st, noise = fixed_inputs(cams=2, action_horizon=10)
    ref = Policy(model, _Tok(), cfg)(im, "task", st, noise)
    np.testing.assert_allclose(Policy(model, _Tok(), opts)(im, "task", st, noise), ref, atol=3e-5, rtol=2e-4)


def test_server_health_during_inference_and_per_result_timing():
    import threading
    import urllib.request
    from openpi_mac.serving.server import PolicyServer
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    entered, release = threading.Event(), threading.Event()
    thread_ids = []

    class PolicyStub:
        metadata = {}

        def infer(self, obs):
            thread_ids.append(threading.get_ident())
            if obs["id"] == 1:
                entered.set()
                assert release.wait(5)
            return {"actions": obs["id"], "policy_timing": {"id": obs["id"]}}

    async def run():
        server = PolicyServer(PolicyStub())
        try:
            async with serve(server._handler, "127.0.0.1", 0, process_request=server._health) as listener:
                port = listener.sockets[0].getsockname()[1]
                uri = f"ws://127.0.0.1:{port}"
                async with connect(uri) as a, connect(uri) as b:
                    await asyncio.gather(a.recv(), b.recv())
                    await a.send(wire.packb({"id": 1}))
                    assert await asyncio.to_thread(entered.wait, 2)
                    await b.send(wire.packb({"id": 2}))
                    def health():
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                            return response.read()
                    assert await asyncio.to_thread(health) == b"OK\n"
                    release.set()
                    replies = [wire.unpackb(m) for m in await asyncio.gather(a.recv(), b.recv())]
                    assert [(r["actions"], r["policy_timing"]["id"]) for r in replies] == [(1, 1), (2, 2)]
        finally:
            release.set()
            server.close()

    asyncio.run(asyncio.wait_for(run(), 12))
    assert len(thread_ids) == 2 and thread_ids[0] == thread_ids[1]


def test_tuned_accepts_explicit_token_bucket():
    import argparse
    from openpi_mac.inference_options import add_mlx_args, inference_arguments, parse_mlx_args, token_bucket

    parser = argparse.ArgumentParser()
    add_mlx_args(parser)
    assert token_bucket(parse_mlx_args(parser, [])) == 32
    assert token_bucket(parse_mlx_args(parser, ["--tuned"])) == 0
    explicit = parse_mlx_args(parser, ["--tuned", "--bucket", "16"])
    assert token_bucket(explicit) == 16
    assert parse_mlx_args(parser, inference_arguments(explicit)) == explicit


def test_split_prefill_reuses_vision_graph_for_different_text_lengths():
    from openpi_mac.sample import PROMPT, fixed_inputs

    mx.random.seed(13)
    model = Pi0(dummy_config(dtype="float32"))
    cfg = PolicyConfig(num_steps=1, token_bucket=0)
    class TracedPolicy(Policy):
        vision_traces = 0

        def _encode(self, images):
            self.vision_traces += 1
            return super()._encode(images)

    plain = TracedPolicy(model, _Tok(), cfg)
    split = TracedPolicy(model, _Tok(), dataclasses.replace(cfg, split_prefill=True))
    images, state, _ = fixed_inputs(cams=3)
    pixels, tokens, _, _, _ = plain.prepare(images, PROMPT, state)
    for text in (tokens, mx.concatenate([tokens, tokens], axis=-1)):
        expected, actual = plain._prefill(pixels, text, None), split._prefill(pixels, text, None)
        mx.eval(expected, actual)
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(actual_tensor), np.asarray(expected_tensor))
    assert (plain.vision_traces, split.vision_traces) == (2, 1)


@pytest.mark.parametrize("bucket", [0, 8])
def test_pruned_prefix_matches_masked_reference(bucket):
    from openpi_mac.sample import fixed_inputs

    mx.random.seed(11)
    model = Pi0(dummy_config(dtype="float32"))
    cfg = PolicyConfig(num_steps=1, token_bucket=bucket, discrete_state_input=False)
    plain = Policy(model, _Tok(), cfg)
    pruned = Policy(model, _Tok(), dataclasses.replace(cfg, image_keep_ratio=0.5))
    images, state, noise = fixed_inputs(cams=2, action_horizon=model.cfg.action_horizon)
    pix, tokens, mask, length, st = plain.prepare(images, "test", state)
    full = model.cfg.vision.num_patches
    keep = pruned.image_tokens_per_camera

    _, selected = model.vision(pix, keep_tokens=keep)
    text_count = tokens.shape[-1]
    indices = np.concatenate([(np.array(selected) + np.arange(2)[:, None] * full).ravel(),
                              np.arange(2 * full, 2 * full + text_count)])
    full_mask = np.zeros((1, 2 * full + text_count), dtype=bool)
    full_mask[:, indices] = True
    if mask is not None:
        full_mask &= np.array(mask)

    kv = plain._prefill(pix, tokens, mx.array(full_mask))
    expected = plain._denoise(kv, mx.array(full_mask), length, st, mx.array(noise))
    actual = pruned(images, "test", state, noise)
    np.testing.assert_allclose(actual, np.array(expected[0]), rtol=1e-4, atol=2e-6)


def test_towel_rtc_rebases_absolute_targets_to_new_state(monkeypatch):
    sp, tok = _served("towel_fold")
    rng = np.random.default_rng(6)
    obs = {key: rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
           for key in ("high", "left_wrist", "right_wrist")}
    state = np.linspace(0.2, 0.8, 14, dtype=np.float32)
    initial = sp.infer({**obs, "state": state})["actions"]
    assert initial.shape == (20, 14)
    assert sp.metadata["control_hz"] == 10
    assert tok.calls[-1][0] == "fold the towel in four"

    prior = initial[5:]
    new_state = state + 0.1
    offset = new_state.copy()
    offset[[6, 13]] = 0
    infer = sp.policy.infer_with_timing
    observed = {}

    def capture(*args, **kwargs):
        observed.update(kwargs)
        return infer(*args, **kwargs)

    monkeypatch.setattr(sp.policy, "infer_with_timing", capture)
    result = sp.infer({**obs, "state": new_state, "rtc": {"previous_actions": prior, "delay": 2}})["actions"]
    np.testing.assert_allclose(observed["previous_actions"], normalize(prior - offset, sp.norm["actions"], True))
    np.testing.assert_array_equal(result[:2], prior[:2])
    assert np.isfinite(result).all()


def test_custom_state_dimensions_and_action_output_transform():
    # Custom robot configs use unpadded state stats when no explicit dimension is supplied.
    base, tok = _served("pi05_droid")
    joints = [*range(6), *range(7, 13)]

    def absolute(actions, state):
        actions = actions.copy()
        actions[:, joints] += state[joints]
        return actions

    cfg = dataclasses.replace(base.cfg, output_dims=14, state_dims=None,
                              inputs=lambda obs: (obs["images"], obs["state"]), outputs=absolute)
    stats = {"state": _stats(14), "actions": _stats(14)}
    policy = ServedPolicy(cfg, base.policy, stats)
    obs = {"images": dict.fromkeys(base.policy.model.cfg.image_keys, np.zeros((224, 224, 3), np.uint8)),
           "state": np.arange(14, dtype=np.float32) / 20, "prompt": "fold the towel in four"}
    noise = np.zeros((1, cfg.action_horizon, 32), dtype=np.float32)
    relative = ServedPolicy(dataclasses.replace(cfg, outputs=None), base.policy, stats).infer(obs, noise=noise)["actions"]
    got = policy.infer(obs, noise=noise)["actions"]
    assert got.shape == (cfg.action_horizon, 14)
    np.testing.assert_array_equal(got, absolute(relative, obs["state"]))
    np.testing.assert_array_equal(tok.calls[-1][1], normalize(obs["state"], stats["state"], True))
    with pytest.raises(ValueError, match="14 state values"):
        policy.infer({**obs, "state": np.zeros(8)}, noise=noise)
    assert not policy.metadata["rtc"]
    with pytest.raises(ValueError, match="robot targets to model actions"):
        policy.infer({**obs, "rtc": {"previous_actions": got, "delay": 2}}, noise=noise)
