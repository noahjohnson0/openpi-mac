"""Parity of the MLX pi0.5 against the openpi PyTorch reference.

Needs the reference dumps from scripts/dump_reference.py and the pi05_base checkpoint;
skipped otherwise. Run: uv run pytest tests/test_parity.py -s
"""

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from openpi_mac.config import CHECKPOINT_DIR, DATA_HOME
import pytest

PARITY_DIR = Path(os.environ.get("OPENPI_MAC_PARITY", DATA_HOME / "parity"))
REF_FP32 = PARITY_DIR / "ref_pi05_fp32.npz"
CKPT = CHECKPOINT_DIR / "model.safetensors"

pytestmark = pytest.mark.skipif(not (CKPT.exists() and REF_FP32.exists()), reason="needs checkpoint + reference dump")

# (metric, tolerance) per activation group. fp32 vs fp32 CPU reference.
FP32_TOL = {"vision": 2e-4, "prefix": 2e-4, "expert": 2e-4, "velocity": 2e-4, "actions": 2e-4}


def _group(name):
    return name.split("_")[0]


@pytest.fixture(scope="module")
def model_fp32():
    from openpi_mac.mlx_pi.convert import load_pretrained

    return load_pretrained(CHECKPOINT_DIR, dtype="float32")


@pytest.mark.parametrize("dense", [True, False])
def test_fp32_layerwise(model_fp32, dense):
    from openpi_mac.mlx_pi.parity import compare

    res = compare(model_fp32, np.load(REF_FP32), dense=dense)
    print(json.dumps({k: round(v["rel_rms"], 7) for k, v in res.items()}, indent=0))
    bad = {k: v for k, v in res.items() if not np.isfinite(v["rel_rms"]) or v["rel_rms"] > FP32_TOL[_group(k)]}
    assert not bad, bad
    assert res["actions"]["max_abs"] < 1e-3


TRAJ_BF16 = PARITY_DIR / "traj_pi05_bf16_mps.npz"


def _seeds(traj):
    n = 1 + max(int(k.split("_")[0][1:]) for k in traj.files)
    return [{k.split("_", 1)[1]: traj[k] for k in traj.files if k.startswith(f"s{i}_")} for i in range(n)]


@pytest.fixture(scope="module")
def fp32_trajectories(model_fp32):
    from openpi_mac.mlx_pi.parity import prefix_from_ref

    with np.load(TRAJ_BF16) as traj:
        samples = _seeds(traj)
    out = []
    for ref in samples:
        prefix = prefix_from_ref(ref, dense=True)
        state, noise = mx.array(ref["state"]), mx.array(ref["noise"])
        truth = np.array(model_fp32.sample_actions(prefix, state, noise, dense=True))
        out.append((ref, truth))
    return out


def _assert_bf16_gate(ours, torch_err):
    def mean(rows, key):
        return float(np.mean([row[key] for row in rows]))

    print({"samples": len(ours), "mlx_bf16_rel_rms": mean(ours, "rel_rms"),
           "torch_bf16_rel_rms": mean(torch_err, "rel_rms"), "mlx_cos_min": min(r["cos"] for r in ours),
           "torch_cos_min": min(r["cos"] for r in torch_err)})
    assert mean(ours, "rel_rms") <= 1.25 * mean(torch_err, "rel_rms")
    assert mean(ours, "cos") >= mean(torch_err, "cos") - 1e-4


@pytest.mark.skipif(not TRAJ_BF16.exists(), reason="needs scripts/dump_trajectory.py output")
def test_bf16_error_vs_fp32_truth_no_worse_than_torch_bf16(fp32_trajectories):
    """bf16 MLX and bf16 PyTorch-MPS round differently (openpi applies RoPE in bf16, we in
    fp32; different GEMM and attention kernels), so neither matches the other: both are scored
    against the fp32 truth, averaged over many inputs. One input is not enough: on the first
    sample torch bf16 is 6x closer to fp32 than MLX; over 16 inputs they are about equal."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.parity import prefix_from_ref

    b16 = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    ours, torch_err = [], []
    for ref, truth in fp32_trajectories:
        prefix = prefix_from_ref(ref, dense=True)
        state, noise = mx.array(ref["state"]), mx.array(ref["noise"])
        ours.append(metrics(np.array(b16.sample_actions(prefix, state, noise, dense=True)), truth))
        torch_err.append(metrics(ref["actions"], truth))
    _assert_bf16_gate(ours, torch_err)


@pytest.mark.parametrize("opts", [
    {"expert_attention": "packed"}, {"fused_vlm_norm": True}, {"fused_expert_residual": True},
    {"siglip_pad_heads": True}, {"evaluation": "overlap"}, {"split_prefill": True},
])
def test_bf16_inference_options_match_plain_policy(bf16_policy_case, opts):
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.sample import PROMPT

    model, inputs, ref = bf16_policy_case
    result = Policy(model, cfg=PolicyConfig(**opts))(inputs[0], PROMPT, inputs[1], inputs[2])
    error = metrics(result, ref)
    assert error["rel_rms"] < 0.022 and error["cos"] > 0.9997, error


def test_split_kv_expert_matches_plain_at_libero_horizon():
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.sample import PROMPT, fixed_inputs

    model = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16", action_horizon=10)
    images, state, noise = fixed_inputs(cams=2, action_horizon=10)
    plain = Policy(model, cfg=PolicyConfig(token_bucket=0, discrete_state_input=False))
    split = Policy(model, cfg=PolicyConfig(token_bucket=0, discrete_state_input=False, expert_attention="split-kv"))
    error = metrics(split(images, PROMPT, state, noise), plain(images, PROMPT, state, noise))
    assert error["rel_rms"] < 0.022 and error["cos"] > 0.9997, error


@pytest.mark.skipif(not TRAJ_BF16.exists(), reason="needs scripts/dump_trajectory.py output")
@pytest.mark.parametrize("full", [False, True], ids=["core", "full"])
def test_tuned_bf16_policy_error_vs_fp32(fp32_trajectories, full):
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.mlx_pi.runtime import fuse_projections
    from openpi_mac.mlx_pi.runtime import kn_layout
    from openpi_mac.sample import PROMPT
    from openpi_mac.sample import fixed_inputs

    model = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    if full:
        fuse_projections(model, parts=("expert",))
        kn_layout(model, parts=("vlm",))
    policy = Policy(model, cfg=PolicyConfig(
        token_bucket=0, fused_vlm_norm=True, fused_expert_residual=True, evaluation="overlap",
        siglip_pad_heads=full, expert_attention="packed" if full else "plain",
    ))
    ours, torch_err = [], []
    for seed, (ref, truth) in enumerate(fp32_trajectories):
        images, state, noise = fixed_inputs(seed=seed)
        np.testing.assert_array_equal(noise, ref["noise"])
        ours.append(metrics(policy(images, PROMPT, state, noise), truth))
        torch_err.append(metrics(ref["actions"], truth))
    _assert_bf16_gate(ours, torch_err)


@pytest.fixture(scope="module")
def bf16_policy_case():
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.sample import PROMPT
    from openpi_mac.sample import fixed_inputs

    model = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    images, state, noise = fixed_inputs()
    return model, (images, state, noise), Policy(model)(images, PROMPT, state, noise)


def test_ane_vision_and_actions_within_bf16_noise(model_fp32):
    from openpi_mac.ane.export import DEFAULT_MODEL
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.parity import prefix_from_ref
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.sample import PROMPT
    from openpi_mac.sample import fixed_inputs

    package = Path(os.environ.get("OPENPI_MAC_ANE_MODEL", DEFAULT_MODEL)).expanduser()
    if not (TRAJ_BF16.exists() and package.exists()):
        pytest.skip("needs an exported ANE model and scripts/dump_trajectory.py output")
    pytest.importorskip("coremltools")

    b16 = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    policy = Policy(b16, cfg=PolicyConfig(ane_model=package))
    samples = _seeds(np.load(TRAJ_BF16))
    assert len(samples) >= 16
    vision, vision_noise, actions, gpu_error, ane_error, torch_error = [], [], [], [], [], []
    for ref in samples:
        prefix = prefix_from_ref(ref, dense=True)
        pixels = mx.concatenate(prefix.images, axis=0)
        state, noise = mx.array(ref["state"]), mx.array(ref["noise"])
        pending = policy._ane.submit(np.concatenate([ref[f"pixels{i}"] for i in range(3)]), None)
        vis_gpu = np.array(b16.vision(pixels).astype(mx.float32))
        vis_fp32 = np.array(model_fp32.vision(pixels))
        vis_ane = np.array(mx.array(pending.result.result()).astype(mx.bfloat16).astype(mx.float32))
        vision.extend(metrics(a, g) for a, g in zip(vis_ane, vis_gpu, strict=True))
        vision_noise.extend(metrics(g, f) for g, f in zip(vis_gpu, vis_fp32, strict=True))

        truth = np.array(model_fp32.sample_actions(prefix, state, noise, dense=True))
        length = prefix.tokens.shape[1] + len(prefix.images) * b16.cfg.vision.num_patches
        gpu = np.array(policy._denoise(policy._prefill(pixels, prefix.tokens, None), None, length, state, noise))
        ane = np.array(policy._denoise(policy._prefill_pending(pending, prefix.tokens, None), None, length, state, noise))
        actions.append(metrics(ane, gpu))
        gpu_error.append(metrics(gpu, truth))
        ane_error.append(metrics(ane, truth))
        torch_error.append(metrics(ref["actions"], truth))

    def summary(rows):
        return {key: float(np.mean([r[key] for r in rows])) for key in ("cos", "rel_rms")}

    results = {name: summary(rows) for name, rows in (
        ("vision_ane_vs_gpu", vision), ("vision_gpu_vs_fp32", vision_noise), ("actions_ane_vs_gpu", actions),
        ("actions_gpu_vs_fp32", gpu_error), ("actions_ane_vs_fp32", ane_error), ("actions_torch_vs_fp32", torch_error),
    )}
    print(json.dumps(results, indent=2))
    for pair, noise_floor in ((vision, vision_noise), (actions, gpu_error)):
        pair, noise_floor = summary(pair), summary(noise_floor)
        assert pair["rel_rms"] <= 1.25 * noise_floor["rel_rms"]
        assert pair["cos"] >= noise_floor["cos"] - 1e-4
    assert summary(ane_error)["rel_rms"] <= 1.25 * summary(torch_error)["rel_rms"]
    assert summary(ane_error)["cos"] >= summary(torch_error)["cos"] - 1e-4

    # The split also has to preserve camera order with a missing camera and a padded prompt.
    hybrid = Policy(b16, cfg=PolicyConfig(ane_model=package, ane_cameras=1))
    plain = Policy(b16)
    images, state, noise = fixed_inputs()
    del images["left_wrist_0_rgb"]
    split = hybrid(images, PROMPT, state, noise)
    queued = hybrid(hybrid.submit_vision(images), PROMPT, state, noise)
    np.testing.assert_array_equal(split, queued)
    mixed = metrics(split, plain(images, PROMPT, state, noise))
    print({"hybrid_actions_vs_gpu": mixed})
    assert mixed["rel_rms"] <= 1.25 * max(r["rel_rms"] for r in gpu_error)
    assert mixed["cos"] >= min(r["cos"] for r in gpu_error) - 1e-4


def test_ane_gemma_within_bf16_noise(model_fp32):
    from openpi_mac.ane.export import DEFAULT_MODEL
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.mlx_pi.parity import prefix_from_ref
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig

    directory = Path(os.environ.get(
        "OPENPI_MAC_ANE_GEMMA", DEFAULT_MODEL.parent / "pi05_base_gemma_t832",
    )).expanduser()
    if not (TRAJ_BF16.exists() and (directory / "config.json").exists()):
        pytest.skip("needs an exported ANE Gemma program and scripts/dump_trajectory.py output")
    pytest.importorskip("coremltools")
    b16 = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    package = Path(os.environ.get("OPENPI_MAC_ANE_MODEL", DEFAULT_MODEL)).expanduser()
    vision = package if package.exists() else None
    policy = Policy(b16, cfg=PolicyConfig(ane_gemma=directory, ane_model=vision, ane_cameras=1 if vision else None))
    results = {name: [] for name in ("ane_gpu", "gpu_fp32", "ane_fp32", "torch_fp32")}
    if vision:
        results.update({"combined_gpu": [], "combined_fp32": []})
    samples = _seeds(np.load(TRAJ_BF16))
    assert len(samples) >= 16
    for ref in samples:
        prefix = prefix_from_ref(ref, dense=True)
        state, noise = mx.array(ref["state"]), mx.array(ref["noise"])
        pixels = mx.concatenate(prefix.images, axis=0)
        n_img = len(prefix.images) * b16.cfg.vision.num_patches
        valid = n_img + prefix.tokens.shape[1]
        pad = policy._gemma.tokens - valid
        assert pad >= 0
        tokens = mx.pad(prefix.tokens, [(0, 0), (0, pad)])
        key_mask = (mx.arange(policy._gemma.tokens) < valid)[None]
        length = mx.array([valid], dtype=mx.int32)
        truth = np.array(model_fp32.sample_actions(prefix, state, noise, dense=True))
        plain = policy._prefill(pixels, tokens, key_mask)
        mixed = policy._prefill_selected(policy._vision(pixels), policy._language(tokens), key_mask)
        gpu = np.array(policy._denoise(plain, key_mask, length, state, noise))
        ane = np.array(policy._denoise(mixed, key_mask, length, state, noise))
        for label, a, b in (("ane_gpu", ane, gpu), ("gpu_fp32", gpu, truth),
                            ("ane_fp32", ane, truth), ("torch_fp32", ref["actions"], truth)):
            results[label].append(metrics(a, b))
        if vision:
            pending = policy._ane.submit(np.array(pixels), 1)
            mixed = policy._prefill_pending(pending, tokens, key_mask)
            actions = np.array(policy._denoise(mixed, key_mask, length, state, noise))
            results["combined_gpu"].append(metrics(actions, gpu))
            results["combined_fp32"].append(metrics(actions, truth))
    means = {name: {k: float(np.mean([r[k] for r in rows])) for k in ("rel_rms", "cos")}
             for name, rows in results.items()}
    print(json.dumps(means, indent=2))
    checks = [("ane_gpu", "gpu_fp32"), ("ane_fp32", "torch_fp32")]
    if vision:
        checks.extend((("combined_gpu", "gpu_fp32"), ("combined_fp32", "torch_fp32")))
    for pair, reference in checks:
        assert means[pair]["rel_rms"] <= 1.25 * means[reference]["rel_rms"]
        assert means[pair]["cos"] >= means[reference]["cos"] - 1e-4
