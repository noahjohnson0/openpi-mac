"""Parity of the MLX pi0.5 against the openpi PyTorch reference.

Needs the reference dumps from scripts/dump_reference.py and the pi05_base checkpoint;
skipped otherwise. Run: uv run pytest tests/test_parity.py -s
"""

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from openpi_mac.config import CHECKPOINT_DIR
import pytest

PARITY_DIR = Path(os.environ.get("OPENPI_MAC_PARITY", Path.home() / ".cache/openpi-mac/parity"))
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
    bad = {k: v for k, v in res.items() if v["rel_rms"] > FP32_TOL[_group(k)]}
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
    {"siglip_pad_heads": True}, {"evaluation": "overlap"},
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
