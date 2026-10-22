"""Parity of the MLX pi0.5 against the openpi PyTorch reference.

Needs the reference dumps from scripts/dump_reference.py and the pi05_base checkpoint;
skipped otherwise. Run: uv run pytest tests/test_parity.py -s
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from openpi_mac.config import CHECKPOINT_DIR

PARITY_DIR = Path(os.environ.get("OPENPI_MAC_PARITY", Path.home() / ".cache/openpi-mac/parity"))
REF_FP32 = PARITY_DIR / "ref_pi05_fp32.npz"
REF_BF16 = PARITY_DIR / "ref_pi05_bf16_mps.npz"
CKPT = CHECKPOINT_DIR / "model.safetensors"

pytestmark = pytest.mark.skipif(not (CKPT.exists() and REF_FP32.exists()), reason="needs checkpoint + reference dump")

# (metric, tolerance) per activation group. fp32 vs fp32 CPU reference.
FP32_TOL = {"vision": 2e-4, "prefix": 2e-4, "expert": 2e-4, "velocity": 2e-4, "actions": 2e-4}
# bf16 MLX vs bf16 PyTorch-MPS: rounding differs (fused kernels), so compare direction.
BF16_MIN_COS = {"vision": 0.999, "prefix": 0.999, "expert": 0.995, "velocity": 0.995, "actions": 0.995}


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


@pytest.mark.skipif(not REF_BF16.exists(), reason="needs bf16 reference dump")
def test_bf16_against_bf16_reference():
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.parity import compare

    model = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16")
    res = compare(model, np.load(REF_BF16), dense=True)
    print(json.dumps({k: round(v["cos"], 6) for k, v in res.items()}, indent=0))
    bad = {k: v for k, v in res.items() if v["cos"] < BF16_MIN_COS[_group(k)]}
    assert not bad, bad
