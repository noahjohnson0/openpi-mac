"""Precision checks for the optional eight-bit prefill projections."""

import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.prefill_quant import _QuantizedLinear


def _m5_or_later() -> bool:
    if not mx.metal.is_available():
        return False
    match = re.match(r"applegpu_g(\d+)", mx.device_info().get("architecture", ""))
    return match is not None and int(match[1]) >= 17


@pytest.mark.parametrize("mode", ["affine8", "affine-w8a8", "mxfp8", "metal-int8"])
def test_prefill_linear_near_bf16(mode):
    if mode == "affine-w8a8" and "quantize_input" not in (mx.quantized_matmul.__doc__ or ""):
        pytest.skip("requires the MLX affine activation quantization API")
    if mode == "metal-int8" and not _m5_or_later():
        pytest.skip("requires Metal tensor units")
    rng = np.random.default_rng(17)
    # Non-aligned dimensions exercise padding and the partial output tile.
    x = mx.array(rng.normal(size=(2, 19, 112)), mx.bfloat16)
    linear = nn.Linear(112, 80)
    linear.weight = mx.array(rng.normal(0, 0.08, size=(80, 112)), mx.bfloat16)
    linear.bias = mx.array(rng.normal(0, 0.05, size=80), mx.bfloat16)
    maxima = mx.max(mx.abs(x.astype(mx.float32)), axis=(0, 1))
    quantized = _QuantizedLinear(linear, mode, maxima, alpha=0.5)
    actual = np.array(quantized(x).astype(mx.float32))
    expected = np.array(linear(x).astype(mx.float32))
    error = metrics(actual, expected)
    assert error["rel_rms"] < 0.05 and error["cos"] > 0.998, error
