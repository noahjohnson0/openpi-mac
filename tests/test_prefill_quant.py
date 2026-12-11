"""Precision checks for the optional eight-bit prefill projections."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.metal import thin_matmul
from openpi_mac.mlx_pi.prefill_quant import _QuantizedLinear
from openpi_mac.mlx_pi.prefill_quant import has_tensor_units


@pytest.mark.parametrize("mode", ["affine8", "affine-w8a8", "mxfp8", "metal-int8"])
def test_prefill_linear_near_bf16(mode):
    if mode == "affine-w8a8" and "quantize_input" not in (mx.quantized_matmul.__doc__ or ""):
        pytest.skip("requires the MLX affine activation quantization API")
    if mode == "metal-int8" and not has_tensor_units():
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


@pytest.mark.parametrize("rows, columns", [(10, 1024), (50, 4096)])
def test_thin_tensor_matmul_matches_bf16(rows, columns):
    if not has_tensor_units():
        pytest.skip("requires Metal tensor units")
    rng = np.random.default_rng(17)
    x = mx.array(rng.normal(size=(1, rows, 1024)), mx.bfloat16)
    w = mx.array(rng.normal(size=(columns, 1024)), mx.bfloat16)
    expected = np.array((x @ w.T).astype(mx.float32))
    actual = np.array(thin_matmul(x, w).astype(mx.float32))
    assert metrics(actual, expected)["rel_rms"] < 0.002, (rows, columns)
