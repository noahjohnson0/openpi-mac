"""Precision checks for the optional eight-bit prefill projections."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.prefill_quant import _Int8Linear
from openpi_mac.mlx_pi.prefill_quant import has_tensor_units


@pytest.mark.parametrize("smooth,bias", [(True, True), (False, False)])
def test_prefill_linear_near_bf16(smooth, bias):
    if not has_tensor_units():
        pytest.skip("requires Metal tensor units")
    rng = np.random.default_rng(17)
    # Non-aligned dimensions exercise padding and the partial output tile.
    x = mx.array(rng.normal(size=(2, 19, 112)), mx.bfloat16)
    linear = nn.Linear(112, 80, bias=bias)
    linear.weight = mx.array(rng.normal(0, 0.08, size=(80, 112)), mx.bfloat16)
    if bias:
        linear.bias = mx.array(rng.normal(0, 0.05, size=80), mx.bfloat16)
    maxima = mx.max(mx.abs(x.astype(mx.float32)), axis=(0, 1)) if smooth else None
    quantized = _Int8Linear(linear, maxima, alpha=0.5)
    actual = np.array(quantized(x).astype(mx.float32))
    expected = np.array(linear(x).astype(mx.float32))
    error = metrics(actual, expected)
    assert error["rel_rms"] < 0.05 and error["cos"] > 0.998, error
