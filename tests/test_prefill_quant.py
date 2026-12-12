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


@pytest.mark.parametrize("width,block", [(4304, None), (16384, None), (16384, 4096)])
def test_metal_int8_matches_integer_reference_for_model_width(width, block):
    if not has_tensor_units():
        pytest.skip("requires Metal tensor units")
    # Both the activation and weight come from transposed storage. One row
    # reaches the maximum integer product across the full inner dimension.
    rng = np.random.default_rng(width)
    x = rng.normal(size=(19, width)).astype(np.float32)
    w = rng.normal(size=(80, width)).astype(np.float32)
    x[0] = 1
    w[0] = 1
    activation = mx.array(np.ascontiguousarray(x.T), mx.bfloat16).T
    linear = nn.Linear(width, 80, bias=False)
    linear.weight = mx.array(np.ascontiguousarray(w.T), mx.bfloat16).T
    projection = _Int8Linear(linear, None, 0.5, block)
    codes, scales = projection._quantize(activation)
    actual = np.array(projection._multiply(codes, scales, mx.bfloat16).astype(mx.float32))
    a, b = np.array(codes), np.array(projection.weight)
    assert np.all(a[:, width:] == 0) and np.all(b[:, width:] == 0)
    block_width = block or a.shape[1]
    groups = a.shape[1] // block_width
    row_scales = np.array(scales).reshape(len(a), groups)
    weight_scales = np.array(projection.scales).reshape(len(b), groups)
    dequant = np.zeros((len(a), len(b)), np.float32)
    for group in range(groups):
        start, end = group * block_width, (group + 1) * block_width
        product = a[:, start:end].astype(np.int32) @ b[:, start:end].astype(np.int32).T
        assert product[0, 0] == (min(end, width) - start) * 127**2
        dequant += product.astype(np.float32) * (row_scales[:, group, None] * weight_scales[:, group])
    expected = np.array(mx.array(dequant).astype(mx.bfloat16).astype(mx.float32))
    if groups == 1:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=0.008, atol=2e-5)
