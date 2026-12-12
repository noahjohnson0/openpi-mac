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


def test_block_hadamard_preserves_linear_products():
    from openpi_mac.mlx_pi.prefill_quant import _rotate_blocks

    rng = np.random.default_rng(3)
    x = mx.array(rng.normal(size=(10, 256)).astype(np.float32))
    w = mx.array(rng.normal(size=(32, 256)).astype(np.float32))
    np.testing.assert_allclose(_rotate_blocks(x, 128) @ _rotate_blocks(w, 128).T,
                               x @ w.T, atol=3e-5, rtol=1e-5)


@pytest.mark.skipif(not has_tensor_units(), reason="requires Metal tensor units")
def test_rotated_int8_handles_smoothquant_and_groups():
    x = mx.random.normal((10, 512)).astype(mx.bfloat16)
    linear = nn.Linear(512, 128, bias=False)
    linear.set_dtype(mx.bfloat16)
    maxima = mx.max(mx.abs(x.astype(mx.float32)), axis=0)
    rotated = _Int8Linear(linear, maxima, 0.5, block_size=256, rotation_width=128)
    error = metrics(np.array(rotated(x).astype(mx.float32)), np.array(linear(x).astype(mx.float32)))
    assert error["rel_rms"] < 0.02, error


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp8-a8", "split-k-nax", "hadamard-int8"])
def test_expert_projection_modes_with_non_aligned_k(mode):
    from openpi_mac.mlx_pi.expert_linear import _NativeQuantizedLinear, _SplitKLinear

    if not has_tensor_units():
        pytest.skip("requires M5 projection kernels")
    rng = np.random.default_rng(4)
    linear = nn.Linear(272, 64, bias=False)
    linear.weight = mx.array(rng.normal(0, 0.06, (64, 272)), dtype=mx.bfloat16)
    x = mx.array(rng.normal(size=(1, 10, 272)), dtype=mx.bfloat16)
    expected = np.array(linear(x).astype(mx.float32))
    if mode == "split-k-nax":
        candidate = _SplitKLinear(linear)
    elif mode == "hadamard-int8":
        candidate = _Int8Linear(linear, None, 0.5, rotation_width=16)
    else:
        candidate = _NativeQuantizedLinear(linear, mode)
    actual = np.array(candidate(x).astype(mx.float32))
    error = metrics(actual, expected)
    assert error["rel_rms"] < (0.008 if mode == "split-k-nax" else 0.055), error


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_gemv_wide_projection_matches_plain_matmul(dtype):
    from openpi_mac.mlx_pi.expert_linear import _GemvWideLinear

    x = mx.random.normal((1, 50, 64)).astype(dtype)
    linear = nn.Linear(64, 128, bias=False)
    linear.set_dtype(dtype)
    actual = np.array(_GemvWideLinear(linear)(x).astype(mx.float32))
    expected = np.array(linear(x).astype(mx.float32))
    tolerance = 0.008 if dtype == mx.bfloat16 else 1e-6
    assert metrics(actual, expected)["rel_rms"] < tolerance


def test_omlx_projection_with_partial_quant_group():
    from openpi_mac.mlx_pi.expert_linear import _NativeQuantizedLinear

    if not has_tensor_units():
        pytest.skip("requires M5 projection kernels")
    pytest.importorskip("omlx.custom_kernels.nax_skinny_qmm")
    x = mx.random.normal((1, 10, 272)).astype(mx.bfloat16)
    linear = nn.Linear(272, 96, bias=False)
    linear.set_dtype(mx.bfloat16)
    expected = np.array(linear(x).astype(mx.float32))
    actual = np.array(_NativeQuantizedLinear(linear, "omlx-affine8")(x).astype(mx.float32))
    assert metrics(actual, expected)["rel_rms"] < 0.02
