"""Inference-only eight-bit projections for SigLIP and the Gemma prefix."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import re
from pathlib import Path
from typing import Literal, get_args

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from openpi_mac.mlx_pi.grouped_int8 import grouped_int8_matmul
from openpi_mac.mlx_pi.model import Pi0

PrefillQuant = Literal["metal-int8", "metal-int8-selective"]


def add_prefill_quant_args(parser):
    parser.add_argument("--prefill-quant", choices=get_args(PrefillQuant))
    parser.add_argument("--prefill-calibration", help="SmoothQuant input maxima in safetensors format")
    parser.add_argument("--smooth-alpha", type=float, default=0.5)


def has_tensor_units() -> bool:
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    architecture = mx.device_info().get("architecture", "")
    match = re.fullmatch(r"applegpu_g(\d+)([a-z]*)", architecture)
    return match is not None and int(match[1]) >= (18 if match[2].endswith("p") else 17)


def _projection(path: str, layer: nn.Module, last: int) -> bool:
    if type(layer) is not nn.Linear or not path.startswith(("vision.", "vlm.")):
        return False
    # Prefix prefill only computes K and V in the final Gemma layer.
    if path.startswith(f"vlm.layers.{last}."):
        return path.rsplit(".", 1)[-1] in {"k_proj", "v_proj", "qkv_proj"}
    return True


class _Observer(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.maximum = mx.zeros((linear.weight.shape[-1],), mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        self.maximum = mx.maximum(self.maximum, mx.max(mx.abs(x.astype(mx.float32)), axis=tuple(range(x.ndim - 1))))
        return self.linear(x)


@contextmanager
def observe_prefill(model: Pi0):
    """Collect per-channel input maxima with eager BF16 prefill, then restore its linears."""
    leaves = model.leaf_modules()
    sites: dict[str, _Observer] = {}

    def observe(path, layer):
        if _projection(path, layer, len(model.vlm.layers) - 1):
            sites[path] = _Observer(layer)
            return sites[path]
        return layer

    model.update_modules(tree_map_with_path(observe, leaves, is_leaf=nn.Module.is_module))
    try:
        yield sites
    finally:
        model.update_modules(leaves)


def _pad_last(x: mx.array, width: int) -> mx.array:
    extra = width - x.shape[-1]
    return mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, extra)]) if extra else x


@functools.cache
def _quantize_rows():
    return mx.fast.metal_kernel(
        name="pi_quantize_int8_rows",
        input_names=["x", "inverse"],
        output_names=["codes", "scales"],
        source="""
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const uint subgroup = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float amax = 0.0f;
            for (uint j = t; j < K; j += THREADS) {
                float value = float(x[row * K + j]);
                if (SMOOTH) value *= inverse[j];
                amax = max(amax, abs(value));
            }
            threadgroup float maxima[THREADS / 32];
            threadgroup float step;
            amax = simd_max(amax);
            if (lane == 0) maxima[subgroup] = amax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (subgroup == 0) {
                amax = simd_max(lane < THREADS / 32 ? maxima[lane] : 0.0f);
                if (lane == 0) {
                    step = amax > 0.0f ? amax / 127.0f : 1.0f;
                    scales[row] = step;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float reciprocal = 1.0f / step;
            for (uint j = t; j < PADDED; j += THREADS) {
                float value = 0.0f;
                if (j < K) {
                    value = float(x[row * K + j]);
                    if (SMOOTH) value *= inverse[j];
                }
                codes[row * PADDED + j] = int8_t(clamp(rint(value * reciprocal), -127.0f, 127.0f));
            }
        """,
    )


@functools.cache
def _int8_matmul():
    return mx.fast.metal_kernel(
        name="pi_int8_matmul",
        input_names=["x", "w", "x_scales", "w_scales", "bias"],
        output_names=["y"],
        header="""
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        """,
        source="""
            using namespace mpp::tensor_ops;
            using Shape = metal::dextents<int, 2>;
            const int first_row = int(threadgroup_position_in_grid.y) * TM;
            const int first_column = int(threadgroup_position_in_grid.x) * TN;
            auto matrix_x = metal::tensor<device int8_t, Shape, metal::tensor_inline>(
                const_cast<device int8_t*>(x), Shape(K, M), metal::array<int, 2>{1, K});
            auto matrix_w = metal::tensor<device int8_t, Shape, metal::tensor_inline>(
                const_cast<device int8_t*>(w), Shape(K, N), metal::array<int, 2>{1, K});
            auto a = matrix_x.slice(0, first_row);
            auto b = matrix_w.slice(0, first_column);

            constexpr auto descriptor = matmul2d_descriptor(
                TM, TN, int(metal::dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<descriptor, metal::execution_simdgroups<GROUPS>> gemm;
            auto sums = gemm.template get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
            gemm.run(a, b, sums);

            for (uint i = 0; i < sums.get_capacity(); ++i) {
                if (!sums.is_valid_element(i)) continue;
                auto index = sums.get_multidimensional_index(i);
                const int row = first_row + index[1];
                const int column = first_column + index[0];
                if (row < M && column < N) {
                    float value = float(sums[i]) * (x_scales[row] * w_scales[column]);
                    if (HAS_BIAS) value += float(bias[column]);
                    y[row * N + column] = T(value);
                }
            }
        """,
    )


def _rotate_blocks(x: mx.array, width: int) -> mx.array:
    return mx.hadamard_transform(x.reshape(-1, width)).reshape(x.shape)


class _Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, maxima: mx.array | None, alpha: float, block_size: int | None = None,
                 *, rotation_width: int | None = None):
        super().__init__()
        w = linear.weight.astype(mx.float32)
        if maxima is None:
            self.inverse = None
        else:
            wmax = mx.max(mx.abs(w), axis=0)
            active = (maxima > 0) & (wmax > 0)
            a, b = mx.maximum(maxima, 1e-6), mx.maximum(wmax, 1e-6)
            scale = mx.sqrt(a / b) if block_size is not None and alpha == 0.5 else a**alpha / b**(1 - alpha)
            scale = mx.where(active, scale, 1)
            self.inverse = mx.reciprocal(scale)
            w = w * scale
        self.bias = linear.get("bias")
        self.out_width = w.shape[0]
        self.padded_width = -(-w.shape[-1] // 128) * 128
        if self.padded_width * 127**2 >= 2**31:
            raise ValueError("INT8 projection exceeds the INT32 accumulator range")
        self.block_size = block_size
        self.rotation_width = rotation_width
        if rotation_width is not None:
            if w.shape[-1] % rotation_width or (block_size is not None and block_size % rotation_width):
                raise ValueError("Hadamard blocks must divide the original width and INT8 scale groups")
            w = _rotate_blocks(w, rotation_width)
        if block_size is not None and (self.bias is not None or w.shape[-1] % block_size or block_size % 128):
            raise ValueError("grouped INT8 requires bias-free projections with aligned input width")
        widths = self.padded_width if block_size is None else block_size
        w = _pad_last(w, self.padded_width).reshape(self.out_width, -1, widths)
        scale = mx.max(mx.abs(w), axis=-1) / 127
        scales = mx.where(scale > 0, scale, 1)
        self.scales = scales[:, 0] if block_size is None else scales
        codes = mx.clip(mx.round(w / scales[..., None]), -127, 127).astype(mx.int8)
        self.weight = codes.reshape(self.out_width, self.padded_width)
        mx.eval(self.parameters())

    def _quantize(self, x: mx.array) -> tuple[mx.array, mx.array]:
        rows = x.size // x.shape[-1]
        scale_input = self.inverse if self.inverse is not None else mx.ones((2,), dtype=mx.float32)
        width, threads = self.padded_width, 256
        smooth = self.inverse is not None
        if self.rotation_width is not None:
            x = x.astype(mx.float32)
            if smooth:
                x = x * scale_input
            x, smooth = _rotate_blocks(x, self.rotation_width), False
        if self.block_size is not None:
            # Consecutive blocks in a token row keep their original storage
            # order. The GEMM reads the scale of each block independently.
            x = x.astype(mx.float32)
            if smooth:
                x = x * scale_input
            width, threads, smooth = self.block_size, 128, False
            x = x.reshape(-1, width)
        scale_count = x.size // x.shape[-1]
        codes, scales = _quantize_rows()(
            inputs=[x, scale_input],
            template=[("K", x.shape[-1]), ("PADDED", width), ("THREADS", threads), ("SMOOTH", smooth)],
            grid=(scale_count * threads, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(rows, self.padded_width), (scale_count,)], output_dtypes=[mx.int8, mx.float32],
        )
        return codes, scales

    def _multiply(self, codes: mx.array, scales: mx.array, dtype: mx.Dtype) -> mx.array:
        if self.block_size is not None:
            return grouped_int8_matmul(codes, self.weight, scales, self.scales, self.block_size, dtype)
        rows = codes.shape[0]
        tile_rows, tile_cols, groups = 32, 128, 4
        bias = self.bias if self.bias is not None else mx.zeros((2,), dtype=dtype)
        return _int8_matmul()(
            inputs=[codes, self.weight, scales, self.scales, bias],
            template=[("T", dtype), ("M", rows), ("N", self.out_width), ("K", self.padded_width),
                      ("TM", tile_rows), ("TN", tile_cols), ("GROUPS", groups), ("HAS_BIAS", self.bias is not None)],
            grid=(-(-self.out_width // tile_cols) * groups * 32, -(-rows // tile_rows), 1),
            threadgroup=(groups * 32, 1, 1), output_shapes=[(rows, self.out_width)], output_dtypes=[dtype],
        )[0]

    def __call__(self, x: mx.array) -> mx.array:
        codes, scales = self._quantize(x)
        y = self._multiply(codes, scales, x.dtype)
        return y.reshape(*x.shape[:-1], self.out_width)


def quantize_prefill(
    model: Pi0, calibration: str | Path | None, alpha: float = 0.5, *, grouped_down: bool = True,
    hadamard_down: bool = False,
) -> None:
    """Quantize Gemma prefix projections while preserving BF16 vision.

    Gemma down projections use independently scaled input-channel blocks
    when their width supports the grouped kernel. The selective mode keeps
    the down projections in BF16.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("SmoothQuant alpha must be between 0 and 1")
    if model.dtype != mx.bfloat16:
        raise ValueError("prefill quantization requires a BF16 model")
    if not has_tensor_units():
        raise ValueError("Metal INT8 requires an M5-class GPU and the Metal tensor API")
    maxima = mx.load(str(calibration)) if calibration is not None else None

    def replace(path, layer):
        if not _projection(path, layer, len(model.vlm.layers) - 1):
            return layer
        if path.startswith("vision."):
            return layer
        block_size = rotation_width = None
        if path.endswith(".down_proj"):
            width = layer.weight.shape[-1]
            if not (grouped_down or hadamard_down) or width <= 4096 or width % 4096:
                return layer
            block_size = 4096
            rotation_width = 128 if hadamard_down else None
        # These projections share one activation before fusion.
        source = path.replace(".qkv_proj", ".k_proj").replace(".gate_up_proj", ".gate_proj")
        observed = None if maxima is None else maxima.get(source)
        if maxima is not None and (observed is None or observed.shape != (layer.weight.shape[-1],)):
            raise ValueError(f"calibration is missing a matching input scale for {path}")
        return _Int8Linear(layer, observed, alpha, block_size, rotation_width=rotation_width)

    model.update_modules(tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module))
