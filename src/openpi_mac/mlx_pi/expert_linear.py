"""Optional inference-only projection implementations for the action expert."""

from __future__ import annotations

from typing import Literal

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from openpi_mac.mlx_pi.prefill_quant import _Int8Linear, has_tensor_units

ExpertLinear = Literal["hadamard-int8", "mxfp8", "mxfp8-a8", "split-k-nax", "gemv-wide", "omlx-affine8"]


class _SplitKLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.width = linear.weight.shape[-1]
        extra = -self.width % 256
        self.weight = mx.pad(linear.weight, [(0, 0), (0, extra)]) if extra else linear.weight

    def __call__(self, x):
        from openpi_mac.mlx_pi.metal import thin_matmul

        extra = self.weight.shape[-1] - self.width
        if extra:
            x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, extra)])
        return thin_matmul(x, self.weight, parts=4)


class _GemvWideLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight

    def __call__(self, x):
        # MLX selects gemv_wide for transposed weights and 2–15 input rows.
        # Split larger horizons into balanced groups without padding any rows.
        chunks = -(-x.shape[-2] // 15)
        if chunks == 1:
            return x @ self.weight.T
        points = [i * x.shape[-2] // chunks for i in range(1, chunks)]
        pieces = mx.split(x, points, axis=-2)
        return mx.concatenate([piece @ self.weight.T for piece in pieces], axis=-2)


class _OmlxLinear(nn.QuantizedLinear):
    def __call__(self, x):
        width, columns = x.shape[-1], self.weight.shape[0]
        rows = x.size // width
        if not 9 <= rows <= 48 or columns % 32:
            return super().__call__(x)

        from omlx.custom_kernels.nax_skinny_qmm import skinny_qmm

        out = skinny_qmm(x.reshape(rows, width), self.weight, self.scales, self.biases, width, columns, bits=8)
        return out.reshape(*x.shape[:-1], columns)


class _NativeQuantizedLinear(nn.Module):
    def __init__(self, linear, mode: ExpertLinear):
        super().__init__()
        original_width = linear.weight.shape[-1]
        if mode == "omlx-affine8":
            group = 64
        else:
            group = 32
        self.extra = -original_width % group
        if self.extra:
            linear.weight = mx.pad(linear.weight, [(0, 0), (0, self.extra)])
        if mode == "omlx-affine8":
            self.linear = _OmlxLinear.from_linear(linear, group_size=group, bits=8)
        else:
            self.linear = linear.eval().to_quantized(group_size=group, bits=8, mode="mxfp8",
                                                     quantize_input=mode == "mxfp8-a8")

    def __call__(self, x):
        if self.extra:
            x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, self.extra)])
        return self.linear(x)


def set_expert_linears(expert, mode: ExpertLinear):
    """Replace attention and MLP projections, leaving adaptive norms and action heads intact."""
    if mode in ("hadamard-int8", "split-k-nax", "omlx-affine8") and not has_tensor_units():
        raise ValueError(f"{mode} requires an M5-class GPU and the Metal tensor API")
    if mode == "omlx-affine8":
        try:
            from omlx.custom_kernels.nax_skinny_qmm import skinny_qmm
        except ImportError as exc:
            raise ValueError("omlx-affine8 requires the oMLX source package on PYTHONPATH") from exc
        if not callable(skinny_qmm):
            raise ValueError("oMLX did not provide a callable skinny_qmm")

    def replace(path, linear):
        if type(linear) is not nn.Linear or "bias" in linear or path.endswith(".norm.dense"):
            return linear
        if ".self_attn." not in path and ".mlp." not in path:
            return linear
        if mode == "hadamard-int8":
            rotation_width = 128 if linear.weight.shape[-1] % 128 == 0 else 16
            return _Int8Linear(linear, None, 0.5, rotation_width=rotation_width)
        if mode == "split-k-nax":
            return _SplitKLinear(linear)
        if mode == "gemv-wide":
            return _GemvWideLinear(linear)
        return _NativeQuantizedLinear(linear, mode)

    expert.update_modules(tree_map_with_path(replace, expert.leaf_modules(), is_leaf=nn.Module.is_module))
    mx.eval(expert.parameters())
