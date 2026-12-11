"""Shared building blocks: Gemma RMSNorm / adaptive RMSNorm, RoPE, attention, LoRA."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from openpi_mac.mlx_pi.metal import rms_affine


class RMSNorm(nn.Module):
    """Gemma RMSNorm: x / rms(x) * (1 + w), computed in float32, cast back to x.dtype."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.zeros((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array, cond: mx.array | None = None, *, fused: bool = False) -> tuple[mx.array, None]:
        if fused and x.ndim == 3 and x.shape[-1] <= 4096 and mx.default_device() == mx.gpu:
            return rms_affine(x, self.weight, self.eps, adaptive=False), None
        # mx.fast.rms_norm accumulates in float32; feeding float32 input keeps the (1 + w)
        # multiply in float32 too, matching openpi before the final cast.
        out = mx.fast.rms_norm(x.astype(mx.float32), 1.0 + self.weight, self.eps)
        return out.astype(x.dtype), None


class AdaRMSNorm(nn.Module):
    """pi0.5 adaptive RMSNorm: scale/shift/gate predicted from the flow-time embedding.

    out = rms(x) * (1 + scale) + shift ; the gate multiplies the following residual branch.
    """

    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dense = nn.Linear(cond_dim, 3 * dim)
        self.eps = eps

    def modulation(self, cond: mx.array) -> mx.array:
        """[B, cond_dim] -> [B, 3*dim] float32. Depends only on the flow time, so inference
        precomputes it once per step of the fixed time grid."""
        return self.dense(cond.astype(self.dense.weight.dtype)).astype(mx.float32)

    def __call__(self, x: mx.array, cond: mx.array, *, fused: bool = False) -> tuple[mx.array, mx.array]:
        return self.apply(x, self.modulation(cond), fused=fused)

    def apply(self, x: mx.array, mod: mx.array, *, fused: bool = False) -> tuple[mx.array, mx.array]:
        if fused and x.ndim == 3 and x.shape[-1] <= 4096 and mx.default_device() == mx.gpu:
            gate = mod[:, None, 2 * x.shape[-1] :].astype(x.dtype)
            return rms_affine(x, mod, self.eps, adaptive=True), gate
        if x.ndim == 3:
            mod = mod[:, None, :]
        scale, shift, gate = mx.split(mod, 3, axis=-1)
        normed = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps)
        out = normed * (1.0 + scale) + shift
        return out.astype(x.dtype), gate.astype(x.dtype)


def gated_residual(x: mx.array, y: mx.array, gate: mx.array | None) -> mx.array:
    return x + y if gate is None else x + y * gate


def rope_explicit(x: mx.array, positions: mx.array, base: float) -> mx.array:
    """RoPE with arbitrary per-token positions. x: [B, H, L, D], positions: [B, L] (int)."""
    d = x.shape[-1]
    inv_freq = 1.0 / (base ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
    ang = positions.astype(mx.float32)[:, None, :, None] * inv_freq  # [B,1,L,D/2]
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., : d // 2], xf[..., d // 2 :]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)


def apply_rope(x: mx.array, positions: mx.array | int, base: float) -> mx.array:
    """positions: int or [B] array -> tokens at offset + arange(L), fused kernel;
    [B, L] array -> explicit per-token positions."""
    if isinstance(positions, int) or positions.ndim <= 1:
        return mx.fast.rope(x, x.shape[-1], traditional=False, base=base, scale=1.0, offset=positions)
    return rope_explicit(x, positions, base)


class LoRALinear(nn.Module):
    """y = base(x) + (x @ A @ B) * alpha / r. The base layer may be quantized."""

    @staticmethod
    def wrap(linear: nn.Module, rank: int, alpha: float, dropout: float = 0.0) -> LoRALinear:
        if isinstance(linear, nn.QuantizedLinear):
            in_dim = linear.weight.shape[1] * 32 // linear.bits
            out_dim = linear.weight.shape[0]
        else:
            out_dim, in_dim = linear.weight.shape
        return LoRALinear(linear, in_dim, out_dim, rank, alpha, dropout)

    def __init__(self, base: nn.Module, in_dim: int, out_dim: int, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        bound = 1.0 / math.sqrt(in_dim)
        # LoRA params are kept in float32 (master precision) regardless of the base dtype.
        self.lora_a = mx.random.uniform(-bound, bound, (in_dim, rank), dtype=mx.float32)
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        h = self.dropout(x) if self.dropout is not None else x
        z = (h.astype(mx.float32) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(y.dtype)

    def fused(self) -> nn.Module:
        """Merge the adapter into a plain Linear (only for non-quantized bases)."""
        if isinstance(self.base, nn.QuantizedLinear):
            raise ValueError("merge LoRA before quantizing")
        w = self.base.weight
        delta = (self.scale * (self.lora_a @ self.lora_b)).T.astype(w.dtype)
        out = nn.Linear(w.shape[1], w.shape[0], bias="bias" in self.base)
        out.weight = w + delta
        if "bias" in self.base:
            out.bias = self.base.bias
        return out
