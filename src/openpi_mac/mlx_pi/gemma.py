"""Gemma decoder stacks for the PaliGemma backbone (2B) and the action expert (300M).

The two stacks share depth / head layout and are run layer-locked: at every layer the
action-expert queries attend over [prefix K/V from the VLM layer ; suffix K/V from the
expert layer]. Because the prefix never attends to the suffix (prefix-LM block mask), the
prefix K/V can be computed once ("prefill") and reused for every flow-matching step and,
in training, for the single denoising pass.
"""

from __future__ import annotations

from typing import Literal

import mlx.core as mx
import mlx.nn as nn
from openpi_mac.mlx_pi.config import GemmaConfig
from openpi_mac.mlx_pi.layers import AdaRMSNorm
from openpi_mac.mlx_pi.layers import RMSNorm
from openpi_mac.mlx_pi.layers import apply_rope
from openpi_mac.mlx_pi.layers import gated_residual
from openpi_mac.mlx_pi.metal import residual_adarms

KV = tuple[mx.array, mx.array]
AttentionLayout = Literal["plain", "packed", "split-kv", "differentiable"]


def split_kv_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Stack single-token GQA heads for MLX 0.32.5's split-KV kernel."""
    batch, heads, tokens, dim = q.shape
    query = q.transpose(0, 2, 1, 3).reshape(batch, tokens * heads, 1, dim)
    out = mx.fast.scaled_dot_product_attention(query, k, v, scale=scale)
    return out.reshape(batch, tokens, heads * dim)


def differentiable_attention(q: mx.array, k: mx.array, v: mx.array, scale: float, mask: mx.array | None) -> mx.array:
    """Attention from separate matmuls, whose backward pass reuses the forward scores.

    MLX's fused attention recomputes them to differentiate. Heads share one K/V head and one key mask, so
    they become rows of a single product.
    """
    b, heads, n, d = q.shape
    scores = (q.transpose(0, 2, 1, 3).reshape(b, 1, n * heads, d) * scale) @ k.swapaxes(-1, -2)
    if mask is not None:
        scores = mx.where(mask, scores, mx.array(-float("inf"), scores.dtype))
    return (mx.softmax(scores, axis=-1, precise=True) @ v).reshape(b, n, heads * d)


class GemmaAttention(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.rope_base = cfg.rope_base
        self.scale = cfg.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.width, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.width, bias=False)

    def qkv(self, x: mx.array, positions) -> tuple[mx.array, mx.array, mx.array]:
        if "qkv_proj" not in self:
            return self.q(x, positions), *self.kv(x, positions)
        b, n, _ = x.shape
        hq, hk = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        qkv = self.qkv_proj(x)
        q = qkv[..., :hq].reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = qkv[..., hq : hq + hk].reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = qkv[..., hq + hk :].reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return apply_rope(q, positions, self.rope_base), apply_rope(k, positions, self.rope_base), v

    def kv(self, x: mx.array, positions) -> KV:
        if "qkv_proj" in self:
            return self.qkv(x, positions)[1:]
        b, n, _ = x.shape
        k = self.k_proj(x).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return apply_rope(k, positions, self.rope_base), v

    def q(self, x: mx.array, positions) -> mx.array:
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return apply_rope(q, positions, self.rope_base)

    def attend(
        self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None, *, attention_layout: AttentionLayout = "plain"
    ) -> mx.array:
        b, h, n, d = q.shape
        shared = k.shape[1] == 1 and (mask is None or mask.shape[-2] == 1)
        if attention_layout == "differentiable" and shared:
            return self.o_proj(differentiable_attention(q, k, v, self.scale, mask))
        if (attention_layout == "split-kv" and mask is None and d == 256
                and k.shape[1] == 1 and 32 < n * h <= 128 and k.shape[2] >= 128
                and q.dtype in (mx.bfloat16, mx.float16) and mx.default_device() == mx.gpu):
            return self.o_proj(split_kv_attention(q, k, v, self.scale))
        # Heads that share keys and a mask can become rows of one larger matmul.
        pack = attention_layout in ("packed", "split-kv") and shared
        if pack:
            q = q.transpose(0, 2, 1, 3).reshape(b, 1, n * h, d)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj((o if pack else o.transpose(0, 2, 1, 3)).reshape(b, n, -1))


class GemmaMLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.checkpoint_activation = False
        self.gate_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.up_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_dim, cfg.width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if "gate_up_proj" in self:
            g, u = mx.split(self.gate_up_proj(x), 2, axis=-1)
            return self.down_proj(nn.gelu_approx(g) * u)
        g, u = self.gate_proj(x), self.up_proj(x)
        if self.checkpoint_activation:
            # Save the two expensive projection results. Rebuild the large
            # elementwise intermediates when differentiating the down projection.
            return nn.utils.checkpoint(self.down_proj, self._down)(g, u)
        return self._down(g, u)

    def _down(self, gate, up):
        return self.down_proj(nn.gelu_approx(gate) * up)


class GemmaLayer(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        norm = (lambda: AdaRMSNorm(cfg.width, cfg.width, cfg.eps)) if cfg.adarms else (lambda: RMSNorm(cfg.width, cfg.eps))
        self.input_layernorm = norm()
        self.self_attn = GemmaAttention(cfg)
        self.post_attention_layernorm = norm()
        self.mlp = GemmaMLP(cfg)

    def __call__(
        self,
        x: mx.array,
        positions,
        mask: mx.array | None,
        cond: mx.array | None = None,
        past: KV | None = None,
        kv_only: bool = False,
        mods: tuple[mx.array, mx.array] | None = None,
        attention_layout: AttentionLayout = "plain",
        fused_norm: bool = False,
    ) -> tuple[mx.array | None, KV]:
        """Returns (new hidden, this layer's own K/V). With `past`, queries also attend to it.
        `mods`: precomputed adaRMS modulations (input, post-attention) replacing `cond`."""
        if mods is not None:
            h, gate = self.input_layernorm.apply(x, mods[0], fused=fused_norm)
        else:
            h, gate = self.input_layernorm(x, cond, fused=fused_norm)
        if kv_only:
            return None, self.self_attn.kv(h, positions)
        y, kv = self.attention(h, positions, mask, past, attention_layout=attention_layout)
        x = gated_residual(x, y, gate)
        if mods is not None:
            h, gate = self.post_attention_layernorm.apply(x, mods[1], fused=fused_norm)
        else:
            h, gate = self.post_attention_layernorm(x, cond, fused=fused_norm)
        x = gated_residual(x, self.mlp(h), gate)
        return x, kv

    def attention(
        self, h: mx.array, positions, mask: mx.array | None, past: KV | None, *, attention_layout: AttentionLayout,
    ) -> tuple[mx.array, KV]:
        q, k, v = self.self_attn.qkv(h, positions)
        if past is None:
            keys, values = k, v
        else:
            keys = mx.concatenate([past[0], k], axis=2)
            values = mx.concatenate([past[1], v], axis=2)
        return self.self_attn.attend(q, keys, values, mask, attention_layout=attention_layout), (k, v)


class GemmaStack(nn.Module):
    def __init__(self, cfg: GemmaConfig, vocab_size: int | None):
        super().__init__()
        self.cfg = cfg
        if vocab_size:
            self.embed_tokens = nn.Embedding(vocab_size, cfg.width)
        self.layers = [GemmaLayer(cfg) for _ in range(cfg.depth)]
        self.norm = AdaRMSNorm(cfg.width, cfg.width, cfg.eps) if cfg.adarms else RMSNorm(cfg.width, cfg.eps)
        self.checkpoint = False

    def prefill(self, x: mx.array, positions, mask: mx.array | None, *, fused_norm: bool = False) -> list[KV]:
        """Run the prefix through all layers and return per-layer K/V (post-RoPE).

        The prefix hidden state after the last layer is never used by pi0, so the last
        layer only computes K/V.
        """
        cache = []
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            run = nn.utils.checkpoint(layer) if self.checkpoint and not last else layer
            x, kv = run(x, positions, mask, kv_only=last, fused_norm=fused_norm)
            cache.append(kv)
        return cache

    def modulations(self, cond: mx.array) -> list:
        """All adaRMS modulations for one flow time: [(in, post) per layer] + [final]."""
        mods = [(l.input_layernorm.modulation(cond), l.post_attention_layernorm.modulation(cond)) for l in self.layers]
        return mods + [self.norm.modulation(cond)]

    def decode(
        self, x: mx.array, positions, mask: mx.array | None, cache: list[KV], cond: mx.array | None,
        mods: list | None = None, *, attention_layout: AttentionLayout = "plain", fused_residual: bool = False,
    ) -> mx.array:
        """Run suffix tokens through all layers, attending to the cached prefix K/V."""
        if mods is not None:
            if fused_residual and x.shape[-1] <= 4096 and mx.default_device() == mx.gpu:
                return self._decode_fused_residual(x, positions, mask, cache, mods, attention_layout=attention_layout)
            for i, layer in enumerate(self.layers):
                x, _ = layer(x, positions, mask, None, cache[i], mods=mods[i], attention_layout=attention_layout)
            return self.norm.apply(x, mods[-1])[0]
        for i, layer in enumerate(self.layers):
            run = nn.utils.checkpoint(layer) if self.checkpoint else layer
            x, _ = run(x, positions, mask, cond, cache[i], attention_layout=attention_layout)
        x, _ = self.norm(x, cond)
        return x

    def _decode_fused_residual(
        self, x: mx.array, positions, mask: mx.array | None, cache: list[KV], mods: list,
        *, attention_layout: AttentionLayout,
    ) -> mx.array:
        """Carry each normalized activation forward alongside the rounded residual."""
        h, _ = self.layers[0].input_layernorm.apply(x, mods[0][0], fused=True)
        following = [layer.input_layernorm for layer in self.layers[1:]] + [self.norm]
        next_mods = [pair[0] for pair in mods[1:-1]] + [mods[-1]]
        for i, (layer, norm, next_mod) in enumerate(zip(self.layers, following, next_mods, strict=True)):
            y, _ = layer.attention(h, positions, mask, cache[i], attention_layout=attention_layout)
            pre, post = mods[i]
            x, h = residual_adarms(x, y, pre, post, layer.post_attention_layernorm.eps)
            x, h = residual_adarms(x, layer.mlp(h), post, next_mod, norm.eps)
        return h
