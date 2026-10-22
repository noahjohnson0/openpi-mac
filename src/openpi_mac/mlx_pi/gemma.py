"""Gemma decoder stacks for the PaliGemma backbone (2B) and the action expert (300M).

The two stacks share depth / head layout and are run layer-locked: at every layer the
action-expert queries attend over [prefix K/V from the VLM layer ; suffix K/V from the
expert layer]. Because the prefix never attends to the suffix (prefix-LM block mask), the
prefix K/V can be computed once ("prefill") and reused for every flow-matching step and,
in training, for the single denoising pass.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from openpi_mac.mlx_pi.config import GemmaConfig
from openpi_mac.mlx_pi.layers import AdaRMSNorm
from openpi_mac.mlx_pi.layers import RMSNorm
from openpi_mac.mlx_pi.layers import apply_rope
from openpi_mac.mlx_pi.layers import gated_residual

KV = tuple[mx.array, mx.array]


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

    def kv(self, x: mx.array, positions) -> KV:
        b, n, _ = x.shape
        k = self.k_proj(x).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return apply_rope(k, positions, self.rope_base), v

    def q(self, x: mx.array, positions) -> mx.array:
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return apply_rope(q, positions, self.rope_base)

    def attend(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None) -> mx.array:
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        b, _, n, _ = o.shape
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, n, -1))


class GemmaMLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.up_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_dim, cfg.width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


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
    ) -> tuple[mx.array | None, KV]:
        """Returns (new hidden, this layer's own K/V). With `past`, queries also attend to it."""
        h, gate = self.input_layernorm(x, cond)
        k, v = self.self_attn.kv(h, positions)
        if kv_only:
            return None, (k, v)
        q = self.self_attn.q(h, positions)
        if past is not None:
            kk, vv = mx.concatenate([past[0], k], axis=2), mx.concatenate([past[1], v], axis=2)
        else:
            kk, vv = k, v
        x = gated_residual(x, self.self_attn.attend(q, kk, vv, mask), gate)
        h, gate = self.post_attention_layernorm(x, cond)
        x = gated_residual(x, self.mlp(h), gate)
        return x, (k, v)


class GemmaStack(nn.Module):
    def __init__(self, cfg: GemmaConfig, vocab_size: int | None):
        super().__init__()
        self.cfg = cfg
        if vocab_size:
            self.embed_tokens = nn.Embedding(vocab_size, cfg.width)
        self.layers = [GemmaLayer(cfg) for _ in range(cfg.depth)]
        self.norm = AdaRMSNorm(cfg.width, cfg.width, cfg.eps) if cfg.adarms else RMSNorm(cfg.width, cfg.eps)
        self.checkpoint = False

    def _layer(self, i: int):
        layer = self.layers[i]
        return mx.checkpoint(layer) if self.checkpoint else layer

    def prefill(self, x: mx.array, positions, mask: mx.array | None) -> list[KV]:
        """Run the prefix through all layers and return per-layer K/V (post-RoPE).

        The prefix hidden state after the last layer is never used by pi0, so the last
        layer only computes K/V.
        """
        cache = []
        n = len(self.layers)
        for i in range(n):
            last = i == n - 1
            if self.checkpoint and not last:
                x, kv = mx.checkpoint(lambda x_, i_=i: self.layers[i_](x_, positions, mask))(x)
            else:
                x, kv = self.layers[i](x, positions, mask, kv_only=last)
            cache.append(kv)
        return cache

    def decode(self, x: mx.array, positions, mask: mx.array | None, cache: list[KV], cond: mx.array | None) -> mx.array:
        """Run suffix tokens through all layers, attending to the cached prefix K/V."""
        for i, layer in enumerate(self.layers):
            if self.checkpoint:
                x = mx.checkpoint(lambda x_, k_, v_, c_, l_=layer: l_(x_, positions, mask, c_, (k_, v_))[0])(
                    x, cache[i][0], cache[i][1], cond
                )
            else:
                x, _ = layer(x, positions, mask, cond, cache[i])
        x, _ = self.norm(x, cond)
        return x
