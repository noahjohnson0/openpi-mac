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
from openpi_mac.mlx_pi.attention import pack_queries
from openpi_mac.mlx_pi.attention import segmented_attention

from openpi_mac.mlx_pi.config import GemmaConfig
from openpi_mac.mlx_pi.layers import AdaRMSNorm
from openpi_mac.mlx_pi.layers import RMSNorm
from openpi_mac.mlx_pi.layers import apply_rope
from openpi_mac.mlx_pi.layers import gated_residual
from openpi_mac.mlx_pi.metal import residual_adarms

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

    def attend(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None,
               mode: str = "plain", past: KV | None = None) -> mx.array:
        b, _, n, _ = q.shape
        # Packing is valid when all query heads share the same keys and mask.
        pack = mode in ("packed", "segmented") and k.shape[1] == 1 and (mask is None or mask.shape[-2] == 1)
        if pack:
            q = pack_queries(q)
        if mode == "segmented" and pack and past is not None:
            o = segmented_attention(q, past, k, v, mask, self.scale)
        else:
            if past is not None:
                k, v = mx.concatenate([past[0], k], axis=2), mx.concatenate([past[1], v], axis=2)
            kwargs = {"force_fused": True} if mode == "fused" and self.head_dim == 256 and n > 8 else {}
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask, **kwargs)
        return self.o_proj((o if pack else o.transpose(0, 2, 1, 3)).reshape(b, n, -1))


class GemmaMLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.up_proj = nn.Linear(cfg.width, cfg.mlp_dim, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_dim, cfg.width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if "gate_up_proj" in self:
            g, u = mx.split(self.gate_up_proj(x), 2, axis=-1)
            return self.down_proj(nn.gelu_approx(g) * u)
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
        mods: tuple[mx.array, mx.array] | None = None,
        attention: str = "plain",
        fused_norm: bool = False,
        update_cache: str | None = None,
    ) -> tuple[mx.array | None, KV]:
        """Returns (new hidden, this layer's own K/V). With `past`, queries also attend to it.
        `mods`: precomputed adaRMS modulations (input, post-attention) replacing `cond`."""
        if mods is not None:
            h, gate = self.input_layernorm.apply(x, mods[0], fused=fused_norm)
        else:
            h, gate = self.input_layernorm(x, cond, fused=fused_norm)
        if kv_only:
            return None, self.self_attn.kv(h, positions)
        y, kv = self.attention(h, positions, mask, past, attention, update_cache=update_cache)
        x = gated_residual(x, y, gate)
        if mods is not None:
            h, gate = self.post_attention_layernorm.apply(x, mods[1], fused=fused_norm)
        else:
            h, gate = self.post_attention_layernorm(x, cond, fused=fused_norm)
        x = gated_residual(x, self.mlp(h), gate)
        return x, kv

    def attention(
        self, h: mx.array, positions, mask: mx.array | None, past: KV | None,
        mode: str, *, update_cache: str | None,
    ) -> tuple[mx.array, KV]:
        q, k, v = self.self_attn.qkv(h, positions)
        if update_cache:
            assert past is not None
            if update_cache == "dynamic":
                start = mx.array([past[0].shape[2] - k.shape[2]], dtype=mx.int32)
                k, v = (mx.slice_update(buf, suffix, start, (2,)) for buf, suffix in zip(past, (k, v), strict=True))
            else:
                # Clone the array descriptors so assignment can build a static
                # slice update without changing the previous step's inputs.
                keys, values = map(mx.array, past)
                keys[:, :, -k.shape[2] :, :] = k
                values[:, :, -v.shape[2] :, :] = v
                k, v = keys, values
            past = None
        return self.self_attn.attend(q, k, v, mask, mode, past), (k, v)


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

    def prefill(self, x: mx.array, positions, mask: mx.array | None,
                *, attention: str = "plain", fused_norm: bool = False) -> list[KV]:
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
                x, kv = self.layers[i](x, positions, mask, kv_only=last, attention=attention, fused_norm=fused_norm)
            cache.append(kv)
        return cache

    def modulations(self, cond: mx.array) -> list:
        """All adaRMS modulations for one flow time: [(in, post) per layer] + [final]."""
        mods = [(l.input_layernorm.modulation(cond), l.post_attention_layernorm.modulation(cond)) for l in self.layers]
        return mods + [self.norm.modulation(cond)]

    def decode(
        self, x: mx.array, positions, mask: mx.array | None, cache: list[KV], cond: mx.array | None,
        mods: list | None = None, *, attention: str = "plain", fused_norm: bool = False, update_cache: str | None = None,
        fused_residual: bool = False,
    ) -> mx.array:
        """Run suffix tokens through all layers, attending to the cached prefix K/V."""
        if mods is not None:
            if fused_residual and x.shape[-1] <= 4096 and mx.default_device() == mx.gpu:
                return self._decode_fused_residual(x, positions, mask, cache, mods, attention, update_cache=update_cache)
            for i, layer in enumerate(self.layers):
                x, kv = layer(x, positions, mask, None, cache[i], mods=mods[i], attention=attention,
                              fused_norm=fused_norm, update_cache=update_cache)
                if update_cache:
                    cache[i] = kv
            return self.norm.apply(x, mods[-1], fused=fused_norm)[0]
        for i, layer in enumerate(self.layers):
            if self.checkpoint:
                x = mx.checkpoint(lambda x_, k_, v_, c_, l_=layer: l_(x_, positions, mask, c_, (k_, v_))[0])(
                    x, cache[i][0], cache[i][1], cond
                )
            else:
                x, kv = layer(x, positions, mask, cond, cache[i], attention=attention, fused_norm=fused_norm,
                              update_cache=update_cache)
                if update_cache:
                    cache[i] = kv
        x, _ = self.norm(x, cond, fused=fused_norm)
        return x

    def _decode_fused_residual(
        self, x: mx.array, positions, mask: mx.array | None, cache: list[KV], mods: list,
        attention: str, *, update_cache: str | None,
    ) -> mx.array:
        """Carry each normalized activation forward alongside the rounded residual."""
        h, _ = self.layers[0].input_layernorm.apply(x, mods[0][0], fused=True)
        following = [layer.input_layernorm for layer in self.layers[1:]] + [self.norm]
        next_mods = [pair[0] for pair in mods[1:-1]] + [mods[-1]]
        for i, (layer, norm, next_mod) in enumerate(zip(self.layers, following, next_mods, strict=True)):
            y, kv = layer.attention(h, positions, mask, cache[i], attention, update_cache=update_cache)
            if update_cache:
                cache[i] = kv
            pre, post = mods[i]
            x, h = residual_adarms(x, y, pre, post, layer.post_attention_layernorm.eps)
            x, h = residual_adarms(x, layer.mlp(h), post, next_mod, norm.eps)
        return h
