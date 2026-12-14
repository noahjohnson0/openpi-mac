"""Gemma 2B prefix pass (PaliGemma language model) as one Metal program, writing the expert's KV cache.

Follows the tuned BF16 MLX path (`--tuned`): Gemma RMSNorm through the fused rms_affine kernel, q/k/v,
o, gate, up and down projections routed like MLX's matmul (regular NAX tiles, split-K for k/v and down),
RoPE at positions 0..P-1, residual adds rounded as MLX's separate adds. Two fusions keep MLX's rounding:
GELU(gate) * up runs in the gate/up GEMM epilogue and the residual add in the o and down epilogues.

The one deliberate difference is attention: MLX runs maskless head-dim-256 attention unfused (bf16
scores, softmax, matmul); the engine uses the fused NAX kernel, which keeps scores in float32 and is
closer to a float32 reference (tests/test_metal_engine.py::test_prefix_attention_matches_mlx).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine import ops
from openpi_mac.metal_engine.host import Buffer, Context, Program

BF16 = 2


@dataclasses.dataclass
class PrefixWeights:
    """Gemma 2B layers. Projections are bf16 bit patterns in [in, out] (KN) layout."""

    width: int
    mlp_dim: int
    heads: int
    head_dim: int
    eps: float
    rope_base: float
    input_norm: list[np.ndarray]  # float32 [width]
    post_norm: list[np.ndarray]
    q: list[np.ndarray]  # [width, heads * head_dim]
    k: list[np.ndarray]  # [width, head_dim]
    v: list[np.ndarray]
    o: list[np.ndarray]  # [heads * head_dim, width]
    gate: list[np.ndarray]  # [width, mlp_dim]
    up: list[np.ndarray]
    down: list[np.ndarray]  # [mlp_dim, width]

    @property
    def depth(self) -> int:
        return len(self.q)


class PrefixEncoder:
    """x [tokens, width] bf16 -> per-layer post-RoPE K and V, written to `kv` (layer-major K, V blocks of
    `cache_rows` rows, as ExpertDenoiser.kv)."""

    def __init__(self, ctx: Context, w: PrefixWeights, *, tokens: int, kv: Buffer, cache_rows: int,
                 own_program: bool = True, max_tokens: int | None = None):
        self.ctx, self.w, self.tokens = ctx, w, tokens
        self.kv, self.cache_rows = kv, cache_rows
        t, wd, hd = max(tokens, max_tokens or 0), w.width, w.head_dim
        self.max_tokens = t
        up = lambda a: ctx.array(np.ascontiguousarray(a))  # noqa: E731
        self.input_norm = [up(a.astype(np.float32)) for a in w.input_norm]
        self.post_norm = [up(a.astype(np.float32)) for a in w.post_norm]
        # The last layer only provides keys and values, so it keeps separate k and v projections.
        self.fused = w.depth - 1 if ctx.options.prefix_qkv else 0
        self.qkv = [up(ops.pack_qkv(w.q[i].T, w.k[i].T, w.v[i].T, hd).T) for i in range(self.fused)]
        self.q, self.k, self.v = ([None] * self.fused + [up(a) for a in x[self.fused:]] for x in (w.q, w.k, w.v))
        self.o = list(map(up, w.o))
        self.gate_up = [up(ops.interleave_gate_up(g.T, u.T).T) for g, u in zip(w.gate, w.up, strict=True)]
        self.down = list(map(up, w.down))
        self.x = ctx.alloc(t * wd * BF16)
        self.h = ctx.alloc(t * wd * BF16)
        self.qb = ctx.alloc(t * w.heads * hd * BF16)
        self.att = ctx.alloc(t * w.heads * hd * BF16)
        self.act = ctx.alloc(t * w.mlp_dim * BF16)
        self.scratch = ctx.alloc(max(4 * t * wd, 2 * t * hd) * 4)
        self.program = self.record() if own_program else None

    def _k(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer) * self.cache_rows * self.w.head_dim * BF16

    def _v(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer + 1) * self.cache_rows * self.w.head_dim * BF16

    def record(self, prog: Program | None = None, tokens: int | None = None, cache_rows: int | None = None,
               on_cache=None) -> Program:
        """Append this stage's dispatches to `prog` (a new program if None). `on_cache(layer)` is called after the
        dispatches that complete a layer's keys and values."""
        if tokens is not None:
            if tokens > self.max_tokens:
                raise ValueError("more prefix tokens than the buffers were sized for")
            self.tokens, self.cache_rows = tokens, cache_rows
        ctx, w, t = self.ctx, self.w, self.tokens
        wd, hd, heads = w.width, w.head_dim, w.heads
        prog = ctx.program() if prog is None else prog
        for i in range(w.depth):
            prog.role = "prefill.norm"
            ops.rms_affine(ctx, prog, self.x, self.input_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
            if i < self.fused:
                prog.role = "prefill.qkv"
                ops.gemm(ctx, prog, self.h, self.qkv[i], self.qb, t, (heads + 2) * hd, wd, transpose_b=False,
                         epilogue=ops.EPI_PREFIX_QKV, heads=(hd, hd), ldd=heads * hd, rope_base=w.rope_base,
                         caches=(self._k(i), self._v(i)), tile=ops.PREFIX_QKV_TILE)
                if on_cache is not None:
                    on_cache(i)
                self._record_rest(prog, i)
                continue
            for weight, dest in ((self.k[i], self._k(i)), (self.v[i], self._v(i))):
                prog.role = "prefill.kv"
                ops.matmul(ctx, prog, self.h, weight, dest, t, hd, wd, transpose_b=False, scratch=self.scratch)
            prog.role = "prefill.rope"
            ops.rope(ctx, prog, self._k(i), t, 1, hd, base=w.rope_base)
            if on_cache is not None:
                on_cache(i)
            if i + 1 == w.depth:
                break  # The last layer only provides keys and values.
            prog.role = "prefill.q"
            ops.matmul(ctx, prog, self.h, self.q[i], self.qb, t, heads * hd, wd, transpose_b=False,
                       scratch=self.scratch)
            prog.role = "prefill.rope"
            ops.rope(ctx, prog, self.qb, t, heads, hd, base=w.rope_base)
            self._record_rest(prog, i)
        return prog

    def _record_rest(self, prog: Program, i: int) -> None:
        """Layer i after its q, k and v: attention, output projection and MLP."""
        ctx, w, t = self.ctx, self.w, self.tokens
        wd, hd, heads = w.width, w.head_dim, w.heads
        prog.role = "prefill.attention"
        ops.attention(ctx, prog, self.qb, self._k(i), self._v(i), self.att, heads=heads, kv_heads=1, q_len=t,
                      k_len=t, head_dim=hd, scale=hd ** -0.5, q_strides=(0, hd, heads * hd),
                      k_strides=(0, 0, hd), v_strides=(0, 0, hd), o_strides=(0, hd, heads * hd),
                      tiling=(16, 32, 1, 2))  # 16-query blocks instead of 64
        prog.role = "prefill.o"
        ops.matmul(ctx, prog, self.att, self.o[i], self.x, t, wd, heads * hd, transpose_b=False,
                   scratch=self.scratch, epilogue=ops.EPI_RESIDUAL, c=self.x)
        prog.role = "prefill.norm"
        ops.rms_affine(ctx, prog, self.x, self.post_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
        prog.role = "prefill.gate_up"
        ops.matmul(ctx, prog, self.h, self.gate_up[i], self.act, t, 2 * w.mlp_dim, wd, transpose_b=False,
                   scratch=self.scratch, epilogue=ops.EPI_GELU_MUL)
        prog.role = "prefill.down"
        ops.matmul(ctx, prog, self.act, self.down[i], self.x, t, wd, w.mlp_dim, transpose_b=False,
                   scratch=self.scratch, epilogue=ops.EPI_RESIDUAL, c=self.x)

    def __call__(self, x: np.ndarray):
        """x: [tokens, width] bf16 bits. Returns run statistics; the cache holds the result."""
        self.x.write(np.ascontiguousarray(x, dtype=np.uint16))
        return self.program.run()


def prefix_weights_from_mlx(model) -> PrefixWeights:
    """Read Gemma 2B parameters from a tuned MLX model (KN layout for the VLM; load time only)."""
    import mlx.core as mx

    cfg = model.cfg.vlm

    def bits(a):
        return np.array(a.astype(mx.bfloat16).view(mx.uint16))

    def kn(linear):
        if "weight_kn" in linear:
            return bits(linear.weight_kn)
        return np.ascontiguousarray(bits(linear.weight).T)

    layers = model.vlm.layers
    return PrefixWeights(
        width=cfg.width, mlp_dim=cfg.mlp_dim, heads=cfg.num_heads, head_dim=cfg.head_dim, eps=cfg.eps,
        rope_base=cfg.rope_base,
        input_norm=[np.array(l.input_layernorm.weight.astype(mx.float32)) for l in layers],
        post_norm=[np.array(l.post_attention_layernorm.weight.astype(mx.float32)) for l in layers],
        q=[kn(l.self_attn.q_proj) for l in layers], k=[kn(l.self_attn.k_proj) for l in layers],
        v=[kn(l.self_attn.v_proj) for l in layers], o=[kn(l.self_attn.o_proj) for l in layers],
        gate=[kn(l.mlp.gate_proj) for l in layers], up=[kn(l.mlp.up_proj) for l in layers],
        down=[kn(l.mlp.down_proj) for l in layers],
    )
