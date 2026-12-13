"""Gemma 2B prefix pass (PaliGemma language model) as one Metal program, writing the expert's KV cache.

Follows the tuned BF16 MLX path (`--tuned`): Gemma RMSNorm through the fused rms_affine kernel, q/k/v,
o, gate, up and down projections routed like MLX's matmul (regular NAX tiles, split-K for k/v and down),
RoPE at positions 0..P-1, residual adds rounded as MLX's separate adds. Two fusions keep MLX's rounding:
GELU(gate) * up runs in the gate/up GEMM epilogue and the residual add in the o and down epilogues.

With INT8 projections (`int8`, from openpi_mac.metal_engine.quantize) it follows MLX's
`--prefill-quant metal-int8` path instead: each projection quantizes its SmoothQuant-scaled input per
row and multiplies INT8 codes on the tensor units with MLX's kernels (int8.metal); the down projection
uses 4096-wide scale groups at horizon 10 and stays BF16 otherwise.

The one deliberate difference is attention: MLX runs maskless head-dim-256 attention unfused (bf16
scores, softmax, matmul); the engine uses the fused NAX kernel, which keeps scores in float32 and is
closer to a float32 reference (tests/test_metal_engine.py::test_prefix_attention_matches_mlx).
`mlx_attention=True` runs MLX's unfused sequence instead, so a whole chunk can be checked bit for bit.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine import ops
from openpi_mac.metal_engine.host import Buffer, Context, Program

BF16 = 2


@dataclasses.dataclass
class Int8Projection:
    codes: np.ndarray  # int8 [out, padded in]
    scales: np.ndarray  # float32 [out] or [out, groups]
    inverse: np.ndarray | None  # float32 [in]: 1 / SmoothQuant scale
    block: int | None = None  # K group width (grouped down projection)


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
    int8: list[dict[str, Int8Projection]] | None = None  # per layer, by projection name

    @property
    def depth(self) -> int:
        return len(self.input_norm)


class PrefixEncoder:
    """x [tokens, width] bf16 -> per-layer post-RoPE K and V, written to `kv` (layer-major K, V blocks of
    `cache_rows` rows, as ExpertDenoiser.kv)."""

    def __init__(self, ctx: Context, w: PrefixWeights, *, tokens: int, kv: Buffer, cache_rows: int,
                 own_program: bool = True, max_tokens: int | None = None, mlx_attention: bool = False):
        """`mlx_attention` replaces the fused attention with MLX's unfused fallback, reproduced exactly
        (slower; for parity checks against the MLX policy)."""
        self.ctx, self.w, self.tokens = ctx, w, tokens
        self.mlx_attention = mlx_attention
        self.kv, self.cache_rows = kv, cache_rows
        t, wd, hd = max(tokens, max_tokens or 0), w.width, w.head_dim
        self.max_tokens = t
        up = lambda a: ctx.array(np.ascontiguousarray(a))  # noqa: E731
        self.input_norm = [up(a.astype(np.float32)) for a in w.input_norm]
        self.post_norm = [up(a.astype(np.float32)) for a in w.post_norm]
        if w.int8 is None:
            self.q, self.k, self.v, self.o = (list(map(up, x)) for x in (w.q, w.k, w.v, w.o))
            self.gate_up = [up(ops.interleave_gate_up(g.T, u.T).T) for g, u in zip(w.gate, w.up, strict=True)]
            self.down = list(map(up, w.down))
        else:  # BF16 weights only where a projection stays unquantized
            self.down = [None if "down" in q8 or last else up(d)
                         for q8, d, last in zip(w.int8, w.down, [False] * (w.depth - 1) + [True], strict=True)]
        self.x = ctx.alloc(t * wd * BF16)
        self.h = ctx.alloc(t * wd * BF16)
        self.qb = ctx.alloc(t * w.heads * hd * BF16)
        self.att = ctx.alloc(t * w.heads * hd * BF16)
        self.act = ctx.alloc(t * w.mlp_dim * BF16)
        self.scratch = ctx.alloc(max(4 * t * wd, 2 * t * hd) * 4)
        self.scores = ctx.alloc(w.heads * t * t * BF16) if mlx_attention else None
        self.int8 = None
        if w.int8 is not None:
            self.int8 = [{name: (up(p.codes), up(p.scales), None if p.inverse is None else up(p.inverse), p)
                          for name, p in layer.items()} for layer in w.int8]
            widest = max(p.codes.shape[1] for layer in w.int8 for p in layer.values())
            self.codes = ctx.alloc(t * widest)
            self.code_scales = ctx.alloc(t * max(1, w.mlp_dim // 4096) * 4)
            # Second and third code sets for projections that share an input (k | v | q, gate | up).
            self.codes2, self.scales2 = ctx.alloc(t * w.width), ctx.alloc(t * 4)
            self.codes3, self.scales3 = ctx.alloc(t * w.width), ctx.alloc(t * 4)
        self.program = self.record() if own_program else None

    def _k(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer) * self.cache_rows * self.w.head_dim * BF16

    def _v(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer + 1) * self.cache_rows * self.w.head_dim * BF16

    def record(self, prog: Program | None = None, tokens: int | None = None, cache_rows: int | None = None) -> Program:
        """Append this stage's dispatches to `prog` (a new program if None)."""
        if tokens is not None:
            if tokens > self.max_tokens:
                raise ValueError("more prefix tokens than the buffers were sized for")
            self.tokens, self.cache_rows = tokens, cache_rows
        ctx, w, t = self.ctx, self.w, self.tokens
        wd, hd, heads = w.width, w.head_dim, w.heads
        prog = ctx.program() if prog is None else prog
        if self.int8 is not None:
            return self._record_int8(prog)
        for i in range(w.depth):
            ops.rms_affine(ctx, prog, self.x, self.input_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
            for weight, dest in ((self.k[i], self._k(i)), (self.v[i], self._v(i))):
                ops.matmul(ctx, prog, self.h, weight, dest, t, hd, wd, transpose_b=False, scratch=self.scratch)
            ops.rope(ctx, prog, self._k(i), t, 1, hd, base=w.rope_base)
            if i + 1 == w.depth:
                break  # The last layer only provides keys and values.
            ops.matmul(ctx, prog, self.h, self.q[i], self.qb, t, heads * hd, wd, transpose_b=False,
                       scratch=self.scratch)
            ops.rope(ctx, prog, self.qb, t, heads, hd, base=w.rope_base)
            self._attention(prog, i)
            ops.matmul(ctx, prog, self.att, self.o[i], self.x, t, wd, heads * hd, transpose_b=False,
                       scratch=self.scratch, epilogue=ops.EPI_RESIDUAL, c=self.x)
            ops.rms_affine(ctx, prog, self.x, self.post_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
            ops.matmul(ctx, prog, self.h, self.gate_up[i], self.act, t, 2 * w.mlp_dim, wd, transpose_b=False,
                       scratch=self.scratch, epilogue=ops.EPI_GELU_MUL)
            ops.matmul(ctx, prog, self.act, self.down[i], self.x, t, wd, w.mlp_dim, transpose_b=False,
                       scratch=self.scratch, epilogue=ops.EPI_RESIDUAL, c=self.x)
        return prog

    def _attention(self, prog: Program, layer: int) -> None:
        ctx, w, t = self.ctx, self.w, self.tokens
        hd, heads = w.head_dim, w.heads
        if self.mlx_attention:
            ops.attention_unfused(ctx, prog, self.qb, self._k(layer), self._v(layer), self.att, self.scores,
                                  heads=heads, tokens=t, head_dim=hd, scale=hd ** -0.5)
            return
        # 16-query blocks: twice as fast as MLX's 64-query tiling here, same per-row arithmetic.
        ops.attention(ctx, prog, self.qb, self._k(layer), self._v(layer), self.att, heads=heads, kv_heads=1,
                      q_len=t, k_len=t, head_dim=hd, scale=hd ** -0.5, q_strides=(0, hd, heads * hd),
                      k_strides=(0, 0, hd), v_strides=(0, 0, hd), o_strides=(0, hd, heads * hd),
                      tiling=(16, 32, 1, 2))

    def _project(self, prog: Program, layer: int, name: str, x: Buffer, rows: int, k: int, out, *,
                 residual: bool = False) -> None:
        """out = INT8 projection `name` of x [rows, k] (MLX's _Int8Linear), plus x_residual if requested."""
        ctx = self.ctx
        codes, scales, inverse, p = self.int8[layer][name]
        n, padded = p.codes.shape
        epilogue = ops.I8_RESIDUAL if residual else ops.I8_STORE
        if p.block is None:
            ops.quantize_rows(ctx, prog, x, self.codes, self.code_scales, rows, k, inverse=inverse, padded=padded)
            ops.int8_matmul(ctx, prog, self.codes, codes, self.code_scales, scales, out, rows, n, padded,
                            epilogue=epilogue, c=out if residual else None)
        else:
            groups = k // p.block
            ops.quantize_rows(ctx, prog, x, self.codes, self.code_scales, rows * groups, p.block, inverse=inverse,
                              groups=groups)
            ops.grouped_int8(ctx, prog, self.codes, codes, self.code_scales, scales, out, rows, n, k, block=p.block,
                             epilogue=epilogue, c=out if residual else None)

    def _shared_input(self, prog: Program, layer: int, names: list[str], x: Buffer, rows: int, k: int):
        """Quantize x once per projection in `names` (one dispatch); returns their (codes, scales)."""
        slots = [(self.codes, self.code_scales), (self.codes2, self.scales2), (self.codes3, self.scales3)]
        padded = self.int8[layer][names[0]][3].codes.shape[1]
        outputs = [(self.int8[layer][name][2], *slots[j]) for j, name in enumerate(names)]
        if any(inverse is None for inverse, _, _ in outputs):
            raise ValueError("shared-input quantization expects SmoothQuant scales")
        ops.quantize_rows_multi(self.ctx, prog, x, outputs, rows, k, padded=padded)
        return slots[: len(names)]

    def _matmul8(self, prog: Program, layer: int, name: str, codes: Buffer, scales: Buffer, out, rows: int) -> None:
        weight, w_scales, _, p = self.int8[layer][name]
        n, padded = p.codes.shape
        ops.int8_matmul(self.ctx, prog, codes, weight, scales, w_scales, out, rows, n, padded)

    def _record_int8(self, prog: Program) -> Program:
        ctx, w, t = self.ctx, self.w, self.tokens
        wd, hd, heads = w.width, w.head_dim, w.heads
        for i in range(w.depth):
            last = i + 1 == w.depth
            ops.rms_affine(ctx, prog, self.x, self.input_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
            names = ["k", "v"] if last else ["k", "v", "q"]
            for name, (codes, scales) in zip(names, self._shared_input(prog, i, names, self.h, t, wd), strict=True):
                dest = {"k": self._k(i), "v": self._v(i), "q": self.qb}[name]
                self._matmul8(prog, i, name, codes, scales, dest, t)
            ops.rope(ctx, prog, self._k(i), t, 1, hd, base=w.rope_base)
            if last:
                break
            ops.rope(ctx, prog, self.qb, t, heads, hd, base=w.rope_base)
            self._attention(prog, i)
            self._project(prog, i, "o", self.att, t, heads * hd, self.x, residual=True)
            ops.rms_affine(ctx, prog, self.x, self.post_norm[i], self.h, t, wd, eps=w.eps, adaptive=False)
            # gate and up quantize the same input with their own smoothing, then share one GEMM pass.
            (gate_codes, gate_scales), (up_codes, up_scales) = self._shared_input(prog, i, ["gate", "up"], self.h, t, wd)
            (gate_w, gate_s, _, gate), (up_w, up_s, _, _) = self.int8[i]["gate"], self.int8[i]["up"]
            ops.int8_gate_up(ctx, prog, gate_codes, up_codes, gate_w, up_w, gate_scales, up_scales, gate_s, up_s,
                             self.act, t, w.mlp_dim, gate.codes.shape[1])
            if "down" in self.int8[i]:
                self._project(prog, i, "down", self.act, t, w.mlp_dim, self.x, residual=True)
            else:
                ops.matmul(ctx, prog, self.act, self.down[i], self.x, t, wd, w.mlp_dim, transpose_b=False,
                           scratch=self.scratch, epilogue=ops.EPI_RESIDUAL, c=self.x)
        return prog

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
