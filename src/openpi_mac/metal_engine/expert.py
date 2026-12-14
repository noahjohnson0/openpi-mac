"""π0.5 action-expert flow denoising as one Metal program.

Per flow step: action_in_proj, 18 Gemma-300M layers with adaptive RMSNorm, action_out_proj and the Euler
update, all recorded once and replayed each call. Arithmetic follows the tuned MLX path
(`--tuned --expert-attention split-kv`): fused qkv and gate/up projections on MLX's thin NAX GEMM,
RoPE at the prefix length, split-KV attention over prefix + suffix keys, and the fused residual + adaRMS
kernel. The adaRMS modulations depend only on the fixed time grid and are inputs computed at load time.
"""

from __future__ import annotations

import contextlib
import dataclasses

import numpy as np

from openpi_mac.metal_engine import ops
from openpi_mac.metal_engine.host import Buffer, Context, Program

BF16 = 2


@dataclasses.dataclass
class ExpertWeights:
    """Host copies of the expert parameters. BF16 tensors are uint16 bit patterns."""

    width: int
    mlp_dim: int
    heads: int
    head_dim: int
    eps: float
    rope_base: float
    qkv: list[np.ndarray]  # [(heads + 2) * head_dim, width] rows q | k | v
    o: list[np.ndarray]  # [width, heads * head_dim]
    gate_up: list[np.ndarray]  # [2 * mlp_dim, width] rows gate | up
    down: list[np.ndarray]  # [width, mlp_dim]
    action_in_w: np.ndarray  # float32 [width, action_dim]
    action_in_b: np.ndarray
    action_out_w: np.ndarray  # float32 [action_dim, width]
    action_out_b: np.ndarray
    modulations: np.ndarray  # float32 [steps, 2 * depth + 1, 3 * width]

    @property
    def depth(self) -> int:
        return len(self.qkv)


class ExpertDenoiser:
    """Buffers are sized for prefixes up to `max_prefix` tokens; `record` fixes the prefix length of one program."""

    def __init__(self, ctx: Context, w: ExpertWeights, *, prefix_len: int, horizon: int, steps: int,
                 own_program: bool = True, max_prefix: int | None = None):
        self.ctx, self.w = ctx, w
        self.prefix_len, self.horizon, self.steps = prefix_len, horizon, steps
        self.action_dim = w.action_in_w.shape[1]
        d, hd, heads, wd = w.depth, w.head_dim, w.heads, w.width
        keys = max(prefix_len, max_prefix or 0) + horizon
        self.qkv = [ctx.array(ops.pack_qkv(q[: heads * hd], q[heads * hd: (heads + 1) * hd], q[(heads + 1) * hd:], hd))
                    for q in w.qkv]
        self.o = [ctx.array(x) for x in w.o]
        self.gate_up = [ctx.array(ops.interleave_gate_up(g[: w.mlp_dim], g[w.mlp_dim:])) for g in w.gate_up]
        self.down = [ctx.array(x) for x in w.down]
        self.action_in = (ctx.array(w.action_in_w), ctx.array(w.action_in_b))
        self.action_out = (ctx.array(w.action_out_w), ctx.array(w.action_out_b))
        if w.modulations.shape[0] < steps:
            raise ValueError("modulations for fewer flow steps than requested")
        self.mods = ctx.array(np.ascontiguousarray(w.modulations[:steps], dtype=np.float32))
        self.cache_rows = prefix_len + horizon
        self.kv = ctx.alloc(d * 2 * keys * hd * BF16)  # per layer: K [cache_rows, hd] then V [cache_rows, hd]
        h = horizon
        # The few-row GEMMs run on M padded to the tile height: the aligned path is faster and rows are
        # independent, so the padding rows (zeros, then whatever the GEMMs make of them) never reach
        # the real ones.
        self.rows = -(-h // 16) * 16 if h <= 16 else -(-h // 32) * 32
        self.thin = ops.ThinTile(1, 2, 4) if self.rows == 16 else ops.ThinTile()
        r = self.rows
        self.x_t = ctx.alloc(h * self.action_dim * 4)
        self.x = ctx.alloc(r * wd * BF16)  # rows past the horizon stay zero
        self.squares = ctx.alloc(r * 32 * 4)
        self.h = ctx.alloc(r * wd * BF16)
        self.h_f32 = ctx.alloc(h * wd * 4)
        self.partials = ctx.alloc(4 * h * self.action_dim * 4)
        self.q = ctx.alloc(r * heads * hd * BF16)
        self.att = ctx.alloc(r * heads * hd * BF16)
        self.y = ctx.alloc(r * wd * BF16)
        self.act = ctx.alloc(r * w.mlp_dim * BF16)
        blocks = 64  # upper bound of the split-KV block count for up to 128 query rows
        self.scratch = ctx.alloc(h * heads * blocks * (hd + 2) * 4)
        self.counters = ctx.array(np.zeros(-(-h * heads // 16), np.int32)) if ctx.options.fused_reduce else None
        self.program = self.record() if own_program else None

    # ------------------------------------------------------------------ layout helpers
    def _k(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer) * self.cache_rows * self.w.head_dim * BF16

    def _v(self, layer: int) -> tuple[Buffer, int]:
        return self.kv, (2 * layer + 1) * self.cache_rows * self.w.head_dim * BF16

    def _mod(self, step: int, index: int) -> tuple[Buffer, int]:
        per_step = (2 * self.w.depth + 1) * 3 * self.w.width * 4
        return self.mods, step * per_step + index * 3 * self.w.width * 4

    def _gate(self, step: int, index: int) -> tuple[Buffer, int]:
        buf, offset = self._mod(step, index)
        return buf, offset + 2 * self.w.width * 4

    def set_prefix(self, kv: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Copy prefix keys (post-RoPE) and values, [prefix_len, head_dim] bf16 bits per layer."""
        hd = self.w.head_dim
        for i, (k, v) in enumerate(kv):
            self.kv.write(np.ascontiguousarray(k).reshape(self.prefix_len, hd), self._k(i)[1])
            self.kv.write(np.ascontiguousarray(v).reshape(self.prefix_len, hd), self._v(i)[1])

    def _prefetch(self, prog: Program, layer: int) -> None:
        """Read the weights the kernels after this layer's attention need into the system-level cache."""
        budget = int(self.ctx.options.prefetch_mb * 1e6)
        prog.role = "denoise.prefetch"
        for weight in (self.o[layer], self.gate_up[layer], self.down[layer]):
            if budget > 0:
                ops.prefetch(self.ctx, prog, weight, min(budget, weight.nbytes))
                budget -= weight.nbytes
        prog.role = "denoise.attention"

    # ------------------------------------------------------------------ program
    def set_prefix_len(self, prefix_len: int) -> None:
        """Lay out the cache for this prefix length; applies to programs recorded afterwards."""
        if prefix_len + self.horizon > self.kv.nbytes // (2 * self.w.depth * self.w.head_dim * BF16):
            raise ValueError("prefix longer than the cache was sized for")
        self.prefix_len, self.cache_rows = prefix_len, prefix_len + self.horizon

    def record(self, prog: Program | None = None, prefix_len: int | None = None,
               skip: frozenset[str] = frozenset(), start: tuple[int, int] | None = None) -> Program:
        """Append this stage's dispatches to `prog` (a new program if None), from part `start` (step, layer; see
        record_part) if the caller recorded the earlier ones.

        `skip` leaves out kernel classes (qkv, attention, o, norm, gate_up, down, head) to time the rest;
        such a program computes nothing meaningful."""
        if prefix_len is not None:
            self.set_prefix_len(prefix_len)
        w = self.w
        prog = self.ctx.program() if prog is None else prog
        for s in range(self.steps):
            for i in range(-1, w.depth + 1):
                if (s, i) >= (start or (0, -1)):
                    self.record_part(prog, s, i, skip)
        return prog

    def record_part(self, prog: Program, s: int, i: int, skip: frozenset[str] = frozenset()) -> None:
        """Flow step `s`: its input projection (i = -1), layer i, or its output projection (i = depth)."""
        ctx, w = self.ctx, self.w
        h, wd, hd, heads = self.horizon, w.width, w.head_dim, w.heads
        r, thin = self.rows, self.thin

        def want(kind):
            return kind not in skip

        if i < 0:
            if want("head"):
                prog.role = "denoise.action_in"
                ops.linear_f32_bias(ctx, prog, self.x_t, *self.action_in, self.x, h, wd, self.action_dim)
            if want("norm"):
                prog.role = "denoise.norm"
                ops.rms_affine(ctx, prog, self.x, self._mod(s, 0), self.h, h, wd, eps=w.eps, adaptive=True)
        elif i < w.depth:
            last = i + 1 == w.depth
            fused = ctx.options.fused_norm and r == 16
            # Norms folded into the projections; the first norm of a step and the one before the action
            # head stay separate (the state comes from, or goes to, a float32 projection).
            norm_in = {"affine": self._mod(s, 2 * i), "squares": self.squares, "eps": w.eps} if fused and i else {}
            if want("qkv"):
                prog.role = "denoise.qkv"
                ops.gemm_thin(ctx, prog, self.x if norm_in else self.h, self.qkv[i], self.q, r, (heads + 2) * hd, wd,
                              epilogue=ops.EPI_QKV_ROPE, k_cache=self._k(i), v_cache=self._v(i),
                              q_cols=heads * hd, kv_cols=hd, head_dim=hd, position=self.prefix_len,
                              rope_base=w.rope_base, tile=thin, cache_rows=h, **norm_in)
            if want("attention"):
                prog.role = "denoise.attention"
                if ctx.options.score_attention:
                    ops.attention_scores(ctx, prog, self.q, self._k(i), self._v(i), self.att, self.scratch,
                                         rows=h * heads, k_len=self.cache_rows, head_dim=hd, scale=hd ** -0.5,
                                         key_groups=ctx.options.score_attention)
                else:
                    with prog.overlap() if ctx.options.prefetch_mb else contextlib.nullcontext():
                        ops.attention_split(ctx, prog, self.q, self._k(i), self._v(i), self.att, self.scratch,
                                            rows=h * heads, k_len=self.cache_rows, head_dim=hd, scale=hd ** -0.5,
                                            counters=self.counters, during_split=lambda i=i: self._prefetch(prog, i))
            if want("o"):
                prog.role = "denoise.o"
                if fused:
                    ops.gemm_thin(ctx, prog, self.att, self.o[i], self.x, r, wd, heads * hd, tile=thin,
                                  epilogue=ops.EPI_GATED, gate=self._gate(s, 2 * i), squares=self.squares, cache_rows=h)
                else:
                    ops.gemm_thin(ctx, prog, self.att, self.o[i], self.y, r, wd, heads * hd, tile=thin)
            if want("norm") and not fused:
                prog.role = "denoise.norm"
                ops.rms_affine(ctx, prog, self.x, self._mod(s, 2 * i + 1), self.h, h, wd, eps=w.eps,
                               adaptive=True, branch=self.y, previous=self._mod(s, 2 * i), state=self.x)
            if want("gate_up"):
                prog.role = "denoise.gate_up"
                norm_mid = {"affine": self._mod(s, 2 * i + 1), "squares": self.squares, "eps": w.eps,
                            "cache_rows": h} if fused else {}
                ops.gemm_thin(ctx, prog, self.x if fused else self.h, self.gate_up[i], self.act, r, 2 * w.mlp_dim, wd,
                              epilogue=ops.EPI_GELU_MUL, tile=thin, **norm_mid)
            if want("down"):
                prog.role = "denoise.down"
                if fused and not last:
                    ops.gemm_thin(ctx, prog, self.act, self.down[i], self.x, r, wd, w.mlp_dim, tile=thin,
                                  epilogue=ops.EPI_GATED, gate=self._gate(s, 2 * i + 1), squares=self.squares,
                                  cache_rows=h)
                else:
                    ops.gemm_thin(ctx, prog, self.act, self.down[i], self.y, r, wd, w.mlp_dim, tile=thin)
            if want("norm") and (last or not fused):
                prog.role = "denoise.norm"
                ops.rms_affine(ctx, prog, self.x, self._mod(s, 2 * w.depth if last else 2 * i + 2), self.h, h,
                               wd, eps=w.eps, adaptive=True, branch=self.y, previous=self._mod(s, 2 * i + 1),
                               state=self.x, out_f32=self.h_f32 if last else None)
        else:
            if want("head"):
                prog.role = "denoise.action_out"
                ops.linear_f32_euler(ctx, prog, self.h_f32, *self.action_out, self.x_t, self.partials, h,
                                     self.action_dim, wd, -1.0 / self.steps)

    def __call__(self, noise: np.ndarray):
        """noise [horizon, action_dim] float32 -> actions, with run statistics."""
        self.x_t.write(np.ascontiguousarray(noise, dtype=np.float32))
        stats = self.program.run()
        return self.x_t.view(np.float32, (self.horizon, self.action_dim)).copy(), stats


def expert_weights_from_mlx(policy) -> ExpertWeights:
    """Read the expert parameters and the precomputed modulations of a tuned MLX policy (load time only)."""
    import mlx.core as mx

    model = policy.model
    cfg = model.cfg.expert

    def bits(a):
        return np.array(a.astype(mx.bfloat16).view(mx.uint16))

    def f32(a):
        return np.array(a.astype(mx.float32))

    layers = model.expert.layers
    for layer in layers:
        if "qkv_proj" not in layer.self_attn or "gate_up_proj" not in layer.mlp:
            raise ValueError("expected fused expert projections (--tuned or --fuse expert)")
    mods = []
    for step_mods in policy._mods:
        rows = [m for pair in step_mods[:-1] for m in pair] + [step_mods[-1]]
        mods.append(np.stack([f32(m).reshape(-1) for m in rows]))
    return ExpertWeights(
        width=cfg.width, mlp_dim=cfg.mlp_dim, heads=cfg.num_heads, head_dim=cfg.head_dim, eps=cfg.eps,
        rope_base=cfg.rope_base,
        qkv=[bits(l.self_attn.qkv_proj.weight) for l in layers],
        o=[bits(l.self_attn.o_proj.weight) for l in layers],
        gate_up=[bits(l.mlp.gate_up_proj.weight) for l in layers],
        down=[bits(l.mlp.down_proj.weight) for l in layers],
        action_in_w=f32(model.action_in_proj.weight), action_in_b=f32(model.action_in_proj.bias),
        action_out_w=f32(model.action_out_proj.weight), action_out_b=f32(model.action_out_proj.bias),
        modulations=np.stack(mods),
    )
