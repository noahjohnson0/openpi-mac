"""Launch helpers for the simdgroup_matrix kernels (native/metal_engine/kernels/simd), used where the GPU has no
tensor units. `ops` routes to these functions when the context runs the "simd" kernel set.

Results follow MLX 0.32.5's own path on such GPUs (its steel GEMM): the same 8x8 multiply-accumulates in the same
K order, and the same split-K partitions, so on Pro and Max GPUs they match it bit for bit except where noted in
tests/test_metal_engine_simd.py. MLX picks other tiles or split limits on base and Ultra GPUs; there a few products
differ from MLX's in the last bit.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine.host import Context, Program

EPI_STORE, EPI_RESIDUAL, EPI_GELU_MUL, EPI_QKV = 0, 1, 2, 3
EPI_BIAS, EPI_BIAS_RESIDUAL, EPI_BIAS_GELU, EPI_BIAS_SPLIT3 = 4, 5, 6, 7
ROWS, PANEL = 16, 32  # output rows and columns of one threadgroup
# Simdgroups that share K in the action expert's GEMMs, by output columns: narrow outputs have few threadgroups.
FEW_ROW_SIMDGROUPS = {1024: 16, 2560: 8, 8192: 4}


def pack_panels(w: np.ndarray) -> np.ndarray:
    """Weights [n, k] -> panels [ceil(n / 32), k, 32], zero-padded to whole panels."""
    n, k = w.shape
    count = -(-n // PANEL)
    out = np.zeros((count, k, PANEL), w.dtype)
    for i in range(count):
        part = w[i * PANEL: (i + 1) * PANEL]
        out[i, :, : len(part)] = part.T
    return out


def splitk(m: int, n: int, k: int) -> tuple[int, int]:
    """MLX 0.32.5's split-K on Pro and Max GPUs without tensor units: (partitions, size); (1, k) if unsplit."""
    tm, tn, tk = -(-m // 16), -(-n // 16), k // 16
    if tm * tn > 2048 or tk < 8 or k < max(m, n):
        return 1, k
    ratio = tk // (-(-m // 32) * -(-n // 32))
    parts = min(max(2, 1 << (ratio - 1).bit_length() if ratio > 0 else 0), 32)
    return parts, tk // parts * 16


def rope_table(ctx: Context, positions: int, half_dim: int, base: float):
    """(cos, sin) of the rotary angles of `positions` rows or more, computed once per context and size."""
    rows = -(-positions // 256) * 256
    tables = ctx.tables
    for (kept, hd, b), table in tables.items():
        if kept >= rows and (hd, b) == (half_dim, base):
            return table
    table = tables[rows, half_dim, base] = ctx.alloc(rows * half_dim * 8)
    prog = ctx.program()
    prog.dispatch(ctx.pipeline("pe_simd_rope_table"), {0: table}, grid=(half_dim // 32, rows, 1),
                  threadgroup=(32, 1, 1), constants={1: np.float32(np.log2(base)).tobytes()})
    prog.run()
    return table


@dataclasses.dataclass(frozen=True)
class Params:
    m: int
    n: int
    k: int
    lda: int
    ldd: int
    ldc: int
    group: int = 1
    parts: int = 1
    partition: int = 0
    q_cols: int = 0
    head_dim: int = 0
    position: int = 0
    cache_rows: int = 0

    def pack(self) -> bytes:
        ints = [self.m, self.n, self.k, self.lda, self.ldd, self.ldc, -(-self.m // ROWS), -(-self.n // PANEL),
                self.group, self.parts, self.partition, self.q_cols, self.head_dim, self.position, self.cache_rows]
        return np.array(ints, np.int32).tobytes()


def gemm(ctx: Context, prog: Program, a, b, d, m: int, n: int, k: int, *, epilogue: int = EPI_STORE, c=None, bias=None,
         split: tuple[int, int] | None = None, simdgroups: int = 1, ldd: int | None = None, caches=None,
         q_cols: int = 0, head_dim: int = 0, position: int = 0, cache_rows: int | None = None,
         rope_base: float = 10_000.0, group: int = 1) -> None:
    """D = epilogue(A[m, k] @ B), B from `pack_panels`. `split` is the K partition plan (default: MLX's for the shape);
    with `simdgroups` > 1 each threadgroup spreads K over that many simdgroups."""
    parts, size = split or splitk(m, n, k)
    if simdgroups > 1:
        if k % (8 * simdgroups):
            raise ValueError(f"K = {k} does not divide into 8-wide steps over {simdgroups} simdgroups")
        parts, size = simdgroups, k // simdgroups
    if ldd is None:
        ldd = n // 2 if epilogue == EPI_GELU_MUL else n
    p = Params(m, n, k, k, ldd, n, group, parts, size, q_cols, head_dim, position,
               m if cache_rows is None else cache_rows)
    if epilogue in (EPI_GELU_MUL, EPI_QKV) and n % PANEL:
        raise ValueError("permuting epilogues need whole panels")
    buffers = {0: a, 1: b, 3: d}
    if epilogue in (EPI_RESIDUAL, EPI_BIAS_RESIDUAL):
        buffers[2] = c
    if epilogue >= EPI_BIAS:
        buffers[5] = bias
    if epilogue in (EPI_GELU_MUL, EPI_BIAS_GELU):
        buffers[7] = ctx.gelu_table()
    if epilogue == EPI_QKV:
        buffers[8], buffers[9] = caches
        buffers[10] = rope_table(ctx, position + m, head_dim // 2, rope_base)
    tiles_m, tiles_n = -(-m // ROWS), -(-n // PANEL)
    prog.dispatch(ctx.pipeline(f"pe_simd_gemm_{simdgroups}", {300: epilogue}), buffers,
                  grid=(tiles_n * group, -(-tiles_m // group), 1), threadgroup=(32 * simdgroups, 1, 1),
                  constants={4: p.pack()})


def attention_scores(ctx: Context, prog: Program, q, k, v, o, scores, *, rows: int, k_len: int, head_dim: int,
                     scale: float) -> None:
    """Attention of contiguous query rows [rows, head_dim] to one key/value head; `scores` holds float32 [rows
    rounded up to 16, k_len rounded up to 32]."""
    # Simdgroups that share the keys: more where there are few rows to keep the GPU busy.
    simdgroups = 8 if rows <= 512 else 2
    lds = -(-k_len // PANEL) * PANEL
    params = np.array([rows, k_len, head_dim, lds], np.int32).tobytes() + np.float32(scale).tobytes()
    tiles = -(-rows // ROWS)
    prog.dispatch(ctx.pipeline("pe_simd_scores"), {0: q, 1: k, 2: scores}, grid=(lds // PANEL, tiles, 1),
                  threadgroup=(32, 1, 1), constants={3: params})
    prog.barrier()
    prog.dispatch(ctx.pipeline(f"pe_simd_values_{simdgroups}"), {0: scores, 1: v, 2: o},
                  grid=(head_dim // PANEL, tiles, 1), threadgroup=(32 * simdgroups, 1, 1), constants={3: params})


def linear_f32_bias(ctx: Context, prog: Program, x, w, bias, out, m: int, n: int, k: int) -> None:
    prog.dispatch(ctx.pipeline("pe_simd_action_in"), {0: x, 1: w, 2: bias, 3: out},
                  grid=(-(-n // PANEL), -(-m // ROWS), 1), threadgroup=(32, 1, 1),
                  constants={4: Params(m, n, k, k, n, n).pack()})


def linear_f32_euler(ctx: Context, prog: Program, h, w, bias, x, m: int, n: int, k: int, dt: float) -> None:
    parts, size = splitk(m, n, k)
    prog.dispatch(ctx.pipeline("pe_simd_action_out"), {0: h, 1: w, 2: bias, 3: x}, grid=(n // 8, -(-m // 8), 1),
                  threadgroup=(32, 1, 1),
                  constants={4: Params(m, n, k, k, n, n, 1, parts, size).pack(), 5: np.float32(dt).tobytes()})
