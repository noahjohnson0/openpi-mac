"""Kernel launch helpers: each function records one dispatch into a program."""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine.host import Buffer, Context, Program

EPI_STORE, EPI_RESIDUAL, EPI_GELU_MUL = 0, 1, 2
BF16 = 2


@dataclasses.dataclass(frozen=True)
class GemmTile:
    bm: int = 64
    bn: int = 128
    bk: int = 256
    wm: int = 2
    wn: int = 4
    swizzle_log: int = 2


def gemm_tile(m: int, n: int, k: int) -> GemmTile:
    """The tile MLX 0.32.5 selects for its regular NAX GEMM on M5 Max-class GPUs."""
    return GemmTile(bk=64 if (k >= 8192 and k > m + n) else 256)


Operand = Buffer | tuple[Buffer, int]


def gemm(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, m: int, n: int, k: int, *,
         transpose_b: bool, epilogue: int = EPI_STORE, c: Operand | None = None, lda: int | None = None,
         ldb: int | None = None, ldd: int | None = None, ldc: int | None = None,
         tile: GemmTile | None = None) -> None:
    """D[m, n'] = epilogue(A[m, k] @ B) with B [n, k] (transpose_b) or [k, n] in bf16.

    For EPI_GELU_MUL, B holds 2 * n' columns with gate and up interleaved in blocks of 16 (n = 2 * n').
    For EPI_RESIDUAL, C [m, n] is added after rounding the product; C may alias D.
    """
    t = tile or gemm_tile(m, n, k)
    lda = k if lda is None else lda
    ldb = (k if transpose_b else n) if ldb is None else ldb
    ldd = (n // 2 if epilogue == EPI_GELU_MUL else n) if ldd is None else ldd
    ldc = n if ldc is None else ldc
    if epilogue == EPI_GELU_MUL and (n % 32 or (t.bn // t.wn) % 32):
        raise ValueError("gate/up interleaving needs 32-column alignment")
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, lda, ldb, ldd, ldc, tiles_m, tiles_n, t.swizzle_log, k // t.bk], dtype=np.int32)
    name = f"pe_gemm_{t.bm}_{t.bn}_{t.bk}_{t.wm}_{t.wn}_{'true' if transpose_b else 'false'}"
    pso = ctx.pipeline(name, {200: m % t.bm == 0, 201: n % t.bn == 0, 202: k % t.bk == 0, 300: epilogue})
    tile_count = 1 << t.swizzle_log
    grid = (tiles_n * tile_count, -(-tiles_m // tile_count), 1)
    buffers = {0: a, 1: b, 3: d}
    buffers[2] = c if c is not None else d
    prog.dispatch(pso, buffers, grid=grid, threadgroup=(t.wm * t.wn * 32, 1, 1), constants={4: params.tobytes()})


def interleave_gate_up(gate: np.ndarray, up: np.ndarray, block: int = 16) -> np.ndarray:
    """Rows [n, k] of gate and up -> [2n, k] in blocks of `block` rows: g0..g15, u0..u15, g16..."""
    n, k = gate.shape
    return np.stack([gate.reshape(n // block, block, k), up.reshape(n // block, block, k)], axis=1).reshape(2 * n, k)


def gemm_splitk(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, partials: Buffer, m: int, n: int,
                k: int, *, transpose_b: bool, partition: int, epilogue: int = EPI_STORE, c: Operand | None = None,
                tile: GemmTile | None = None, swizzle_log: int | None = None) -> None:
    """Split-K GEMM: fp32 partial products per K partition, then one reduction kernel with the epilogue.

    MLX 0.32.5 uses 128x128x512 tiles and 4096-wide partitions for K >= 3 * max(M, N) on this GPU."""
    t = tile or GemmTile(128, 128, 512, 4, 4, 1)
    if swizzle_log is not None:
        t = dataclasses.replace(t, swizzle_log=swizzle_log)
    parts = -(-k // partition)
    if partials.nbytes < parts * m * n * 4 or n % 4:
        raise ValueError("partials buffer too small or N not a multiple of 4")
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, k, k if transpose_b else n, n, n, tiles_m, tiles_n, t.swizzle_log, 0], dtype=np.int32)
    name = f"pe_gemm_splitk_{t.bm}_{t.bn}_{t.bk}_{t.wm}_{t.wn}_{'true' if transpose_b else 'false'}"
    pso = ctx.pipeline(name, {200: m % t.bm == 0, 201: n % t.bn == 0})
    tile_count = 1 << t.swizzle_log
    grid = (tiles_n * tile_count * -(-tiles_m // tile_count) * parts, 1, 1)
    prog.dispatch(pso, {0: a, 1: b, 2: partials}, grid=grid, threadgroup=(t.wm * t.wn * 32, 1, 1),
                  constants={4: params.tobytes(), 5: np.int32(partition).tobytes()})
    reduce = ctx.pipeline("pe_splitk_reduce", {300: epilogue})
    prog.barrier()
    prog.dispatch(reduce, {0: partials, 2: c if c is not None else d, 3: d}, grid=(-(-n // 4 // 64), m, 1),
                  threadgroup=(64, 1, 1), constants={4: params.tobytes(), 5: np.int32(parts).tobytes()})


EPI_QKV_ROPE = 3


@dataclasses.dataclass(frozen=True)
class ThinTile:
    um: int = 2
    un: int = 2
    ks: int = 4


def gemm_thin(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, m: int, n: int, k: int, *,
              epilogue: int = EPI_STORE, c: Operand | None = None, tile: ThinTile = ThinTile(),
              k_cache: Operand | None = None, v_cache: Operand | None = None, q_cols: int = 0, kv_cols: int = 0,
              head_dim: int = 256, position: int = 0, rope_base: float = 10_000.0, ldd: int | None = None) -> None:
    """Few-row GEMM D = A[m, k] @ B[n, k]^T (B in [N, K] layout) with fused epilogues; see gemm_thin.metal."""
    tsm, tsn = 16 * tile.um, 16 * tile.un
    if epilogue in (EPI_GELU_MUL, EPI_QKV_ROPE) and n % tsn:
        raise ValueError("permuting epilogues need N to be a multiple of the block width")
    tiles_m, tiles_n = -(-m // tsm), -(-n // tsn)
    k_iters = -(-(-(-k // 64)) // tile.ks)
    ldd = (n // 2 if epilogue == EPI_GELU_MUL else q_cols if epilogue == EPI_QKV_ROPE else n) if ldd is None else ldd
    params = np.zeros(16, dtype=np.int32)
    params[:15] = [m, n, k, k, k, ldd, n, tiles_m, tiles_n, k_iters, q_cols, kv_cols, head_dim, position, head_dim]
    params[15] = np.float32(np.log2(rope_base)).view(np.int32)
    pso = ctx.pipeline(f"pe_gemm_thin_{tile.um}_{tile.un}_{tile.ks}",
                       {200: m % tsm == 0, 201: n % tsn == 0, 202: k % 64 == 0, 300: epilogue})
    buffers = {0: a, 1: b, 2: c if c is not None else d, 3: d,
               5: k_cache if k_cache is not None else d, 6: v_cache if v_cache is not None else d}
    prog.dispatch(pso, buffers, grid=(tiles_m * tiles_n, 1, 1), threadgroup=(32 * tile.ks, 1, 1),
                  constants={4: params.tobytes()})


def rope_permutation(head_dim: int, heads: int, block: int) -> np.ndarray:
    """Row order that puts `block` dims of a head's first half next to the matching dims of its second half."""
    half = head_dim // 2
    order = []
    for h in range(heads):
        for j in range(0, half, block):
            order += list(range(h * head_dim + j, h * head_dim + j + block))
            order += list(range(h * head_dim + half + j, h * head_dim + half + j + block))
    return np.array(order)


def pack_qkv(q: np.ndarray, k: np.ndarray, v: np.ndarray, head_dim: int, block: int = 16) -> np.ndarray:
    """Rows of the fused q | k | v projection, with q and k rows ordered for EPI_QKV_ROPE."""
    qp = q[rope_permutation(head_dim, q.shape[0] // head_dim, block)]
    kp = k[rope_permutation(head_dim, k.shape[0] // head_dim, block)]
    return np.concatenate([qp, kp, v])
