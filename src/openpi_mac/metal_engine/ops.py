"""Kernel launch helpers: each function records one dispatch into a program."""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine.host import Buffer, Context, Program

EPI_STORE, EPI_RESIDUAL, EPI_GELU_MUL = 0, 1, 2
EPI_BIAS, EPI_BIAS_RESIDUAL, EPI_BIAS_GELU, EPI_BIAS_HEADS = 4, 5, 6, 7
EPI_PREFIX_QKV = 9
BF16 = 2


@dataclasses.dataclass(frozen=True)
class GemmTile:
    bm: int = 64
    bn: int = 128
    bk: int = 256
    wm: int = 2
    wn: int = 4
    swizzle_log: int = 2
    rows: int = 0  # tile rows launched together; 0 means 1 << swizzle_log

    @property
    def group(self) -> int:
        return self.rows or 1 << self.swizzle_log


def gemm_tile(m: int, n: int, k: int) -> GemmTile:
    """The tile MLX 0.32.5 selects for its regular NAX GEMM on M5 Max-class GPUs."""
    return GemmTile(bk=64 if (k >= 8192 and k > m + n) else 256)


Operand = Buffer | tuple[Buffer, int]


def _room(x: Operand) -> int:
    """Bytes from an operand's offset to the end of its buffer."""
    return x[0].nbytes - x[1] if isinstance(x, tuple) else x.nbytes


def gemm(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, m: int, n: int, k: int, *,
         transpose_b: bool, epilogue: int = EPI_STORE, c: Operand | None = None, lda: int | None = None,
         ldb: int | None = None, ldd: int | None = None, ldc: int | None = None,
         tile: GemmTile | None = None, bias: Operand | None = None, heads: tuple[int, int] | None = None,
         caches: tuple[Operand, Operand] | None = None, rope_base: float = 10_000.0) -> None:
    """D[m, n'] = epilogue(A[m, k] @ B) with B [n, k] (transpose_b) or [k, n] in bf16.

    For EPI_GELU_MUL, B holds 2 * n' columns with gate and up interleaved in blocks of 16 (n = 2 * n').
    For EPI_RESIDUAL, C [m, n] is added after rounding the product; C may alias D.
    EPI_BIAS* add a bf16 bias [n] to the float accumulator first (MLX addmm). EPI_BIAS_HEADS scatters a
    q | k | v product into three zero-padded head blocks; heads = (head_dim, padded_head_dim).
    EPI_PREFIX_QKV takes B from `pack_qkv`, rotates q and k at position = row, and writes q to D and k, v
    to the `caches`; heads = (head_dim, head_dim).
    """
    t = tile or gemm_tile(m, n, k)
    lda = k if lda is None else lda
    ldb = (k if transpose_b else n) if ldb is None else ldb
    ldd = (n // 2 if epilogue == EPI_GELU_MUL else n) if ldd is None else ldd
    ldc = n if ldc is None else ldc
    if epilogue == EPI_GELU_MUL and (n % 32 or (t.bn // t.wn) % 32):
        raise ValueError("gate/up interleaving needs 32-column alignment")
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, lda, ldb, ldd, ldc, tiles_m, tiles_n, t.group, k // t.bk], dtype=np.int32)
    name = f"pe_gemm_{t.bm}_{t.bn}_{t.bk}_{t.wm}_{t.wn}_{'true' if transpose_b else 'false'}"
    consts = {200: m % t.bm == 0, 201: n % t.bn == 0, 202: k % t.bk == 0, 300: epilogue}
    consts.update(_tail_constant(ctx))
    if epilogue == EPI_BIAS_HEADS:
        consts.update({320: heads[0], 321: heads[1]})
    if epilogue in (EPI_GELU_MUL, EPI_BIAS_GELU) and ctx.options.gelu_table:
        consts[311] = True
    constants = {4: params.tobytes()}
    if caches is not None:
        if epilogue != EPI_PREFIX_QKV or n % 32 or (t.bn // t.wn) % 32:
            raise ValueError("the q | k | v epilogue needs 32-column alignment")
        consts[320] = heads[0]
        constants[10] = np.float32(np.log2(rope_base)).tobytes()
    pso = ctx.pipeline(name, consts)
    grid = (tiles_n * t.group, -(-tiles_m // t.group), 1)
    buffers = {0: a, 1: b, 3: d}
    buffers[2] = c if c is not None else d
    buffers[5] = bias if bias is not None else d
    if 311 in consts:
        buffers[7] = ctx.gelu_table()
    if caches is not None:
        buffers[8], buffers[9] = caches
    prog.dispatch(pso, buffers, grid=grid, threadgroup=(t.wm * t.wn * 32, 1, 1), constants=constants)


def _tail_constant(ctx: Context) -> dict[int, bool]:
    return {330: True} if ctx.options.short_tail else {}


def interleave_gate_up(gate: np.ndarray, up: np.ndarray, block: int = 16) -> np.ndarray:
    """Rows [n, k] of gate and up -> [2n, k] in blocks of `block` rows: g0..g15, u0..u15, g16..."""
    n, k = gate.shape
    return np.stack([gate.reshape(n // block, block, k), up.reshape(n // block, block, k)], axis=1).reshape(2 * n, k)


def gemm_splitk(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, partials: Operand, m: int, n: int,
                k: int, *, transpose_b: bool, partition: int, epilogue: int = EPI_STORE, c: Operand | None = None,
                tile: GemmTile | None = None, swizzle_log: int | None = None, bias: Operand | None = None) -> None:
    """Split-K GEMM: fp32 partial products per K partition, then one reduction kernel with the epilogue.

    MLX 0.32.5 uses 128x128x512 tiles and 4096-wide partitions for K >= 3 * max(M, N) on this GPU."""
    t = tile or GemmTile(128, 128, 512, 4, 4, 1)
    if swizzle_log is not None:
        t = dataclasses.replace(t, swizzle_log=swizzle_log)
    parts = -(-k // partition)
    if _room(partials) < parts * m * n * 4 or n % 4:
        raise ValueError("partials buffer too small or N not a multiple of 4")
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, k, k if transpose_b else n, n, n, tiles_m, tiles_n, t.group, 0], dtype=np.int32)
    name = f"pe_gemm_splitk_{t.bm}_{t.bn}_{t.bk}_{t.wm}_{t.wn}_{'true' if transpose_b else 'false'}"
    pso = ctx.pipeline(name, {200: m % t.bm == 0, 201: n % t.bn == 0, **_tail_constant(ctx)})
    grid = (tiles_n * t.group * -(-tiles_m // t.group) * parts, 1, 1)
    prog.dispatch(pso, {0: a, 1: b, 2: partials}, grid=grid, threadgroup=(t.wm * t.wn * 32, 1, 1),
                  constants={4: params.tobytes(), 5: np.int32(partition).tobytes()})
    reduce = ctx.pipeline("pe_splitk_reduce", {300: epilogue})
    prog.barrier()
    if epilogue not in (EPI_STORE, EPI_RESIDUAL, EPI_BIAS, EPI_BIAS_RESIDUAL):
        raise ValueError("split-K reduction supports store, residual and bias epilogues")
    prog.dispatch(reduce, {0: partials, 2: c if c is not None else d, 3: d, 6: bias if bias is not None else d},
                  grid=(-(-n // 4 // 64), m, 1),
                  threadgroup=(64, 1, 1), constants={4: params.tobytes(), 5: np.int32(parts).tobytes()})


def splitk_plan(m: int, n: int, k: int) -> tuple[GemmTile, int] | None:
    """MLX 0.32.5's NAX split-K choice on M5 Max-class GPUs: (tile, partition size), or None if it does not split."""
    if not (k >= 3 * max(m, n) or (max(m, n) <= 1024 and k > 2 * max(m, n))):
        return None
    t = GemmTile(128, 128, 512, 4, 4, 0)
    if (m + n) / 2 < 512 or k <= 4096:
        t = GemmTile(64, 64, 256, 2, 2, 0)
    partition = k // 2 if k <= 1024 else 1024 if k <= 2048 else 2048 if k <= 4096 else 4096
    tiles_m = -(-m // t.bm)
    return dataclasses.replace(t, swizzle_log=0 if tiles_m <= 3 else 1), partition


# Output tiles for the prefix and SigLIP GEMMs (M = 512 + prompt tokens), keyed by (N, K, B transposed).
# The output tile and swizzle only change which threadgroup computes an element, not its K order, so
# results match MLX's (tests/test_metal_engine.py::test_tuned_tiles_match_mlx).
TUNED_TILES = {
    (32768, 2048, False): GemmTile(64, 64, 256, 2, 2, rows=3),    # Gemma gate|up
    (2048, 2048, False): GemmTile(48, 128, 256, 3, 4, 2),    # Gemma q, o
    (2048, 16384, False): GemmTile(64, 64, 256, 2, 2, rows=9),   # Gemma down (split-K)
    (256, 2048, False): GemmTile(48, 128, 256, 3, 4, 1),     # Gemma k, v (split-K)
    (3456, 1152, True): GemmTile(64, 64, 256, 2, 2, 2),      # SigLIP q|k|v
    (1152, 1152, True): GemmTile(64, 64, 256, 2, 2, 2),      # SigLIP o
    (4304, 1152, True): GemmTile(64, 128, 128, 2, 4, 2),     # SigLIP fc1
    (1152, 4304, True): GemmTile(64, 64, 256, 2, 2, 1),      # SigLIP fc2 (split-K)
    (2048, 1152, True): GemmTile(64, 64, 256, 2, 2, 2),      # projector
}

# Gemma MLP tiles without the `mlp_tiles` option.
POWER_OF_TWO_TILES = {
    (32768, 2048, False): GemmTile(64, 64, 256, 2, 2, 2),
    (2048, 16384, False): GemmTile(64, 128, 256, 2, 4, 0),
}

# The prefix's fused q | k | v projection (EPI_PREFIX_QKV).
PREFIX_QKV_TILE = GemmTile(64, 64, 256, 2, 2, rows=3)


def matmul(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, m: int, n: int, k: int, *,
           transpose_b: bool, scratch: Operand | None = None, epilogue: int = EPI_STORE,
           c: Operand | None = None, bias: Operand | None = None, heads: tuple[int, int] | None = None,
           tuned: bool = True) -> None:
    """D = A @ B routed like MLX's matmul (thin, split-K or regular NAX GEMM), so results match it bit for bit.
    `tuned` swaps in the output tile listed in TUNED_TILES, if any."""
    if m <= 64 and transpose_b and epilogue in (EPI_STORE, EPI_GELU_MUL):
        gemm_thin(ctx, prog, a, b, d, m, n, k, epilogue=epilogue)
        return
    tiles = TUNED_TILES if ctx.options.mlp_tiles else TUNED_TILES | POWER_OF_TWO_TILES
    tuned_tile = tiles.get((n, k, transpose_b)) if tuned and m > 64 else None
    plan = splitk_plan(m, n, k)
    if plan is None:
        gemm(ctx, prog, a, b, d, m, n, k, transpose_b=transpose_b, epilogue=epilogue, c=c, bias=bias, heads=heads,
             tile=tuned_tile)
        return
    if scratch is None:
        raise ValueError("split-K needs a scratch buffer for the partial products")
    tile, partition = plan
    tile = tuned_tile or tile
    gemm_splitk(ctx, prog, a, b, d, scratch, m, n, k, transpose_b=transpose_b, partition=partition, tile=tile,
                epilogue=epilogue, c=c, bias=bias)


EPI_QKV_ROPE = 3
EPI_GATED = 8
EPI_FLOAT = 10


@dataclasses.dataclass(frozen=True)
class ThinTile:
    um: int = 2
    un: int = 2
    ks: int = 4


def gemm_thin(ctx: Context, prog: Program, a: Operand, b: Operand, d: Operand, m: int, n: int, k: int, *,
              epilogue: int = EPI_STORE, c: Operand | None = None, tile: ThinTile = ThinTile(),
              k_cache: Operand | None = None, v_cache: Operand | None = None, q_cols: int = 0, kv_cols: int = 0,
              head_dim: int = 256, position: int = 0, rope_base: float = 10_000.0, ldd: int | None = None,
              cache_rows: int | None = None, affine: Operand | None = None, squares: Operand | None = None,
              gate: Operand | None = None, eps: float = 1e-6) -> None:
    """Few-row GEMM D = A[m, k] @ B[n, k]^T (B in [N, K] layout) with fused epilogues; see gemm_thin.metal.
    Rows are independent, so callers may pad M to the tile height; `cache_rows` limits the cache writes.

    EPI_GATED adds bf16(product * `gate` [n]) to D in place and writes row square sums to `squares`
    [m, 32]; with `affine` ([scale | shift], k each) A is that D, normalized while it is loaded."""
    tsm, tsn = 16 * tile.um, 16 * tile.un
    if epilogue in (EPI_GELU_MUL, EPI_QKV_ROPE) and n % tsn:
        raise ValueError("permuting epilogues need N to be a multiple of the block width")
    tiles_m, tiles_n = -(-m // tsm), -(-n // tsn)
    k_iters = -(-(-(-k // 64)) // tile.ks)
    ldd = (n // 2 if epilogue == EPI_GELU_MUL else q_cols if epilogue == EPI_QKV_ROPE else n) if ldd is None else ldd
    params = np.zeros(17, dtype=np.int32)
    params[:15] = [m, n, k, k, k, ldd, n, tiles_m, tiles_n, k_iters, q_cols, kv_cols, head_dim, position, head_dim]
    params[15] = np.float32(np.log2(rope_base)).view(np.int32)
    params[16] = m if cache_rows is None else cache_rows
    consts = {200: m % tsm == 0, 201: n % tsn == 0, 202: k % 64 == 0, 300: epilogue}
    if epilogue == EPI_GELU_MUL and ctx.options.gelu_table:
        consts[311] = True
    if affine is not None:
        if k % 64 or k != 1024 or tile.um != 1:
            raise ValueError("the fused norm reads a 1024-wide state in 16-row tiles")
        consts[340] = True
    if epilogue == EPI_GATED and (n != 1024 or tsn != 32):
        raise ValueError("gated updates write a 1024-wide state in 32-column blocks")
    pso = ctx.pipeline(f"pe_gemm_thin_{tile.um}_{tile.un}_{tile.ks}", consts)
    buffers = {0: a, 1: b, 2: c if c is not None else d, 3: d,
               5: k_cache if k_cache is not None else d, 6: v_cache if v_cache is not None else d}
    if 311 in consts:
        buffers[7] = ctx.gelu_table()
    for index, operand in ((8, affine), (9, squares), (10, gate)):
        if operand is not None:
            buffers[index] = operand
    prog.dispatch(pso, buffers, grid=(tiles_m * tiles_n, 1, 1), threadgroup=(32 * tile.ks, 1, 1),
                  constants={4: params.tobytes(), 11: np.float32(eps).tobytes()})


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


def rms_affine(ctx: Context, prog: Program, x: Operand, affine: Operand, out: Operand, rows: int, width: int, *,
               eps: float = 1e-6, adaptive: bool, branch: Operand | None = None, previous: Operand | None = None,
               state: Operand | None = None, out_f32: Operand | None = None) -> None:
    """Gemma RMSNorm (affine = weight) or adaptive RMSNorm (affine = [scale | shift | gate] modulation).

    With branch/previous/state: state = x + bf16(branch * gate(previous)) first (residual_adarms).
    With out_f32: also writes the result as float32."""
    groups = -(-width // 128)
    residual = branch is not None
    pso = ctx.pipeline("pe_rms_affine", {400: width, 401: groups, 402: adaptive, 403: residual,
                                         404: out_f32 is not None})
    buffers = {0: x, 1: affine, 3: branch if residual else x, 4: previous if residual else affine, 5: out,
               6: state if residual else out}
    if out_f32 is not None:
        buffers[7] = out_f32
    prog.dispatch(pso, buffers, grid=(rows, 1, 1), threadgroup=(groups * 32, 1, 1),
                  constants={2: np.float32(eps).tobytes()})


def layer_norm(ctx: Context, prog: Program, x: Operand, w: Operand, b: Operand, out: Operand, rows: int, width: int,
               eps: float = 1e-6) -> None:
    pso = ctx.pipeline("pe_layer_norm", {405: ctx.options.vector_norm and width % 8 == 0})
    threads = 32 * -(-(-(-width // 8)) // 32)
    prog.dispatch(pso, {0: x, 1: w, 2: b, 3: out}, grid=(rows, 1, 1), threadgroup=(threads, 1, 1),
                  constants={4: np.float32(eps).tobytes(), 5: np.uint32(width).tobytes()})


def _attn_params(b, h, d, ql, kl, gqa, scale, bq, bk, q_strides, k_strides, v_strides, o_strides) -> bytes:
    nq, nk = -(-ql // bq), -(-kl // bk)
    nq_al, nk_al = ql // bq, kl // bk
    ints = np.array([b, h, d, ql, kl, gqa], dtype=np.int32).tobytes() + np.float32(scale).tobytes()
    ints += np.array([nq, nk, nq_al, nk_al, ql - nq_al * bq, kl - nk_al * bk, kl - ql], dtype=np.int32).tobytes()
    ints += np.zeros(0, np.int32).tobytes()
    strides = np.array([*q_strides, *k_strides, *v_strides, *o_strides], dtype=np.int64).tobytes()
    return ints + strides


def attention(ctx: Context, prog: Program, q: Operand, k: Operand, v: Operand, o: Operand, *, heads: int,
              kv_heads: int, q_len: int, k_len: int, head_dim: int, scale: float, q_strides, k_strides, v_strides,
              o_strides, batch: int = 1, tiling: tuple[int, int, int, int] | None = None, output_dims: int = 0) -> None:
    """Full bidirectional attention (MLX NAX kernels): head_dim 96 (one D group) or 256 (D split in two).
    Strides are (batch, head, row) in elements. `tiling` (BQ, BK, WM, WN) picks another head-dim-256 kernel.
    `output_dims` stores only the leading dims of padded heads (head dim 96, full query tiles)."""
    bq, bk = 64, 32
    if head_dim == 256:
        bq, bk, wm, wn = tiling or (64, 32, 4, 2)
        name = f"pe_attention_nax_dsplit_{bq}_{bk}_256_{wm}_{wn}"
    elif head_dim == 96:
        name, wm, wn = "pe_attention_nax_64_32_96_96_4_1", 4, 1
    else:
        raise ValueError(f"no attention kernel for head dim {head_dim}")
    if output_dims and (head_dim != 96 or q_len % bq):
        raise ValueError("output_dims needs head dim 96 and full query tiles")
    pso = ctx.pipeline(name, {200: q_len % bq == 0, 201: k_len % bk == 0, 300: False, 301: False, 302: False,
                              303: False, 304: 0, 306: output_dims})
    params = _attn_params(batch, heads, head_dim, q_len, k_len, heads // kv_heads, scale, bq, bk, q_strides,
                          k_strides, v_strides, o_strides)
    prog.dispatch(pso, {0: q, 1: k, 2: v, 3: o}, grid=(-(-q_len // bq), heads, batch), threadgroup=(32, wm, wn),
                  constants={4: params})


def attention_split(ctx: Context, prog: Program, q: Operand, k: Operand, v: Operand, o: Operand,
                    scratch: Buffer, *, rows: int, k_len: int, head_dim: int, scale: float,
                    k_row_stride: int | None = None, split_blocks: int | None = None,
                    counters: Buffer | None = None, during_split=None) -> None:
    """Attention of `rows` single-token query rows [rows, head_dim] (contiguous) to one key/value head,
    split over key blocks as MLX's split kernel (16-row groups, 32-key blocks, 320 target threadgroups),
    then reduced into o [rows, head_dim]. `split_blocks` overrides MLX's key blocks per split.

    With `counters` (zeroed int32s, one per 16-row group; left zeroed) the last split of each row group
    performs the reduction in the same dispatch, with the same arithmetic. `during_split` is called after the
    split kernel is recorded and before the reduction's barrier, to add dispatches that may overlap it."""
    bk, bq, target = 32, 16, 320
    nk = -(-k_len // bk)
    row_groups = -(-rows // bq)
    blocks = max(1, target // row_groups)
    split_blocks = -(-nk // blocks) if split_blocks is None else split_blocks
    blocks = -(-nk // split_blocks)
    kst = head_dim if k_row_stride is None else k_row_stride
    params = _attn_params(1, rows, head_dim, 1, k_len, rows, scale, 1, bk, (rows * head_dim, head_dim, head_dim),
                          (0, 0, kst), (0, 0, kst), (0, 0, 0))
    # AttnParams uses NQ = 1, NQ_aligned = 0 and qL_rem = qL for the split kernel.
    head = np.frombuffer(params[:56], dtype=np.int32).copy()
    head[7], head[9], head[11] = 1, 0, 1
    params = head.tobytes() + params[56:]
    need = rows * blocks * (head_dim + 2) * 4
    if scratch.nbytes < need:
        raise ValueError("attention scratch buffer too small")
    partials, sums, maxs = (scratch, 0), (scratch, rows * blocks * head_dim * 4), (scratch, rows * blocks * (head_dim + 1) * 4)
    fused = counters is not None
    if fused and counters.nbytes < row_groups * 4:
        raise ValueError("one counter per 16-row group")
    pso = ctx.pipeline(f"pe_attention_split_nax_32_{head_dim}_2", {201: k_len % bk == 0, 301: False, 305: fused})
    buffers = {0: q, 1: k, 2: v, 3: partials, 4: sums, 5: maxs}
    if fused:
        buffers.update({8: counters, 9: o})
    prog.dispatch(pso, buffers, grid=(blocks * row_groups, 1, 1),
                  threadgroup=(32, 2, 1), constants={6: params, 7: np.int32(split_blocks).tobytes()})
    if during_split is not None and ctx.options.prefetch_mb:
        during_split()
    if fused:
        return
    prog.barrier()
    red = ctx.pipeline(f"pe_split_reduce_{head_dim}")
    prog.dispatch(red, {0: partials, 1: sums, 2: maxs, 3: o}, grid=(1, rows, 1), threadgroup=(32, 1, 1),
                  constants={4: np.int32(blocks).tobytes(), 5: np.int32(head_dim).tobytes()})


def attention_scores(ctx: Context, prog: Program, q: Operand, k: Operand, v: Operand, o: Operand, scores: Buffer, *,
                     rows: int, k_len: int, head_dim: int, scale: float, key_groups: int = 9,
                     tile: ThinTile = ThinTile(1, 2, 4)) -> None:
    """The attention of `attention_split` in two phases without partial outputs: float32 scores [rows, k_len], then
    softmax times values in threadgroups of 16 rows by 32 output dims whose `key_groups` simdgroups split
    the keys."""
    lds = -(-k_len // 32) * 32
    if scores.nbytes < -(-rows // 16) * 16 * lds * 4:
        raise ValueError("attention scratch buffer too small")
    gemm_thin(ctx, prog, q, k, scores, rows, k_len, head_dim, epilogue=EPI_FLOAT, ldd=lds, tile=tile)
    prog.barrier()
    params = np.array([rows, k_len, head_dim, lds], np.int32).tobytes() + np.float32(scale).tobytes()
    prog.dispatch(ctx.pipeline(f"pe_attention_values_2_{key_groups}"), {0: scores, 1: v, 2: o},
                  grid=(head_dim // 32, -(-rows // 16), 1), threadgroup=(32 * key_groups, 1, 1),
                  constants={3: params})


def linear_f32_bias(ctx: Context, prog: Program, x: Operand, w: Operand, bias: Operand, out: Operand, m: int, n: int,
                    k: int) -> None:
    """out = bf16(x @ w.T + bias) for float32 x [m, k] and w [n, k], as MLX's TF32 addmm followed by a cast."""
    if splitk_plan(m, n, k) is not None or (m <= 64 and n <= 64):
        raise ValueError("this shape takes another MLX route")
    t = GemmTile(64, 128, 256, 2, 4, 2)
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, k, k, n, n, tiles_m, tiles_n, t.swizzle_log, k // t.bk], dtype=np.int32)
    pso = ctx.pipeline("pe_gemm_f32_bias_64_128_256_2_4_true", {200: m % t.bm == 0, 201: n % t.bn == 0,
                                                                  202: k % t.bk == 0})
    tile_count = 1 << t.swizzle_log
    prog.dispatch(pso, {0: x, 1: w, 2: bias, 3: out}, grid=(tiles_n * tile_count, -(-tiles_m // tile_count), 1),
                  threadgroup=(t.wm * t.wn * 32, 1, 1), constants={4: params.tobytes()})


def linear_f32_euler(ctx: Context, prog: Program, h: Operand, w: Operand, bias: Operand, x: Operand,
                     partials: Buffer, m: int, n: int, k: int, dt: float) -> None:
    """x += dt * (h @ w.T + bias) for float32 h [m, k] and w [n, k], with MLX's TF32 split-K route."""
    plan = splitk_plan(m, n, k)
    if plan is None or plan[0] != GemmTile(64, 64, 256, 2, 2, 0):
        raise ValueError("this shape takes another MLX route")
    t, partition = plan
    parts = -(-k // partition)
    if partials.nbytes < parts * m * n * 4:
        raise ValueError("partials buffer too small")
    tiles_m, tiles_n = -(-m // t.bm), -(-n // t.bn)
    params = np.array([m, n, k, k, k, n, n, tiles_m, tiles_n, t.swizzle_log, 0], dtype=np.int32)
    pso = ctx.pipeline("pe_gemm_splitk_f32_64_64_256_2_2_true", {200: m % t.bm == 0, 201: n % t.bn == 0})
    grid = (tiles_n * tiles_m * parts, 1, 1)
    prog.dispatch(pso, {0: h, 1: w, 2: partials}, grid=grid, threadgroup=(t.wm * t.wn * 32, 1, 1),
                  constants={4: params.tobytes(), 5: np.int32(partition).tobytes()})
    prog.barrier()
    red = ctx.pipeline("pe_splitk_bias_euler")
    prog.dispatch(red, {0: partials, 1: bias, 2: x}, grid=(-(-n // 32), m, 1), threadgroup=(32, 1, 1),
                  constants={4: params.tobytes(), 5: np.int32(parts).tobytes(), 6: np.float32(dt).tobytes()})


def rope(ctx: Context, prog: Program, x: Operand, rows: int, heads: int, head_dim: int, *, ld: int | None = None,
         offset: int = 0, base: float = 10_000.0) -> None:
    """In-place RoPE on [rows, heads * head_dim] (mx.fast.rope, non-traditional, positions offset + row)."""
    pso = ctx.pipeline("pe_rope")
    hd2 = head_dim // 2
    tx = min(hd2, 128)
    prog.dispatch(pso, {0: x}, grid=(-(-hd2 // tx), heads, rows), threadgroup=(tx, 1, 1),
                  constants={1: np.int32(heads * head_dim if ld is None else ld).tobytes(),
                             2: np.int32(head_dim).tobytes(), 3: np.int32(offset).tobytes(),
                             4: np.float32(np.log2(base)).tobytes()})


def patch_embed(ctx: Context, prog: Program, pixels: Operand, w: Operand, bias: Operand, pos: Operand, out: Operand, *,
                images: int, size: int = 224, patch: int = 14, channels: int = 3, width: int = 1152) -> None:
    """out[img * P + p] = bf16(conv(pixels)[p] + bias + pos[p]) in float32 (SigLIP patch embedding)."""
    grid_w = size // patch
    rows = ctx.options.patch_rows
    pso = ctx.pipeline(f"pe_patch_embed_{rows}")
    dims = np.array([size, patch, channels, width, grid_w], dtype=np.int32).tobytes()
    prog.dispatch(pso, {0: pixels, 1: w, 2: bias, 3: pos, 4: out},
                  grid=(-(-width // 128), -(-grid_w * grid_w // rows), images), threadgroup=(128, 1, 1),
                  constants={5: dims})


def unpad_heads(ctx: Context, prog: Program, src: Operand, dst: Operand, rows: int, heads: int, head_dim: int,
                padded: int) -> None:
    """[rows, heads, padded] -> [rows, heads * head_dim]."""
    pso = ctx.pipeline("pe_unpad_heads")
    prog.dispatch(pso, {0: src, 1: dst}, grid=(heads, rows, 1), threadgroup=(head_dim, 1, 1),
                  constants={2: np.int32(padded).tobytes()})


def prefetch(ctx: Context, prog: Program, data: Operand, nbytes: int, *, stride: int = 128, reads: int = 64) -> None:
    """Read one word per `stride` bytes of data[:nbytes], so the range is in the system-level cache for the next
    kernel. Writes nothing."""
    buf, offset = data if isinstance(data, tuple) else (data, 0)
    nbytes = min(nbytes, buf.nbytes - offset)
    threads = -(-nbytes // (stride * reads))
    prog.dispatch(ctx.pipeline("pe_prefetch"), {0: (buf, offset), 1: ctx.sink()}, grid=(-(-threads // 32), 1, 1),
                  threadgroup=(32, 1, 1), constants={2: np.uint32(nbytes // 4).tobytes(),
                                                     3: np.uint32(stride // 4).tobytes(), 4: np.uint32(reads).tobytes()})
