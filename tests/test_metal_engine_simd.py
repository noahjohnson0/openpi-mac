"""The engine's simdgroup_matrix kernels against MLX on a GPU without tensor units (M4 and earlier).

There MLX runs its steel GEMM, and these kernels reproduce it bit for bit on Pro and Max GPUs, split-K partitions
included. The action expert's few-row GEMMs add partial sums in another order (MLX has a wide GEMV for up to 15
rows), so there rare elements differ, as they do where MLX picks other tiles or split limits on base and Ultra GPUs
(`matches`). Attention is held to a fixed error against a float64 reference, except SigLIP's, which is MLX's kernel.
Tests marked `any_gpu` compare the kernels with exact arithmetic and also run on GPUs with tensor units. There
`test_mlx_comparisons_on_tensor_gpus` runs the others, with MLX told to take its path for an M4 Pro.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from openpi_mac.metal_engine import host as engine_host  # noqa: E402
from openpi_mac.metal_engine import ops, simd  # noqa: E402
from openpi_mac.metal_engine.dtypes import from_bf16, to_bf16  # noqa: E402

if not (engine_host.BUILD / "pi05_simd.metallib").exists():
    pytest.skip("Metal engine not built (native/metal_engine/build.sh)", allow_module_level=True)


@pytest.fixture(scope="module")
def any_ctx():
    c = engine_host.Context(kernels="simd")
    yield c
    c.close()


@pytest.fixture
def ctx(any_ctx):
    """For comparisons with MLX, which takes the same path only without tensor units."""
    from openpi_mac.mlx_pi.prefill_quant import has_tensor_units

    if has_tensor_units():
        pytest.skip("MLX uses the tensor units on this GPU")
    return any_ctx


RNG = np.random.default_rng(0)


def bits(shape, scale=1.0):
    return to_bf16((RNG.standard_normal(shape) * scale).astype(np.float32))


def to_mx(b):
    return mx.array(from_bf16(b)).astype(mx.bfloat16)


def as_np(x):
    return np.array(x.astype(mx.float32))


def read(buf, shape):
    return from_bf16(buf.view(np.uint16, shape))


def equal(got, want):
    np.testing.assert_array_equal(got, want)


def matches(got, want, rows):
    """Bit for bit on Pro and Max GPUs; elsewhere, and for the action expert's GEMMs, the tolerance of the tensor-unit
    thin GEMM tests."""
    if rows > 64 and mx.device_info()["architecture"][-1] == "s":
        equal(got, want)
    else:
        assert np.mean(got == want) >= 0.999 and rel(got, want) <= 2e-4


def rel(x, reference):
    return np.sqrt(np.mean((x - reference) ** 2) / np.mean(reference ** 2))


# Every projection of the two-camera shapes, the one-camera SigLIP shapes (where MLX splits K) and odd row counts.
GEMMS = [(524, 2048, 2048), (524, 256, 2048), (524, 2048, 16384), (530, 2048, 2048), (513, 256, 2048),
         (512, 1152, 1152), (512, 4304, 1152), (512, 1152, 4304), (512, 2048, 1152), (768, 1152, 4304),
         (256, 1152, 1152), (256, 1152, 4304), (10, 2560, 1024), (10, 1024, 2048), (10, 8192, 1024),
         (10, 1024, 4096), (50, 1024, 2048), (50, 1024, 4096), (16, 1024, 2048)]


@pytest.mark.parametrize("m,n,k", GEMMS)
def test_gemm_matches_mlx(ctx, m, n, k):
    x, w = bits((m, k)), bits((n, k), k ** -0.5)
    want = as_np(to_mx(x) @ to_mx(w).T)
    d = ctx.alloc(m * n * 2)
    prog = ctx.program()
    a, b = ctx.array(x), ops.weight(ctx, w, transpose_b=True)
    (ops.gemm_thin if m <= 64 else lambda *args, **kw: ops.matmul(*args, transpose_b=True, **kw))(
        ctx, prog, a, b, d, m, n, k)
    prog.run()
    matches(read(d, (m, n)), want, m)


def test_gemm_split_matches_plain_sum_order(any_ctx):
    """any_gpu: every simdgroup count and the unsplit loop stay within rounding of the float64 product."""
    m, n, k = 10, 1024, 2048
    x, w = bits((m, k)), bits((n, k), k ** -0.5)
    exact = from_bf16(x).astype(np.float64) @ from_bf16(w).astype(np.float64).T
    for simdgroups in (1, 2, 4, 8, 16):
        d = any_ctx.alloc(m * n * 2)
        prog = any_ctx.program()
        simd.gemm(any_ctx, prog, any_ctx.array(x), ops.weight(any_ctx, w, transpose_b=True), d, m, n, k,
                  simdgroups=simdgroups)
        prog.run()
        assert rel(read(d, (m, n)), exact) < 2e-3


def test_tile_groups_do_not_change_results(any_ctx):
    """any_gpu: the launch order of the tiles."""
    m, n, k = 300, 640, 512
    a, b = any_ctx.array(bits((m, k))), ops.weight(any_ctx, bits((n, k)), transpose_b=True)
    outs = []
    for group in (1, 2, 5, 19):
        d = any_ctx.alloc(m * n * 2)
        prog = any_ctx.program()
        simd.gemm(any_ctx, prog, a, b, d, m, n, k, group=group)
        prog.run()
        outs.append(d.view(np.uint16, (m, n)).copy())
    for out in outs[1:]:
        equal(out, outs[0])


@pytest.mark.parametrize("m,n,k", [(524, 16384, 2048), (10, 4096, 1024), (50, 4096, 1024)])
def test_gate_up_gelu_matches_mlx(ctx, m, n, k):
    x, g, u = bits((m, k)), bits((n, k), k ** -0.5), bits((n, k), k ** -0.5)
    X = to_mx(x)
    want = as_np(nn.gelu_approx(X @ to_mx(g).T) * (X @ to_mx(u).T))
    d = ctx.alloc(m * n * 2)
    prog = ctx.program()
    b = ops.weight(ctx, ops.interleave_gate_up(g, u), transpose_b=True)
    ops.matmul(ctx, prog, ctx.array(x), b, d, m, 2 * n, k, transpose_b=True, epilogue=ops.EPI_GELU_MUL)
    prog.run()
    matches(read(d, (m, n)), want, m)


def test_residual_matches_mlx(ctx):
    m, n, k = 524, 2048, 16384
    x, w, r = bits((m, k)), bits((n, k), k ** -0.5), bits((m, n))
    want = as_np(to_mx(r) + to_mx(x) @ to_mx(w).T)
    c = ctx.array(r)
    prog = ctx.program()
    ops.matmul(ctx, prog, ctx.array(x), ops.weight(ctx, w, transpose_b=False), c, m, n, k, transpose_b=False,
               epilogue=ops.EPI_RESIDUAL, c=c)
    prog.run()
    equal(read(c, (m, n)), want)


@pytest.mark.parametrize("m", [256, 512])
def test_siglip_epilogues_match_mlx(ctx, m):
    """q | k | v with bias, fc1 with bias and GELU, fc2 with bias and residual."""
    wd, mlp, heads = 1152, 4304, 16
    h, x = bits((m, wd)), bits((m, wd))
    w0, b0 = bits((3 * wd, wd), wd ** -0.5), bits(3 * wd)
    w1, b1 = bits((mlp, wd), wd ** -0.5), bits(mlp)
    w2, b2 = bits((wd, mlp), mlp ** -0.5), bits(wd)

    def addmm(y, w, b):
        return mx.addmm(to_mx(b), y, to_mx(w).T)

    H = to_mx(h)
    want_qkv = np.stack([as_np(addmm(H, w0[i * wd: (i + 1) * wd], b0[i * wd: (i + 1) * wd])) for i in range(3)])
    act = nn.gelu_approx(addmm(H, w1, b1))
    want = as_np(to_mx(x) + addmm(act, w2, b2))
    hb, qkv, ab, xb = ctx.array(h), ctx.alloc(3 * m * wd * 2), ctx.alloc(m * mlp * 2), ctx.array(x)

    def weight(w):
        return ops.weight(ctx, w, transpose_b=True)

    prog = ctx.program()
    ops.matmul(ctx, prog, hb, weight(w0), qkv, m, 3 * wd, wd, transpose_b=True, epilogue=ops.EPI_BIAS_HEADS,
               bias=ctx.array(b0), heads=(wd // heads, wd // heads))
    ops.matmul(ctx, prog, hb, weight(w1), ab, m, mlp, wd, transpose_b=True, epilogue=ops.EPI_BIAS_GELU,
               bias=ctx.array(b1))
    ops.matmul(ctx, prog, ab, weight(w2), xb, m, wd, mlp, transpose_b=True, epilogue=ops.EPI_BIAS_RESIDUAL, c=xb,
               bias=ctx.array(b2))
    prog.run()
    matches(read(qkv, (3, m, wd)), want_qkv, m)
    equal(read(ab, (m, mlp)), as_np(act))
    matches(read(xb, (m, wd)), want, m)


@pytest.mark.parametrize("m,wd,offset", [(524, 2048, 0), (530, 2048, 0), (10, 1024, 524)])
def test_qkv_rope_matches_mlx(ctx, m, wd, offset):
    """The fused projection with RoPE: the prefix (m = 524) and the action expert (m = 10, after the prefix)."""
    heads, hd = 8, 256
    x = bits((m, wd))
    q, k, v = (bits((n, wd), wd ** -0.5) for n in (heads * hd, hd, hd))
    X = to_mx(x)
    if offset:  # the MLX policy fuses the expert's projections
        out = X @ to_mx(np.concatenate([q, k, v])).T
        parts = out[:, : heads * hd], out[:, heads * hd: (heads + 1) * hd], out[:, (heads + 1) * hd:]
    else:
        parts = [X @ to_mx(w).T for w in (q, k, v)]

    def rope(t, n):
        y = mx.fast.rope(t.reshape(1, m, n, hd).transpose(0, 2, 1, 3), hd, traditional=False, base=1e4, scale=1.0,
                         offset=offset)
        return as_np(y.transpose(0, 2, 1, 3).reshape(m, n * hd))

    d, kc, vc = ctx.alloc(m * heads * hd * 2), ctx.alloc((offset + m) * hd * 2), ctx.alloc((offset + m) * hd * 2)
    w = ops.weight(ctx, ops.pack_qkv(q, k, v, hd), transpose_b=True)
    prog = ctx.program()
    if offset:
        ops.gemm_thin(ctx, prog, ctx.array(x), w, d, m, (heads + 2) * hd, wd, epilogue=ops.EPI_QKV_ROPE, k_cache=kc,
                      v_cache=vc, q_cols=heads * hd, kv_cols=hd, position=offset, cache_rows=m)
    else:
        ops.prefix_qkv(ctx, prog, ctx.array(x), w, d, m, heads, hd, wd, caches=(kc, vc))
    prog.run()
    matches(read(d, (m, heads * hd)), rope(parts[0], heads), m)
    matches(read(kc, (offset + m, hd))[offset:], rope(parts[1], 1), m)
    matches(read(vc, (offset + m, hd))[offset:], as_np(parts[2]), m)


def test_action_projections_match_mlx(ctx):
    m, wd, dim, dt = 10, 1024, 32, -0.1
    x = RNG.standard_normal((m, dim)).astype(np.float32)
    w, b = (RNG.standard_normal((wd, dim)) * 0.2).astype(np.float32), RNG.standard_normal(wd).astype(np.float32)
    want = as_np(mx.addmm(mx.array(b), mx.array(x), mx.array(w).T).astype(mx.bfloat16))
    h = from_bf16(bits((m, wd)))
    w2, b2 = (RNG.standard_normal((dim, wd)) * 0.03).astype(np.float32), RNG.standard_normal(dim).astype(np.float32)
    want_x = np.array(mx.array(x) + dt * mx.addmm(mx.array(b2), mx.array(h), mx.array(w2).T))
    out, xb = ctx.alloc(m * wd * 2), ctx.array(x)
    prog = ctx.program()
    ops.linear_f32_bias(ctx, prog, xb, ops.weight(ctx, w, transpose_b=True), ctx.array(b), out, m, wd, dim)
    ops.linear_f32_euler(ctx, prog, ctx.array(h), ops.weight(ctx, w2, transpose_b=True), ctx.array(b2), xb,
                         ctx.alloc(16), m, dim, wd, dt)
    prog.run()
    equal(read(out, (m, wd)), want)
    equal(xb.view(np.float32, (m, dim)), want_x)


def test_vision_attention_matches_mlx(ctx):
    images, tokens, heads, hd = 2, 256, 16, 72
    q, k, v = (bits((images, tokens, heads * hd)) for _ in range(3))
    Q, K, V = (to_mx(t).reshape(images, tokens, heads, hd).transpose(0, 2, 1, 3) for t in (q, k, v))
    want = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).transpose(0, 2, 1, 3))
    o = ctx.alloc(images * tokens * heads * hd * 2)
    strides = (tokens * heads * hd, hd, heads * hd)
    prog = ctx.program()
    ops.attention(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o, heads=heads, kv_heads=heads, q_len=tokens,
                  k_len=tokens, head_dim=hd, scale=hd ** -0.5, q_strides=strides, k_strides=strides,
                  v_strides=strides, o_strides=strides, batch=images)
    prog.run()
    equal(read(o, (images, tokens, heads, hd)), want)


# Relative error of float32 scores and bf16 outputs on these random inputs, with a margin of about 10%.
ATTENTION_ERROR = 1.8e-3


def attention_error(ctx, q, k, v, rows, hd, record, *, mlx=True):
    """(engine, MLX) relative errors against softmax attention in float64; q [rows, hd], one key/value head."""
    q64, k64, v64 = (from_bf16(t).astype(np.float64) for t in (q.reshape(-1, hd), k, v))
    scores = q64 @ k64.T * hd ** -0.5
    weights = np.exp(scores - scores.max(1, keepdims=True))
    exact = weights / weights.sum(1, keepdims=True) @ v64
    o = ctx.alloc(-(-rows // 16) * 16 * hd * 2)
    prog = ctx.program()
    record(prog, o)
    prog.run()
    ours = rel(read(o, (rows, hd)), exact)
    if not mlx:
        return ours, None
    out = mx.fast.scaled_dot_product_attention(to_mx(q).reshape(1, 1, rows, hd), to_mx(k)[None, None],
                                               to_mx(v)[None, None], scale=hd ** -0.5)
    return ours, rel(as_np(out).reshape(rows, hd), exact)


@pytest.mark.parametrize("tokens,keys", [(10, 534), (10, 524), (10, 37), (50, 866)])
def test_expert_attention_is_as_accurate_as_mlx(any_ctx, tokens, keys):
    """any_gpu: scores stay in float32, where MLX rounds them to bf16."""
    ctx, hd, rows = any_ctx, 256, tokens * 8
    q, k, v = bits((rows, hd)), bits((keys, hd)), bits((keys, hd))

    def record(prog, o):
        ops.attention_scores(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o,
                             ctx.alloc(-(-rows // 16) * 16 * -(-keys // 32) * 32 * 4), rows=rows, k_len=keys,
                             head_dim=hd, scale=hd ** -0.5)

    ours, mlx = attention_error(ctx, q, k, v, rows, hd, record)
    print(f"engine {ours:.3e}, MLX {mlx:.3e}")
    assert ours <= min(1.02 * mlx, ATTENTION_ERROR)


def test_prefix_attention_is_as_accurate_as_mlx(any_ctx):
    """any_gpu: scores stay in float32, where MLX's unfused path rounds them to bf16."""
    ctx, tokens, heads, hd = any_ctx, 524, 8, 256
    q, k, v = bits((tokens, heads * hd)), bits((tokens, hd)), bits((tokens, hd))

    def record(prog, o):
        ops.prefix_attention(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o,
                             ctx.alloc(tokens * heads * 544 * 4), tokens=tokens, heads=heads, head_dim=hd)

    ours, mlx = attention_error(ctx, q, k, v, tokens * heads, hd, record)
    print(f"engine {ours:.3e}, MLX {mlx:.3e}")
    assert ours <= min(1.02 * mlx, ATTENTION_ERROR)


def test_splitk_plan():
    """The plans MLX 0.32.5 computes for these shapes (steel_gemm_splitk_axpby)."""
    assert simd.splitk(524, 2048, 16384) == (1, 16384)
    assert simd.splitk(524, 256, 2048) == (2, 1024)
    assert simd.splitk(256, 1152, 4304) == (2, 2144)
    assert simd.splitk(10, 1024, 2048) == (4, 512)
    assert simd.splitk(10, 1024, 4096) == (8, 512)
    assert simd.splitk(10, 32, 1024) == (32, 32)
    assert simd.splitk(10, 2560, 1024) == (1, 1024)


def test_gelu_table_matches_mlx(ctx):
    table = ctx.gelu_table().view(np.uint16, (65536,)).copy()
    inputs = np.arange(65536, dtype=np.uint16)
    finite = (inputs & 0x7F80) != 0x7F80
    equal(from_bf16(table)[finite], as_np(nn.gelu_approx(to_mx(inputs)))[finite])


def test_uneven_simdgroup_split_is_rejected(any_ctx):
    with pytest.raises(ValueError, match="simdgroups"):
        simd.gemm(any_ctx, any_ctx.program(), None, None, None, 10, 32, 40, simdgroups=16)


def test_mlx_comparisons_on_tensor_gpus():
    """any_gpu: this file's MLX comparisons, in a process where MLX takes its route for a GPU without tensor units."""
    from openpi_mac.mlx_pi.prefill_quant import has_tensor_units

    if not has_tensor_units():
        pytest.skip("the comparisons run directly")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", __file__],
                          env=os.environ | {"MLX_METAL_GPU_ARCH": "applegpu_g16s"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]
    assert " passed, 2 skipped in" in done.stdout, done.stdout[-3000:]


def test_context_selects_kernels_by_gpu_family(any_ctx):
    from openpi_mac.mlx_pi.prefill_quant import has_tensor_units

    if "MLX_METAL_GPU_ARCH" in os.environ:
        pytest.skip("MLX reports another GPU")
    default = engine_host.Context()
    assert default.kernels == ("tensor" if has_tensor_units() else "simd")
    default.close()
    if not has_tensor_units():
        with pytest.raises(RuntimeError, match="family 10"):
            engine_host.Context(kernels="tensor")
