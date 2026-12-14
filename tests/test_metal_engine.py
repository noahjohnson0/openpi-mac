"""Metal engine kernels against the MLX operations they replace.

Needs an M5-class GPU (tensor units) and a build from native/metal_engine/build.sh. BF16 kernels that use
MLX's loops and rounding sequence must match bit for bit; the tolerance in `assert_close` covers the
documented exceptions (thin GEMM partial sums, prefix attention, the patch convolution). The action expert's
attention is held to MLX's own error against a float64 reference.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from openpi_mac.metal_engine import host as engine_host  # noqa: E402
from openpi_mac.metal_engine import ops  # noqa: E402
from openpi_mac.metal_engine.dtypes import from_bf16, to_bf16  # noqa: E402

if not (engine_host.BUILD / "libpi05engine.dylib").exists():
    pytest.skip("Metal engine not built (native/metal_engine/build.sh)", allow_module_level=True)


@pytest.fixture(scope="module")
def ctx():
    from openpi_mac.mlx_pi.prefill_quant import has_tensor_units

    if not has_tensor_units():
        pytest.skip("needs a GPU with tensor units")
    c = engine_host.Context()
    yield c
    c.close()


RNG = np.random.default_rng(0)


def bf16_bits(shape, scale=1.0):
    return to_bf16((RNG.standard_normal(shape) * scale).astype(np.float32))


def mlx_bf16(bits):
    return mx.array(from_bf16(bits)).astype(mx.bfloat16)


def as_np(x):
    return np.array(x.astype(mx.float32))


def read(buf, shape, offset=0):
    return from_bf16(buf.view(np.uint16, shape, offset))


def bit_exact(got, want):
    return np.mean(got.view(np.uint32) == want.view(np.uint32))


def assert_close(got, want, *, exact=1.0, rel=0.0):
    frac = bit_exact(got, want)
    err = np.sqrt(np.mean((got - want) ** 2) / max(np.mean(want ** 2), 1e-30))
    assert frac >= exact and err <= rel, f"bit-exact fraction {frac:.5f}, relative RMS {err:.2e}"


def run(prog):
    prog.run()


# ----------------------------------------------------------------------------------------------- GEMMs
@pytest.mark.parametrize("m,k,n,tb", [(524, 2048, 2048, False), (524, 2048, 512, False), (512, 1152, 1152, True),
                                      (512, 1152, 4304, True), (300, 512, 640, True)])
def test_gemm_matches_mlx(ctx, m, k, n, tb):
    x, w = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5)
    X, W = mlx_bf16(x), mlx_bf16(w)
    want = as_np(X @ W.T)
    a, d = ctx.array(x), ctx.alloc(m * n * 2)
    b = ctx.array(w if tb else np.ascontiguousarray(w.T))
    prog = ctx.program(concurrent=True)
    ops.matmul(ctx, prog, a, b, d, m, n, k, transpose_b=tb, scratch=ctx.alloc(m * n * 4 * 16))
    run(prog)
    assert_close(read(d, (m, n)), want)


def test_gemm_gelu_mul_matches_mlx(ctx):
    m, k, n = 524, 2048, 1024
    x, g, u = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5), bf16_bits((n, k), k ** -0.5)
    X = mlx_bf16(x)
    want = as_np(nn.gelu_approx(X @ mlx_bf16(g).T) * (X @ mlx_bf16(u).T))
    a, d = ctx.array(x), ctx.alloc(m * n * 2)
    b = ctx.array(np.ascontiguousarray(ops.interleave_gate_up(g, u).T))
    prog = ctx.program()
    ops.gemm(ctx, prog, a, b, d, m, 2 * n, k, transpose_b=False, epilogue=ops.EPI_GELU_MUL)
    run(prog)
    assert_close(read(d, (m, n)), want)


def test_splitk_residual_matches_mlx(ctx):
    m, k, n = 524, 16384, 2048
    x, w, r = bf16_bits((m, k)), bf16_bits((k, n), k ** -0.5), bf16_bits((m, n))
    want = as_np(mlx_bf16(r) + mlx_bf16(x) @ mlx_bf16(w))
    a, b, c = ctx.array(x), ctx.array(w), ctx.array(r)
    prog = ctx.program(concurrent=True)
    ops.matmul(ctx, prog, a, b, c, m, n, k, transpose_b=False, scratch=ctx.alloc(4 * m * n * 4),
               epilogue=ops.EPI_RESIDUAL, c=c)
    run(prog)
    assert_close(read(c, (m, n)), want)


# ----------------------------------------------------------------------------------------------- thin GEMMs
# (rows the engine runs, tile): the default, and the action expert's layout at horizon 10 (10 rows padded to 16).
THIN = pytest.mark.parametrize("rows,tile", [(10, ops.ThinTile()), (16, ops.ThinTile(1, 2, 4))])


def padded(x, rows):
    return np.pad(x, ((0, rows - x.shape[0]), (0, 0)))


@THIN
@pytest.mark.parametrize("n,k", [(2560, 1024), (1024, 2048), (1024, 4096), (8192, 1024)])
def test_thin_gemm_matches_mlx(ctx, n, k, rows, tile):
    m = 10
    x, w = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5)
    want = as_np(mlx_bf16(x) @ mlx_bf16(w).T)
    a, b, d = ctx.array(padded(x, rows)), ctx.array(w), ctx.alloc(rows * n * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, rows, n, k, tile=tile)
    run(prog)
    # Partial sums are added in another order than MLX's, so rare elements differ.
    assert_close(read(d, (m, n)), want, exact=0.999, rel=2e-4)


@THIN
def test_thin_qkv_rope_cache_matches_mlx(ctx, rows, tile):
    m, k, p, hd = 10, 1024, 524, 256
    x, w = bf16_bits((m, k)), bf16_bits((2560, k), k ** -0.5)
    qkv = mlx_bf16(x) @ mlx_bf16(w).T
    q = mx.fast.rope(qkv[:, :2048].reshape(1, m, 8, hd).transpose(0, 2, 1, 3), hd, traditional=False, base=1e4,
                     scale=1.0, offset=p)
    kk = mx.fast.rope(qkv[:, 2048:2304].reshape(1, m, 1, hd).transpose(0, 2, 1, 3), hd, traditional=False,
                      base=1e4, scale=1.0, offset=p)
    a = ctx.array(padded(x, rows))
    b = ctx.array(ops.pack_qkv(w[:2048], w[2048:2304], w[2304:], hd))
    d, kc, vc = ctx.alloc(rows * 2048 * 2), ctx.alloc((p + m) * hd * 2), ctx.alloc((p + m) * hd * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, rows, 2560, k, epilogue=ops.EPI_QKV_ROPE, k_cache=kc, v_cache=vc, q_cols=2048,
                  kv_cols=256, position=p, tile=tile, cache_rows=m)
    run(prog)
    assert_close(read(d, (m, 2048)), as_np(q.transpose(0, 2, 1, 3).reshape(m, 2048)), exact=0.999, rel=2e-4)
    assert_close(read(kc, (p + m, hd))[p:], as_np(kk.reshape(m, hd)), exact=0.999, rel=2e-4)
    assert_close(read(vc, (p + m, hd))[p:], as_np(qkv[:, 2304:]), exact=0.999, rel=2e-4)


@THIN
def test_thin_gelu_mul_matches_mlx(ctx, rows, tile):
    m, k, n = 10, 1024, 4096
    x, w = bf16_bits((m, k)), bf16_bits((2 * n, k), k ** -0.5)
    gu = mlx_bf16(x) @ mlx_bf16(w).T
    want = as_np(nn.gelu_approx(gu[:, :n]) * gu[:, n:])
    a, b, d = ctx.array(padded(x, rows)), ctx.array(ops.interleave_gate_up(w[:n], w[n:])), ctx.alloc(rows * n * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, rows, 2 * n, k, epilogue=ops.EPI_GELU_MUL, tile=tile)
    run(prog)
    assert_close(read(d, (m, n)), want, exact=0.999, rel=2e-4)


# ----------------------------------------------------------------------------------------------- norms
def test_rms_affine_matches_mlx_kernel(ctx):
    from openpi_mac.mlx_pi.metal import residual_adarms, rms_affine

    rows, width = 10, 1024
    x, br = bf16_bits((rows, width)), bf16_bits((rows, width))
    prev = RNG.standard_normal(3 * width).astype(np.float32) * 0.3
    mod = RNG.standard_normal(3 * width).astype(np.float32) * 0.3
    X, B = mlx_bf16(x)[None], mlx_bf16(br)[None]
    want_plain = as_np(rms_affine(X, mx.array(mod[:width]), 1e-6, adaptive=False))[0]
    state, normed = residual_adarms(X, B, mx.array(prev[None]), mx.array(mod[None]), 1e-6)
    xb, bb = ctx.array(x), ctx.array(br)
    pb, mb = ctx.array(prev), ctx.array(mod)
    out, st, out2 = ctx.alloc(rows * width * 2), ctx.alloc(rows * width * 2), ctx.alloc(rows * width * 2)
    prog = ctx.program()
    ops.rms_affine(ctx, prog, xb, mb, out, rows, width, adaptive=False)
    ops.rms_affine(ctx, prog, xb, mb, out2, rows, width, adaptive=True, branch=bb, previous=pb, state=st)
    run(prog)
    assert_close(read(out, (rows, width)), want_plain)
    assert_close(read(st, (rows, width)), as_np(state)[0])
    assert_close(read(out2, (rows, width)), as_np(normed)[0])


def test_layer_norm_matches_mlx(ctx):
    rows, width = 512, 1152
    x, w, b = bf16_bits((rows, width)), bf16_bits(width), bf16_bits(width)
    want = as_np(mx.fast.layer_norm(mlx_bf16(x), mlx_bf16(w), mlx_bf16(b), 1e-6))
    out = ctx.alloc(rows * width * 2)
    prog = ctx.program()
    ops.layer_norm(ctx, prog, ctx.array(x), ctx.array(w), ctx.array(b), out, rows, width)
    run(prog)
    assert_close(read(out, (rows, width)), want)


# ----------------------------------------------------------------------------------------------- attention
@pytest.mark.parametrize("tokens,keys", [(10, 534), (10, 524), (10, 37), (50, 866)])
def test_expert_attention_is_as_accurate_as_mlx(ctx, tokens, keys):
    """The expert's two-phase attention merges its key blocks in another order than MLX's split kernel, so it is
    held to an float64 reference: no further from it than MLX, up to 2%."""
    heads, hd = 8, 256
    q, k, v = bf16_bits((tokens, heads * hd)), bf16_bits((keys, hd)), bf16_bits((keys, hd))
    Q, K, V = mlx_bf16(q).reshape(1, tokens * heads, 1, hd), mlx_bf16(k)[None, None], mlx_bf16(v)[None, None]
    mlx = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).reshape(tokens, heads * hd))
    q64, k64, v64 = (as_np(mlx_bf16(x)).astype(np.float64) for x in (q.reshape(-1, hd), k, v))
    scores = q64 @ k64.T * hd ** -0.5
    weights = np.exp(scores - scores.max(1, keepdims=True))
    exact = (weights / weights.sum(1, keepdims=True) @ v64).reshape(tokens, heads * hd)
    rows = -(-tokens * heads // 16) * 16
    o = ctx.alloc(rows * hd * 2)
    prog = ctx.program(concurrent=True)
    ops.attention_scores(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o,
                         ctx.alloc(rows * -(-keys // 32) * 32 * 4), rows=tokens * heads, k_len=keys, head_dim=hd,
                         scale=hd ** -0.5)
    run(prog)
    got = read(o, (tokens, heads * hd))

    def rel(x):
        return np.sqrt(np.mean((x - exact) ** 2) / np.mean(exact ** 2))

    print(f"engine vs exact {rel(got):.3e}, MLX vs exact {rel(mlx):.3e}")
    assert rel(got) <= 1.02 * rel(mlx)


@pytest.mark.parametrize("tiling", [(64, 32, 4, 2), (16, 32, 1, 2)])
def test_prefix_attention_matches_mlx(ctx, tiling):
    """MLX runs maskless head-dim-256 prefill attention unfused (bf16 scores, softmax, matmul); the engine
    uses the fused NAX kernel, which keeps scores in fp32. It must be at least as close to an fp32
    reference as MLX is, and within bf16 noise of MLX."""
    tokens, heads, hd = 524, 8, 256
    q, k, v = bf16_bits((tokens, heads * hd)), bf16_bits((tokens, hd)), bf16_bits((tokens, hd))
    Q = mlx_bf16(q).reshape(1, tokens, heads, hd).transpose(0, 2, 1, 3)
    K, V = mlx_bf16(k)[None, None], mlx_bf16(v)[None, None]
    want = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).transpose(0, 2, 1, 3))
    want = want.reshape(tokens, heads * hd)
    exact = as_np(mx.fast.scaled_dot_product_attention(*(t.astype(mx.float32) for t in (Q, K, V)), scale=hd ** -0.5)
                  .transpose(0, 2, 1, 3)).reshape(tokens, heads * hd)
    o = ctx.alloc(tokens * heads * hd * 2)
    prog = ctx.program()
    ops.attention(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o, heads=heads, kv_heads=1, q_len=tokens,
                  k_len=tokens, head_dim=hd, scale=hd ** -0.5, q_strides=(0, hd, heads * hd), k_strides=(0, 0, hd),
                  v_strides=(0, 0, hd), o_strides=(0, hd, heads * hd), tiling=tiling)
    run(prog)
    got = read(o, (tokens, heads * hd))

    def rel(a, b):
        return np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2))

    print(f"engine vs fp32 {rel(got, exact):.2e}, MLX vs fp32 {rel(want, exact):.2e}, engine vs MLX {rel(got, want):.2e}")
    assert rel(got, exact) <= rel(want, exact)
    assert_close(got, want, exact=0.0, rel=1e-2)


def test_vision_attention_matches_mlx(ctx):
    images, tokens, heads, hd, pad = 2, 256, 16, 72, 96
    # SigLIP pads 72-wide heads to 96 for the fused kernel; the engine stores q, k, v padded.
    q, k, v = (bf16_bits((images, tokens, heads, hd)) for _ in range(3))
    padded = [np.zeros((images, tokens, heads, pad), np.uint16) for _ in range(3)]
    for p_, t in zip(padded, (q, k, v)):
        p_[..., :hd] = t
    Q, K, V = (mlx_bf16(p_).transpose(0, 2, 1, 3) for p_ in padded)
    want = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).transpose(0, 2, 1, 3))
    qb, kb, vb = (ctx.array(p_) for p_ in padded)
    o = ctx.alloc(images * tokens * heads * hd * 2)
    prog = ctx.program()
    strides = (tokens * heads * pad, pad, heads * pad)
    ops.attention(ctx, prog, qb, kb, vb, o, heads=heads, kv_heads=heads, q_len=tokens, k_len=tokens, head_dim=pad,
                  scale=hd ** -0.5, q_strides=strides, k_strides=strides, v_strides=strides,
                  o_strides=(tokens * heads * hd, hd, heads * hd), batch=images, output_dims=hd)
    run(prog)
    assert_close(read(o, (images, tokens, heads, hd)), want[..., :hd])


# ----------------------------------------------------------------------------------------------- action heads
_TF32_REFERENCE = """
import sys
import numpy as np
import mlx.core as mx

z = np.load(sys.argv[1])
x, w, b = (mx.array(z[k]) for k in ("x", "w", "b"))
v = mx.addmm(b, x, w.T)
out = v.astype(mx.bfloat16).astype(mx.float32) if "dt" not in z else mx.array(z["prev"]) + float(z["dt"]) * v
np.save(sys.argv[2], np.array(out))
"""


def mlx_tf32(**arrays) -> np.ndarray:
    """MLX's result with TF32 enabled, as the policy runs it (conftest turns TF32 off for this process)."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs, output = Path(tmp) / "in.npz", Path(tmp) / "out.npy"
        np.savez(inputs, **arrays)
        env = {**os.environ, "MLX_ENABLE_TF32": "1"}
        subprocess.run([sys.executable, "-c", _TF32_REFERENCE, str(inputs), str(output)], env=env, check=True)
        return np.load(output)


def test_action_in_matches_mlx_tf32(ctx):
    m, k, n = 10, 32, 1024
    x = RNG.standard_normal((m, k)).astype(np.float32)
    w = (RNG.standard_normal((n, k)) * 0.2).astype(np.float32)
    b = RNG.standard_normal(n).astype(np.float32)
    want = mlx_tf32(x=x, w=w, b=b)
    out = ctx.alloc(m * n * 2)
    prog = ctx.program()
    ops.linear_f32_bias(ctx, prog, ctx.array(x), ctx.array(w), ctx.array(b), out, m, n, k)
    run(prog)
    assert_close(read(out, (m, n)), want)


def test_action_out_euler_matches_mlx_tf32(ctx):
    m, k, n, dt = 10, 1024, 32, -0.1
    h = from_bf16(bf16_bits((m, k)))
    w = (RNG.standard_normal((n, k)) * 0.03).astype(np.float32)
    b = RNG.standard_normal(n).astype(np.float32)
    x = RNG.standard_normal((m, n)).astype(np.float32)
    want = mlx_tf32(x=h, w=w, b=b, prev=x, dt=np.float32(dt))
    xb = ctx.array(x)
    prog = ctx.program()
    ops.linear_f32_euler(ctx, prog, ctx.array(h), ctx.array(w), ctx.array(b), xb, ctx.alloc(4 * m * n * 4), m, n,
                         k, dt)
    run(prog)
    assert_close(xb.view(np.float32, (m, n)), want)


def test_rope_matches_mlx(ctx):
    rows, heads, hd = 524, 8, 256
    x = bf16_bits((rows, heads * hd), 3.0)
    X = mlx_bf16(x).reshape(1, rows, heads, hd).transpose(0, 2, 1, 3)
    want = as_np(mx.fast.rope(X, hd, traditional=False, base=1e4, scale=1.0, offset=0).transpose(0, 2, 1, 3))
    buf = ctx.array(x)
    prog = ctx.program()
    ops.rope(ctx, prog, buf, rows, heads, hd)
    run(prog)
    assert_close(read(buf, (rows, heads * hd)), want.reshape(rows, heads * hd))


# ----------------------------------------------------------------------------------------------- vision
def _addmm(x, w, b):
    return mx.addmm(mlx_bf16(b), mlx_bf16(x), mlx_bf16(w).T)


def test_bias_gelu_and_splitk_bias_residual_match_mlx(ctx):
    m, wd, mlp = 512, 1152, 4304
    x, h = bf16_bits((m, wd)), bf16_bits((m, wd))
    w1, b1 = bf16_bits((mlp, wd), wd ** -0.5), bf16_bits(mlp)
    w2, b2 = bf16_bits((wd, mlp), mlp ** -0.5), bf16_bits(wd)
    act = nn.gelu_approx(_addmm(h, w1, b1))
    want_act = as_np(act)
    want = as_np(mlx_bf16(x) + mx.addmm(mlx_bf16(b2), act, mlx_bf16(w2).T))
    hb, ab, xb = ctx.array(h), ctx.alloc(m * mlp * 2), ctx.array(x)
    prog = ctx.program(concurrent=True)
    ops.matmul(ctx, prog, hb, ctx.array(w1), ab, m, mlp, wd, transpose_b=True, epilogue=ops.EPI_BIAS_GELU,
               bias=ctx.array(b1))
    prog.barrier()
    ops.matmul(ctx, prog, ab, ctx.array(w2), xb, m, wd, mlp, transpose_b=True, scratch=ctx.alloc(2 * m * wd * 4),
               epilogue=ops.EPI_BIAS_RESIDUAL, c=xb, bias=ctx.array(b2))
    run(prog)
    assert_close(read(ab, (m, mlp)), want_act)
    assert_close(read(xb, (m, wd)), want)


def test_qkv_heads_epilogue_matches_mlx(ctx):
    m, wd, heads, hd, pad = 512, 1152, 16, 72, 96
    h, w, b = bf16_bits((m, wd)), bf16_bits((3 * wd, wd), wd ** -0.5), bf16_bits(3 * wd)
    want = as_np(_addmm(h, w, b)).reshape(m, 3, heads, hd).transpose(1, 0, 2, 3)
    out = ctx.alloc(3 * m * heads * pad * 2)
    prog = ctx.program()
    ops.matmul(ctx, prog, ctx.array(h), ctx.array(w), out, m, 3 * wd, wd, transpose_b=True,
               epilogue=ops.EPI_BIAS_HEADS, bias=ctx.array(b), heads=(hd, pad))
    run(prog)
    got = read(out, (3, m, heads, pad))
    assert_close(got[..., :hd], want)
    assert not got[..., hd:].any()


@pytest.mark.parametrize("key", list(ops.TUNED_TILES), ids=lambda key: f"{key[0]}x{key[1]}")
def test_tuned_tiles_match_mlx(ctx, key):
    n, k, transpose_b = key
    m = 512 if transpose_b else 524
    x, w = bf16_bits((m, k)), bf16_bits((n, k) if transpose_b else (k, n), k ** -0.5)
    W = mlx_bf16(w)
    want = as_np(mlx_bf16(x) @ (W.T if transpose_b else W))
    d = ctx.alloc(m * n * 2)
    prog = ctx.program(concurrent=True)
    ops.matmul(ctx, prog, ctx.array(x), ctx.array(w), d, m, n, k, transpose_b=transpose_b,
               scratch=ctx.alloc(8 * m * n * 4))
    run(prog)
    assert_close(read(d, (m, n)), want)


def test_tuned_gate_up_gelu_matches_mlx(ctx):
    m, k, n = 524, 2048, 16384
    x, g, u = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5), bf16_bits((n, k), k ** -0.5)
    X = mlx_bf16(x)
    want = as_np(nn.gelu_approx(X @ mlx_bf16(g).T) * (X @ mlx_bf16(u).T))
    d = ctx.alloc(m * n * 2)
    b = ctx.array(np.ascontiguousarray(ops.interleave_gate_up(g, u).T))
    prog = ctx.program()
    ops.matmul(ctx, prog, ctx.array(x), b, d, m, 2 * n, k, transpose_b=False, epilogue=ops.EPI_GELU_MUL)
    run(prog)
    assert_close(read(d, (m, n)), want)


def test_projector_bias_matches_mlx(ctx):
    m, k, n = 512, 1152, 2048
    x, w, b = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5), bf16_bits(n)
    want = as_np(_addmm(x, w, b))
    d = ctx.alloc(m * n * 2)
    prog = ctx.program()
    ops.matmul(ctx, prog, ctx.array(x), ctx.array(w), d, m, n, k, transpose_b=True, epilogue=ops.EPI_BIAS,
               bias=ctx.array(b))
    run(prog)
    assert_close(read(d, (m, n)), want)


def test_patch_embed_is_close_to_mlx(ctx):
    """A float32 convolution summed in another order than MLX's, so close but not bit for bit."""
    images, size, patch, width = 2, 224, 14, 1152
    patches = (size // patch) ** 2
    pixels = (RNG.random((images, size, size, 3)) * 2 - 1).astype(np.float32)
    w = (RNG.standard_normal((width, patch, patch, 3)) / patch).astype(np.float32)
    bias, pos = RNG.standard_normal(width).astype(np.float32), RNG.standard_normal((patches, width)).astype(np.float32)
    conv = mx.conv2d(mx.array(pixels), mx.array(w), stride=patch).reshape(images, patches, width)
    want = as_np((conv + mx.array(bias) + mx.array(pos)).astype(mx.bfloat16))
    out = ctx.alloc(images * patches * width * 2)
    prog = ctx.program()
    ops.patch_embed(ctx, prog, ctx.array(pixels), ctx.array(np.ascontiguousarray(w.reshape(width, -1).T)),
                    ctx.array(bias), ctx.array(pos), out, images=images, width=width)
    run(prog)
    assert_close(read(out, (images, patches, width)), want, exact=0.9, rel=2e-3)


def test_context_accounts_memory(ctx):
    uploaded, working, device = ctx.uploaded_bytes, ctx.working_bytes, ctx.device_allocated()
    ctx.array(np.zeros(1 << 20, dtype=np.uint8))
    ctx.alloc(3 << 20)
    assert ctx.uploaded_bytes - uploaded == 1 << 20
    assert ctx.working_bytes - working == 3 << 20
    assert ctx.device_allocated() - device >= 4 << 20


# ----------------------------------------------------------------------------------------------- engine shortcuts
def test_gelu_table_matches_the_kernels_formula_and_mlx(ctx):
    """Every finite bf16 input: the table must hold MLX's bf16 gelu_approx."""
    table = ctx.gelu_table().view(np.uint16, (65536,)).copy()
    bits = np.arange(65536, dtype=np.uint16)
    finite = (bits & 0x7F80) != 0x7F80
    want = as_np(nn.gelu_approx(mlx_bf16(bits)))
    assert np.array_equal(as_np(mlx_bf16(table))[finite], want[finite])


@pytest.mark.parametrize("m", [524, 512, 560, 513])
@pytest.mark.parametrize("group", [1, 3, 9])
def test_tile_groups_and_short_tails_match_mlx(ctx, m, group):
    """Last tiles of 1, 12, 16 and more rows, launched in groups of any size, with and without split-K."""
    n, k = 2048, 2048
    a, b = bf16_bits((m, k)), bf16_bits((k, n), 0.02)
    want = as_np(mlx_bf16(a) @ mlx_bf16(b))
    d = ctx.alloc(m * n * 2)
    prog = ctx.program()
    ops.gemm(ctx, prog, ctx.array(a), ctx.array(b), d, m, n, k, transpose_b=False,
             tile=ops.GemmTile(64, 64, 256, 2, 2, group=group))
    run(prog)
    assert_close(read(d, (m, n)), want)
    k = 16384
    a, b, c = bf16_bits((m, k)), bf16_bits((k, n), 0.02), bf16_bits((m, n))
    want = as_np(mlx_bf16(c) + mlx_bf16(a) @ mlx_bf16(b))
    tile, partition = ops.splitk_plan(m, n, k)
    cb = ctx.array(c)
    prog = ctx.program()
    ops.gemm_splitk(ctx, prog, ctx.array(a), ctx.array(b), cb, ctx.alloc(-(-k // partition) * m * n * 4), m, n, k,
                    transpose_b=False, partition=partition, epilogue=ops.EPI_RESIDUAL, c=cb,
                    tile=ops.GemmTile(64, 64, 256, 2, 2, group=group))
    run(prog)
    assert_close(read(cb, (m, n)), want)


@pytest.mark.parametrize("m", [524, 530])
def test_prefix_qkv_matches_separate_projections(ctx, m):
    """One q | k | v GEMM with the RoPE epilogue against the three projections and rope kernels MLX would run."""
    wd, hd, heads = 2048, 256, 8
    h = ctx.array(bf16_bits((m, wd)))
    q, k, v = (bf16_bits((wd, n), 0.02) for n in (heads * hd, hd, hd))
    scratch = ctx.alloc(4 * m * heads * hd * 4)
    separate = [ctx.alloc(m * n * 2) for n in (heads * hd, hd, hd)]
    fused = [ctx.alloc(m * n * 2) for n in (heads * hd, hd, hd)]
    prog = ctx.program()
    for weight, out, n in zip((q, k, v), separate, (heads * hd, hd, hd), strict=True):
        ops.matmul(ctx, prog, h, ctx.array(weight), out, m, n, wd, transpose_b=False, scratch=scratch)
    ops.rope(ctx, prog, separate[0], m, heads, hd)
    ops.rope(ctx, prog, separate[1], m, 1, hd)
    packed = ctx.array(np.ascontiguousarray(ops.pack_qkv(q.T, k.T, v.T, hd).T))
    ops.gemm(ctx, prog, h, packed, fused[0], m, (heads + 2) * hd, wd, transpose_b=False, epilogue=ops.EPI_PREFIX_QKV,
             heads=(hd, hd), ldd=heads * hd, caches=(fused[1], fused[2]), tile=ops.PREFIX_QKV_TILE)
    run(prog)
    for a, b, n in zip(fused, separate, (heads * hd, hd, hd), strict=True):
        assert np.array_equal(a.view(np.uint16, (m, n)), b.view(np.uint16, (m, n)))
