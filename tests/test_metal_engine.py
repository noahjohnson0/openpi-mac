"""Metal engine kernels against the MLX operations they replace.

Needs an M5-class GPU (tensor units) and a build from native/metal_engine/build.sh. BF16 kernels that use
MLX's loops and rounding sequence must match bit for bit; the tolerance in `assert_close` covers the
documented exceptions (thin GEMM partial sums, 1 bf16 ulp on rare elements).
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
@pytest.mark.parametrize("n,k", [(2560, 1024), (1024, 2048), (1024, 4096), (8192, 1024)])
def test_thin_gemm_matches_mlx(ctx, n, k):
    m = 10
    x, w = bf16_bits((m, k)), bf16_bits((n, k), k ** -0.5)
    want = as_np(mlx_bf16(x) @ mlx_bf16(w).T)
    a, b, d = ctx.array(x), ctx.array(w), ctx.alloc(m * n * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, m, n, k)
    run(prog)
    # Rare 1-ulp differences in the partial-sum order: see the module docstring.
    assert_close(read(d, (m, n)), want, exact=0.999, rel=2e-4)


def test_thin_qkv_rope_cache_matches_mlx(ctx):
    m, k, p, hd = 10, 1024, 524, 256
    x, w = bf16_bits((m, k)), bf16_bits((2560, k), k ** -0.5)
    qkv = mlx_bf16(x) @ mlx_bf16(w).T
    q = mx.fast.rope(qkv[:, :2048].reshape(1, m, 8, hd).transpose(0, 2, 1, 3), hd, traditional=False, base=1e4,
                     scale=1.0, offset=p)
    kk = mx.fast.rope(qkv[:, 2048:2304].reshape(1, m, 1, hd).transpose(0, 2, 1, 3), hd, traditional=False,
                      base=1e4, scale=1.0, offset=p)
    a = ctx.array(x)
    b = ctx.array(ops.pack_qkv(w[:2048], w[2048:2304], w[2304:], hd))
    d, kc, vc = ctx.alloc(m * 2048 * 2), ctx.alloc((p + m) * hd * 2), ctx.alloc((p + m) * hd * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, m, 2560, k, epilogue=ops.EPI_QKV_ROPE, k_cache=kc, v_cache=vc, q_cols=2048,
                  kv_cols=256, position=p)
    run(prog)
    assert_close(read(d, (m, 2048)), as_np(q.transpose(0, 2, 1, 3).reshape(m, 2048)), exact=0.999, rel=2e-4)
    assert_close(read(kc, (p + m, hd))[p:], as_np(kk.reshape(m, hd)), exact=0.999, rel=2e-4)
    assert_close(read(vc, (p + m, hd))[p:], as_np(qkv[:, 2304:]), exact=0.999, rel=2e-4)


def test_thin_gelu_mul_matches_mlx(ctx):
    m, k, n = 10, 1024, 4096
    x, w = bf16_bits((m, k)), bf16_bits((2 * n, k), k ** -0.5)
    gu = mlx_bf16(x) @ mlx_bf16(w).T
    want = as_np(nn.gelu_approx(gu[:, :n]) * gu[:, n:])
    a, b, d = ctx.array(x), ctx.array(ops.interleave_gate_up(w[:n], w[n:])), ctx.alloc(m * n * 2)
    prog = ctx.program()
    ops.gemm_thin(ctx, prog, a, b, d, m, 2 * n, k, epilogue=ops.EPI_GELU_MUL)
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
def test_split_attention_matches_mlx(ctx):
    tokens, heads, hd, keys = 10, 8, 256, 534
    q, k, v = bf16_bits((tokens, heads * hd)), bf16_bits((keys, hd)), bf16_bits((keys, hd))
    Q = mlx_bf16(q).reshape(1, tokens * heads, 1, hd)
    K, V = mlx_bf16(k)[None, None], mlx_bf16(v)[None, None]
    want = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).reshape(tokens, heads * hd))
    o = ctx.alloc(tokens * heads * hd * 2)
    scratch = ctx.alloc(tokens * heads * 64 * (hd + 2) * 4)
    prog = ctx.program(concurrent=True)
    ops.attention_split(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o, scratch, rows=tokens * heads,
                        k_len=keys, head_dim=hd, scale=hd ** -0.5)
    run(prog)
    assert_close(read(o, (tokens, heads * hd)), want)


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


def test_prefix_attention_unfused_is_mlx_exact(ctx):
    tokens, heads, hd = 524, 8, 256
    q, k, v = bf16_bits((tokens, heads * hd)), bf16_bits((tokens, hd)), bf16_bits((tokens, hd))
    Q = mlx_bf16(q).reshape(1, tokens, heads, hd).transpose(0, 2, 1, 3)
    K, V = mlx_bf16(k)[None, None], mlx_bf16(v)[None, None]
    want = as_np(mx.fast.scaled_dot_product_attention(Q, K, V, scale=hd ** -0.5).transpose(0, 2, 1, 3))
    o = ctx.alloc(tokens * heads * hd * 2)
    prog = ctx.program()
    ops.attention_unfused(ctx, prog, ctx.array(q), ctx.array(k), ctx.array(v), o, ctx.alloc(heads * tokens ** 2 * 2),
                          heads=heads, tokens=tokens, head_dim=hd, scale=hd ** -0.5)
    run(prog)
    assert_close(read(o, (tokens, heads * hd)), want.reshape(tokens, heads * hd))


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
    o = ctx.alloc(images * tokens * heads * pad * 2)
    prog = ctx.program()
    for i in range(images):
        off = i * tokens * heads * pad * 2
        ops.attention(ctx, prog, (qb, off), (kb, off), (vb, off), (o, off), heads=heads, kv_heads=heads,
                      q_len=tokens, k_len=tokens, head_dim=pad, scale=hd ** -0.5, q_strides=(0, pad, heads * pad),
                      k_strides=(0, pad, heads * pad), v_strides=(0, pad, heads * pad),
                      o_strides=(0, pad, heads * pad))
    run(prog)
    got = read(o, (images, tokens, heads, pad))
    assert_close(got[..., :hd], want[..., :hd])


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


# ------------------------------------------------------------------------------------------- INT8 prefix
def _int8_linear(n, k, block=None, rows=524):
    from openpi_mac.mlx_pi.prefill_quant import _Int8Linear

    linear = nn.Linear(k, n, bias=False)
    linear.weight = mlx_bf16(bf16_bits((n, k), k ** -0.5))
    maxima = mx.array(np.abs(RNG.standard_normal(k) * 4).astype(np.float32))
    q8 = _Int8Linear(linear, maxima, 0.5, block)
    x = bf16_bits((rows, k), 2.0)
    want = as_np(q8(mlx_bf16(x)))
    return q8, x, want


@pytest.mark.parametrize("n,k", [(2048, 2048), (256, 2048), (16384, 2048)])
def test_int8_projection_matches_mlx(ctx, n, k):
    q8, x, want = _int8_linear(n, k)
    rows, padded = x.shape[0], q8.weight.shape[1]
    codes, scales = ctx.alloc(rows * padded), ctx.alloc(rows * 4)
    out = ctx.alloc(rows * n * 2)
    prog = ctx.program()
    ops.quantize_rows(ctx, prog, ctx.array(x), codes, scales, rows, k, inverse=ctx.array(np.array(q8.inverse)),
                      padded=padded)
    ops.int8_matmul(ctx, prog, codes, ctx.array(np.array(q8.weight)), scales, ctx.array(np.array(q8.scales)), out,
                    rows, n, padded)
    run(prog)
    assert_close(read(out, (rows, n)), want)


def test_grouped_int8_residual_matches_mlx(ctx):
    n, k, rows = 2048, 16384, 524
    q8, x, y = _int8_linear(n, k, block=4096, rows=rows)
    res = bf16_bits((rows, n))
    want = as_np(mlx_bf16(res) + mx.array(y).astype(mx.bfloat16))
    groups = k // 4096
    codes, scales = ctx.alloc(rows * k), ctx.alloc(rows * groups * 4)
    xb = ctx.array(res)
    prog = ctx.program()
    ops.quantize_rows(ctx, prog, ctx.array(x), codes, scales, rows * groups, 4096,
                      inverse=ctx.array(np.array(q8.inverse)), groups=groups)
    ops.grouped_int8(ctx, prog, codes, ctx.array(np.array(q8.weight)), scales, ctx.array(np.array(q8.scales)), xb,
                     rows, n, k, epilogue=ops.I8_RESIDUAL, c=xb)
    run(prog)
    assert_close(read(xb, (rows, n)), want)


def test_gelu_mul_matches_compiled_mlx(ctx):
    count = 524 * 1024
    g, u = bf16_bits(count, 2.0), bf16_bits(count, 2.0)
    want = as_np(mx.compile(lambda a, b: nn.gelu_approx(a) * b)(mlx_bf16(g), mlx_bf16(u)))
    out = ctx.alloc(count * 2)
    prog = ctx.program()
    ops.gelu_mul(ctx, prog, ctx.array(g), ctx.array(u), out, count)
    run(prog)
    assert_close(read(out, (count,)), want)


def test_int8_gate_up_matches_mlx(ctx):
    k, n, rows = 2048, 4096, 524
    from openpi_mac.mlx_pi.prefill_quant import _Int8Linear

    x = bf16_bits((rows, k), 2.0)
    maxima = mx.array(np.abs(RNG.standard_normal(k) * 4).astype(np.float32))
    projections = []
    for _ in range(2):
        linear = nn.Linear(k, n, bias=False)
        linear.weight = mlx_bf16(bf16_bits((n, k), k ** -0.5))
        projections.append(_Int8Linear(linear, maxima, 0.5))
    gate, up = projections
    X = mlx_bf16(x)
    want = as_np(mx.compile(lambda a: nn.gelu_approx(gate(a)) * up(a))(X))
    bufs = []
    prog = ctx.program()
    for q8 in projections:
        codes, scales = ctx.alloc(rows * k), ctx.alloc(rows * 4)
        ops.quantize_rows(ctx, prog, ctx.array(x), codes, scales, rows, k, inverse=ctx.array(np.array(q8.inverse)))
        bufs.append((codes, scales, ctx.array(np.array(q8.weight)), ctx.array(np.array(q8.scales))))
    out = ctx.alloc(rows * n * 2)
    (gc, gs, gw, gws), (uc, us, uw, uws) = bufs
    ops.int8_gate_up(ctx, prog, gc, uc, gw, uw, gs, us, gws, uws, out, rows, n, k)
    run(prog)
    assert_close(read(out, (rows, n)), want)


def test_shared_input_quantization_matches_separate(ctx):
    rows, k = 524, 2048
    x = ctx.array(bf16_bits((rows, k), 2.0))
    inverses = [ctx.array((1.0 / np.abs(RNG.standard_normal(k) + 2)).astype(np.float32)) for _ in range(3)]
    separate = [(ctx.alloc(rows * k), ctx.alloc(rows * 4)) for _ in range(3)]
    shared = [(ctx.alloc(rows * k), ctx.alloc(rows * 4)) for _ in range(3)]
    prog = ctx.program()
    for inverse, (codes, scales) in zip(inverses, separate, strict=True):
        ops.quantize_rows(ctx, prog, x, codes, scales, rows, k, inverse=inverse)
    ops.quantize_rows_multi(ctx, prog, x, [(inv, c, s) for inv, (c, s) in zip(inverses, shared, strict=True)], rows, k)
    run(prog)
    for (c1, s1), (c2, s2) in zip(separate, shared, strict=True):
        assert np.array_equal(c1.view(np.int8, (rows, k)), c2.view(np.int8, (rows, k)))
        assert np.array_equal(s1.view(np.float32, (rows,)), s2.view(np.float32, (rows,)))
