"""Decompose a π0.5 MLX policy call into stages and operator classes, against the GPU's measured peaks.

Run under the GPU lock from the repository root on an idle machine. Every probe is a compiled MLX graph
evaluated on its own, five warmups and thirty timed calls, reporting the median. Probes replay the real
weights of every layer in order, so the weights stream from memory as they do in a policy call, and chain
each layer's result into the next where the shapes allow, so independent dispatches cannot overlap.

  python bench/profile_ops.py --cams 2 --horizon 10 --no-discrete-state-input --out .scratch/profile.jsonl

The records list, per probe: median ms, per-layer µs, FLOPs and bytes moved, and the achieved rate as a
fraction of the measured peaks (a large bf16 GEMM for compute, a streaming read for bandwidth).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from openpi_mac.inference_options import add_mlx_args, parse_mlx_args, policy_from_options  # noqa: E402
from openpi_mac.mlx_pi.convert import load_pretrained  # noqa: E402
from openpi_mac.mlx_pi.gemma import split_kv_attention  # noqa: E402
from openpi_mac.mlx_pi.layers import apply_rope  # noqa: E402
from openpi_mac.mlx_pi.metal import residual_adarms  # noqa: E402
from openpi_mac.mlx_pi.metal import rms_affine  # noqa: E402
from openpi_mac.mlx_pi.runtime import to_model_pixels  # noqa: E402
from openpi_mac.sample import PROMPT  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402
from run import MLX_CKPT  # noqa: E402

RECORDS: list[dict] = []
PEAK = {"tflops": None, "gbps": None}


def timed(fn, *args, warmup=5, iters=30, compile_graph=True):
    graph = mx.compile(fn) if compile_graph else fn
    mx.eval(*args)

    def call():
        out = graph(*args)
        mx.eval(out)

    stats = harness.time_it(call, warmup=warmup, iters=iters)
    return stats["median_ms"], stats


def report(stage, probe, ms, *, layers=1, flops=0.0, nbytes=0.0, kernels=None, **fields):
    rec = {"stage": stage, "probe": probe, "median_ms": round(ms, 4), "layers": layers,
           "per_layer_us": round(1e3 * ms / layers, 2), "gflop": round(flops / 1e9, 3),
           "mbytes": round(nbytes / 1e6, 3), **fields}
    if flops:
        rec["tflops"] = round(flops / ms / 1e9, 2)
        if PEAK["tflops"]:
            rec["frac_peak_flops"] = round(rec["tflops"] / PEAK["tflops"], 3)
    if nbytes:
        rec["gbps"] = round(nbytes / ms / 1e6, 1)
        if PEAK["gbps"]:
            rec["frac_peak_bw"] = round(rec["gbps"] / PEAK["gbps"], 3)
    if kernels is not None:
        rec["kernels"] = kernels
    RECORDS.append(rec)
    print(json.dumps(rec), flush=True)
    return rec


def weight_bytes(module) -> int:
    if isinstance(module, (list, tuple)):
        return sum(weight_bytes(m) for m in module)
    return sum(v.nbytes for _, v in nn.utils.tree_flatten(module.parameters()))


# ----------------------------------------------------------------------------------------------- peaks
def peaks():
    mx.random.seed(0)
    # Streaming read: reduce a 2 GiB buffer. Copy: read and write 1 GiB.
    big = mx.random.normal((2**30 // 2,)).astype(mx.bfloat16).reshape(-1, 4096)
    big = mx.concatenate([big, big])
    mx.eval(big)
    ms, _ = timed(lambda a: mx.sum(a, axis=-1, keepdims=False), big)
    read = report("peak", "read_sum_2GiB", ms, nbytes=big.nbytes)
    half = big[: big.shape[0] // 2]
    mx.eval(half)
    ms, _ = timed(lambda a: a * mx.array(1.0, mx.bfloat16), half)
    copy = report("peak", "copy_1GiB", ms, nbytes=2 * half.nbytes)
    PEAK["gbps"] = max(read["gbps"], copy["gbps"])
    del big, half
    best = 0.0
    for m, k, n in ((4096, 4096, 4096), (8192, 8192, 8192), (524, 2048, 16384)):
        x = mx.random.normal((m, k)).astype(mx.bfloat16)
        ws = [mx.random.normal((k, n)).astype(mx.bfloat16) * 0.02 for _ in range(4)]
        ms, _ = timed(lambda x, *ws: [x @ w for w in ws], x, *ws)
        rec = report("peak", f"gemm_bf16_{m}x{k}x{n}", ms, layers=4, flops=4 * 2 * m * k * n,
                     nbytes=4 * (k * n * 2))
        best = max(best, rec["tflops"])
    PEAK["tflops"] = best
    # Cost of a dependent dispatch: a chain of tiny elementwise kernels.
    for shape in ((10, 1024), (524, 2048)):
        x = mx.ones(shape, mx.bfloat16)

        def chain(x, n=256):
            # RMS norm is its own primitive, so compilation cannot fuse the chain into one kernel.
            for _ in range(n):
                x = mx.fast.rms_norm(x, None, 1e-6)
            return x

        ms, _ = timed(chain, x)
        report("peak", f"dependent_kernel_chain_{shape[0]}x{shape[1]}", ms, layers=256, kernels=256,
               nbytes=256 * 2 * x.nbytes)
    PEAK["copy_gbps"] = copy["gbps"]
    PEAK["read_gbps"] = read["gbps"]


# ----------------------------------------------------------------------------------------------- stages
def stages(pol, images, state, noise):
    pixels = mx.array(np.stack([to_model_pixels(image) for image in images.values()]))
    tokens, key_mask, length, st = pol._prepare_prompt(len(images), PROMPT, state)
    lang = pol._embed_language(tokens)
    nz = mx.array(noise)
    mx.eval(pixels, lang)
    feats = pol._encode(pixels)
    mx.eval(feats)
    kv = pol._prefill_features(feats, lang, key_mask)
    mx.eval(kv)

    # End-to-end call for reference (CPU uint8 images to CPU actions).
    def e2e():
        pol(images, PROMPT, state, noise)

    stats = harness.time_it(e2e)
    report("policy", "end_to_end", stats["median_ms"])
    split = {}

    def split_call():
        pol(images, PROMPT, state, noise)
        for key, value in pol.last_timing.items():
            split.setdefault(key, []).append(value)

    harness.time_it(split_call)
    for key, values in split.items():
        report("policy", key.removesuffix("_ms"), float(np.median(values[5:])))

    v = pol.model.vision
    vcfg = pol.model.cfg.vision
    n_img = pixels.shape[0] * vcfg.num_patches
    vflops = vision_flops(vcfg, pixels.shape[0], pol.model.cfg.vlm.width)
    ms, _ = timed(pol._encode, pixels)
    report("vision", "full", ms, layers=vcfg.depth, flops=vflops, nbytes=weight_bytes(v),
           kernels=kernel_count(pol._encode, pixels))

    gcfg = pol.model.cfg.vlm
    tokens_total = n_img + lang.shape[1]
    gflops = gemma_prefill_flops(gcfg, tokens_total)
    fn = lambda f, l: pol._prefill_features(f, l, key_mask)  # noqa: E731
    ms, _ = timed(fn, feats, lang)
    report("prefill", "full", ms, layers=gcfg.depth, flops=gflops, nbytes=weight_bytes(pol.model.vlm.layers),
           kernels=kernel_count(fn, feats, lang), tokens=tokens_total)

    ecfg = pol.model.cfg.expert
    horizon = pol.model.cfg.action_horizon
    eb = weight_bytes(pol.model.expert.layers)
    eflops = expert_flops(ecfg, horizon, tokens_total)
    fn = lambda *kv: pol._denoise(list(kv), key_mask, length, st, nz)  # noqa: E731
    ms, _ = timed(fn, *kv)
    report("denoise", "full", ms, layers=ecfg.depth * pol.cfg.num_steps, flops=eflops * pol.cfg.num_steps,
           nbytes=eb * pol.cfg.num_steps, kernels=kernel_count(fn, *kv), steps=pol.cfg.num_steps)
    return pixels, feats, lang, kv, key_mask, length, st, nz


def kernel_count(fn, *args) -> int | None:
    """Count non-view primitives in the compiled graph of fn (MLX DOT export)."""
    try:
        out = fn(*args)
        path = Path(".scratch/_graph.dot")
        path.parent.mkdir(exist_ok=True)
        mx.export_to_dot(str(path), *(out if isinstance(out, (list, tuple)) else [out]))
        text = path.read_text()
        path.unlink()
    except Exception:  # noqa: BLE001
        return None
    views = ("Reshape", "Slice", "Broadcast", "Transpose", "AsStrided", "ExpandDims", "Squeeze", "Unflatten",
             "Flatten", "StopGradient", "Load")
    labels = [line.split('label ="')[-1].split('"')[0] for line in text.splitlines() if "label" in line]
    prims = [lab for lab in labels if lab and lab[0].isupper() and not lab.startswith(views)]
    return len(prims)


def vision_flops(cfg, images, out_width):
    t = cfg.num_patches
    per_layer = 2 * images * t * (4 * cfg.width**2 + 2 * cfg.width * cfg.mlp_dim) + 4 * images * t * t * cfg.width
    return cfg.depth * per_layer + 2 * images * t * cfg.width * out_width + 2 * images * t * 588 * cfg.width


def gemma_prefill_flops(cfg, tokens):
    hq, hk = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    proj = cfg.width * (2 * hq + 2 * hk) + 3 * cfg.width * cfg.mlp_dim
    attn = 4 * tokens * tokens * hq
    last = 2 * tokens * cfg.width * 2 * hk
    return (cfg.depth - 1) * (2 * tokens * proj + attn) + last


def expert_flops(cfg, horizon, prefix):
    hq, hk = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    proj = cfg.width * (2 * hq + 2 * hk) + 3 * cfg.width * cfg.mlp_dim
    return cfg.depth * (2 * horizon * proj + 4 * horizon * (prefix + horizon) * hq)


# ----------------------------------------------------------------------------------------------- vision
def vision_ops(pol, pixels):
    v = pol.model.vision
    cfg = pol.model.cfg.vision
    x = v.embeddings(pixels).astype(pol.model.dtype)
    mx.eval(x)
    b, n, w = x.shape
    m = b * n
    layers = v.layers
    lin_bytes = sum(weight_bytes(l.self_attn) + weight_bytes(l.mlp) for l in layers)
    lin_flops = cfg.depth * 2 * m * (4 * w * w + 2 * w * cfg.mlp_dim)

    def gemms(x):
        outs = []
        for l in layers:
            a = l.self_attn
            q = a.q_proj(x)
            outs += [a.k_proj(x), a.v_proj(x)]
            h = l.mlp.fc1(a.out_proj(q))
            x = l.mlp.fc2(h)
        return [x, *outs]

    ms, _ = timed(gemms, x)
    report("vision", "linears", ms, layers=cfg.depth, flops=lin_flops, nbytes=lin_bytes, m=m)

    heads, hd = cfg.num_heads, cfg.width // cfg.num_heads
    q = x.reshape(b, n, heads, hd).transpose(0, 2, 1, 3)
    ks = [mx.random.normal(q.shape).astype(q.dtype) for _ in range(4)]

    def attention(q, *ks, pad=pol.cfg.siglip_pad_heads):
        for i in range(cfg.depth):
            k = ks[i % len(ks)]
            if pad:
                p = [(0, 0)] * 3 + [(0, 24)]
                q = mx.fast.scaled_dot_product_attention(mx.pad(q, p), mx.pad(k, p), mx.pad(k, p),
                                                         scale=hd**-0.5)[..., :hd]
            else:
                q = mx.fast.scaled_dot_product_attention(q, k, k, scale=hd**-0.5)
        return q

    af = cfg.depth * 4 * b * n * n * cfg.width
    ms, _ = timed(attention, q, *ks)
    report("vision", "attention", ms, layers=cfg.depth, flops=af, padded_heads=pol.cfg.siglip_pad_heads)

    def norms(x):
        for l in layers:
            x = l.layer_norm1(x)
            x = l.layer_norm2(x)
        return x

    ms, _ = timed(norms, x)
    report("vision", "layernorm_x2", ms, layers=cfg.depth, nbytes=cfg.depth * 4 * x.nbytes)
    h = mx.random.normal((b, n, cfg.mlp_dim)).astype(x.dtype)

    def gelu(h):
        for _ in layers:
            h = nn.gelu_approx(h.astype(mx.float32)).astype(h.dtype) if pol.cfg.siglip_gelu_fp32 else nn.gelu_approx(h)
        return h

    ms, _ = timed(gelu, h)
    report("vision", "gelu", ms, layers=cfg.depth, nbytes=cfg.depth * 2 * h.nbytes)

    def residuals(x, y):
        for _ in layers:
            x = x + y
            x = x + y
        return x

    ms, _ = timed(residuals, x, x)
    report("vision", "residual_x2", ms, layers=cfg.depth, nbytes=cfg.depth * 6 * x.nbytes)

    def head(x):
        return v.projector(v.post_layernorm(x))

    ms, _ = timed(head, x)
    report("vision", "post_norm_projector", ms, flops=2 * m * w * pol.model.cfg.vlm.width)

    ms, _ = timed(v.embeddings, pixels)
    report("vision", "patch_embed", ms, flops=2 * m * 588 * w)


# ----------------------------------------------------------------------------------------------- Gemma prefill
def prefill_ops(pol, feats, lang):
    g = pol.model.vlm
    cfg = pol.model.cfg.vlm
    x = mx.concatenate([feats.astype(pol.model.dtype).reshape(1, -1, feats.shape[-1]), lang], axis=1)
    mx.eval(x)
    b, m, w = x.shape
    layers = g.layers
    hq, hk = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim

    def proj(module, name):
        return getattr(module, name)

    def gemms(x):
        outs = []
        for i, l in enumerate(layers):
            a, mlp = l.self_attn, l.mlp
            if "qkv_proj" in a:
                qkv = a.qkv_proj(x)
                q = qkv[..., :hq]
                outs.append(qkv)
            else:
                q = proj(a, "q_proj")(x)
                outs += [proj(a, "k_proj")(x), proj(a, "v_proj")(x)]
            if i == len(layers) - 1:
                break
            o = proj(a, "o_proj")(q)
            if "gate_up_proj" in mlp:
                gu = mlp.gate_up_proj(o)
                gate = gu[..., : cfg.mlp_dim]
                outs.append(gu)
            else:
                gate = mlp.gate_proj(o)
                outs.append(mlp.up_proj(o))
            x = mlp.down_proj(gate)
        return [x, *outs]

    full = (cfg.depth - 1) * 2 * m * (cfg.width * (2 * hq + 2 * hk) + 3 * cfg.width * cfg.mlp_dim)
    flops = full + 2 * m * cfg.width * (hq + 2 * hk)
    ms, _ = timed(gemms, x)
    report("prefill", "linears", ms, layers=cfg.depth, flops=flops, nbytes=weight_bytes(layers), m=m)

    # Individual projection classes, chained through the 18 layers by independent GEMMs on one input.
    names = [("q", "q_proj", cfg.width, hq), ("kv", None, cfg.width, 2 * hk), ("o", "o_proj", hq, cfg.width),
             ("gate_up", None, cfg.width, 2 * cfg.mlp_dim), ("down", "down_proj", cfg.mlp_dim, cfg.width)]
    for label, attr, k_dim, n_dim in names:
        xin = mx.random.normal((b, m, k_dim)).astype(x.dtype)

        def run(z, label=label, attr=attr):
            outs = []
            for l in layers[:-1]:
                a, mlp = l.self_attn, l.mlp
                if label == "kv":
                    outs += [a.k_proj(z), a.v_proj(z)] if "k_proj" in a else [a.qkv_proj(z)]
                elif label == "gate_up":
                    outs += [mlp.gate_proj(z), mlp.up_proj(z)] if "gate_proj" in mlp else [mlp.gate_up_proj(z)]
                elif label == "q" and "q_proj" not in a:
                    outs.append(a.qkv_proj(z))
                else:
                    outs.append(getattr(a if attr in a else mlp, attr)(z))
            return outs

        ms, _ = timed(run, xin)
        n_layers = cfg.depth - 1
        report("prefill", f"linear_{label}", ms, layers=n_layers, flops=n_layers * 2 * m * k_dim * n_dim,
               nbytes=n_layers * k_dim * n_dim * 2, m=m, k=k_dim, n=n_dim)

    q = mx.random.normal((b, cfg.num_heads, m, cfg.head_dim)).astype(x.dtype)
    ks = [mx.random.normal((b, cfg.num_kv_heads, m, cfg.head_dim)).astype(x.dtype) for _ in range(4)]

    def attention(q, *ks):
        for i in range(cfg.depth - 1):
            k = ks[i % len(ks)]
            q = mx.fast.scaled_dot_product_attention(q, k, k, scale=cfg.head_dim**-0.5)
        return q

    ms, _ = timed(attention, q, *ks)
    report("prefill", "attention", ms, layers=cfg.depth - 1, flops=(cfg.depth - 1) * 4 * m * m * hq)

    def rope(q, k):
        for _ in range(cfg.depth - 1):
            q, k = apply_rope(q, 0, cfg.rope_base), apply_rope(k, 0, cfg.rope_base)
        return q, k

    ms, _ = timed(rope, q, ks[0])
    report("prefill", "rope_qk", ms, layers=cfg.depth - 1, nbytes=(cfg.depth - 1) * 2 * (q.nbytes + ks[0].nbytes))

    def norms(x):
        for l in layers:
            x = rms_affine(x, l.input_layernorm.weight, cfg.eps, adaptive=False)
            x = rms_affine(x, l.post_attention_layernorm.weight, cfg.eps, adaptive=False)
        return x

    ms, _ = timed(norms, x)
    report("prefill", "rmsnorm_x2", ms, layers=cfg.depth, nbytes=cfg.depth * 4 * x.nbytes)
    gu = mx.random.normal((b, m, cfg.mlp_dim)).astype(x.dtype)

    def act(g, u):
        for _ in range(cfg.depth - 1):
            g = nn.gelu_approx(g) * u
        return g

    ms, _ = timed(act, gu, gu)
    report("prefill", "gelu_mul", ms, layers=cfg.depth - 1, nbytes=(cfg.depth - 1) * 3 * gu.nbytes)

    def residuals(x, y):
        for _ in range(cfg.depth - 1):
            x = x + y
            x = x + y
        return x

    ms, _ = timed(residuals, x, x)
    report("prefill", "residual_x2", ms, layers=cfg.depth - 1, nbytes=(cfg.depth - 1) * 6 * x.nbytes)


# ----------------------------------------------------------------------------------------------- expert
def expert_ops(pol, kv, length):
    e = pol.model.expert
    cfg = pol.model.cfg.expert
    horizon = pol.model.cfg.action_horizon
    layers = e.layers
    hq, hk = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    mx.random.seed(1)
    x = mx.random.normal((1, horizon, cfg.width)).astype(pol.model.dtype)
    mods = pol._mods[0]

    def gemms(x):
        outs = []
        for l in layers:
            a, mlp = l.self_attn, l.mlp
            qkv = a.qkv_proj(x) if "qkv_proj" in a else a.q_proj(x)
            outs.append(qkv)
            o = a.o_proj(qkv[..., :hq])
            gu = mlp.gate_up_proj(o) if "gate_up_proj" in mlp else mlp.gate_proj(o)
            outs.append(gu)
            x = mlp.down_proj(gu[..., : cfg.mlp_dim])
        return [x, *outs]

    lb = weight_bytes(layers) - sum(weight_bytes(l.input_layernorm) + weight_bytes(l.post_attention_layernorm)
                                     for l in layers)
    lf = cfg.depth * 2 * horizon * (cfg.width * (2 * hq + 2 * hk) + 3 * cfg.width * cfg.mlp_dim)
    ms, _ = timed(gemms, x)
    report("expert_step", "linears_chained", ms, layers=cfg.depth, flops=lf, nbytes=lb, m=horizon)

    # The same projections without dependencies between layers (they may overlap on the GPU).
    def gemms_free(x, h):
        outs = []
        for l in layers:
            a, mlp = l.self_attn, l.mlp
            outs += [a.qkv_proj(x) if "qkv_proj" in a else a.q_proj(x), a.o_proj(h[..., :hq])]
            outs += [mlp.gate_up_proj(x) if "gate_up_proj" in mlp else mlp.gate_proj(x),
                     mlp.down_proj(h4[..., : cfg.mlp_dim])]
        return outs

    h = mx.random.normal((1, horizon, hq)).astype(x.dtype)
    h4 = mx.random.normal((1, horizon, cfg.mlp_dim)).astype(x.dtype)
    ms, _ = timed(gemms_free, x, h)
    report("expert_step", "linears_independent", ms, layers=cfg.depth, flops=lf, nbytes=lb, m=horizon)

    pk = [kv[2 * i] for i in range(cfg.depth)]
    pv = [kv[2 * i + 1] for i in range(cfg.depth)]
    p = pk[0].shape[2]
    q = mx.random.normal((1, cfg.num_heads, horizon, cfg.head_dim)).astype(x.dtype)
    sk = mx.random.normal((1, 1, horizon, cfg.head_dim)).astype(x.dtype)

    def attention(q, sk, *pkv):
        for i in range(cfg.depth):
            k = mx.concatenate([pkv[i], sk], axis=2)
            v = mx.concatenate([pkv[cfg.depth + i], sk], axis=2)
            if pol.cfg.expert_attention == "split-kv":
                o = split_kv_attention(q, k, v, cfg.head_dim**-0.5)
            else:
                qq = q.transpose(0, 2, 1, 3).reshape(1, 1, horizon * cfg.num_heads, cfg.head_dim)
                o = mx.fast.scaled_dot_product_attention(qq, k, v, scale=cfg.head_dim**-0.5).reshape(1, horizon, hq)
            q = o.reshape(1, horizon, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        return q

    kvb = cfg.depth * 2 * (p + horizon) * hk * 2
    ms, _ = timed(attention, q, sk, *pk, *pv)
    report("expert_step", "attention_with_concat", ms, layers=cfg.depth, nbytes=kvb,
           flops=cfg.depth * 4 * horizon * (p + horizon) * hq, layout=pol.cfg.expert_attention)

    def rope(q, k):
        for _ in range(cfg.depth):
            q, k = apply_rope(q, length, cfg.rope_base), apply_rope(k, length, cfg.rope_base)
        return q, k

    ms, _ = timed(rope, q, sk)
    report("expert_step", "rope_qk", ms, layers=cfg.depth)

    def norms(x):
        h = rms_affine(x, mods[0][0], cfg.eps, adaptive=True)
        for i in range(cfg.depth):
            pre, post = mods[i]
            nxt = mods[i + 1][0] if i + 1 < cfg.depth else mods[-1]
            x, h = residual_adarms(x, h, pre, post, cfg.eps)
            x, h = residual_adarms(x, h, post, nxt, cfg.eps)
        return x, h

    ms, _ = timed(norms, x)
    report("expert_step", "residual_adarms_x2", ms, layers=cfg.depth)
    gu = mx.random.normal((1, horizon, 2 * cfg.mlp_dim)).astype(x.dtype)

    def act(gu):
        for _ in range(cfg.depth):
            g, u = mx.split(gu, 2, axis=-1)
            gu = mx.concatenate([nn.gelu_approx(g) * u, u], axis=-1)
        return gu

    ms, _ = timed(act, gu)
    report("expert_step", "gelu_mul(+concat)", ms, layers=cfg.depth)

    def heads(x):
        a = pol.model.action_in_proj(x[..., :32].astype(mx.float32))
        return pol.model.action_out_proj(a)

    ms, _ = timed(heads, x)
    report("expert_step", "action_in_out", ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=MLX_CKPT)
    ap.add_argument("--cams", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", nargs="*", default=[], choices=["peaks", "vision", "prefill", "expert"])
    ap.add_argument("--out", type=Path, required=True)
    add_mlx_args(ap)
    args = parse_mlx_args(ap)
    before = harness.system_snapshot()
    env = harness.environment()
    t0 = time.time()
    if "peaks" not in args.skip:
        peaks()
    model = load_pretrained(args.checkpoint, dtype=args.dtype, action_horizon=args.horizon)
    pol = policy_from_options(model, args, args.discrete_state_input)
    images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=args.horizon)
    pixels, feats, lang, kv, key_mask, length, st, nz = stages(pol, images, state, noise)
    if "vision" not in args.skip:
        vision_ops(pol, pixels)
    if "prefill" not in args.skip:
        prefill_ops(pol, feats, lang)
    if "expert" not in args.skip:
        expert_ops(pol, kv, length)
    after = harness.system_snapshot()
    from openpi_mac.inference_options import inference_arguments

    summary = {
        "kind": "operator profile",
        "boundary": "per-probe compiled graph, mx.eval to completion",
        "checkpoint": harness.checkpoint_id(args.checkpoint), "cams": args.cams, "horizon": args.horizon,
        "prompt_tokens": int(lang.shape[1]), "input_seed": args.seed, "noise_seed": args.seed,
        "steps": args.steps, "dtype": args.dtype, "inference_arguments": inference_arguments(args),
        "peak": PEAK, "wall_s": round(time.time() - t0, 1), "probes": RECORDS,
        "contended_before": before["contended"], "contention_reasons_before": before["contention_reasons"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rec = {"name": "profile_ops", "label": "contended" if before["contended"] or after["contended"] else "measured",
           "result": summary, "env": env, "system_before": before, "system_after": after}
    with open(args.out, "a") as f:
        f.write(harness.redact(json.dumps(rec, default=str)) + "\n")
    print(json.dumps({"label": rec["label"], "peak": PEAK, "wall_s": summary["wall_s"]}))


if __name__ == "__main__":
    main()
