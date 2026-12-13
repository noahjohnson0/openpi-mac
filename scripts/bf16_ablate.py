"""Attribute the MLX bf16 action error to individual roundings.

Runs the flow-matching loop with one component at a time changed (everything else bf16) on
the samples of a PyTorch trajectory dump (scripts/dump_trajectory.py) and scores the final
action chunk against the MLX fp32 trajectory, which matches the PyTorch fp32 reference with
MLX_ENABLE_TF32=0. The PyTorch bf16 trajectories in the dump are scored the same way.

  MLX_ENABLE_TF32=0 uv run python scripts/bf16_ablate.py --traj ~/.cache/openpi-mac/parity/traj_pi05_bf16_mps.npz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.mlx_pi import gemma as G
from openpi_mac.mlx_pi import layers as L
from openpi_mac.mlx_pi import siglip as S
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.model import PrefixCache
from openpi_mac.mlx_pi.model import sinusoidal_time_embedding_np
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.parity import prefix_from_ref

F32, BF16 = mx.float32, mx.bfloat16
FLAGS: set[str] = set()  # active rounding switches (set separately for the prefill and the denoise loop)


# --------------------------------------------------------------------------- patched blocks
def ada_apply(self, x, mod, *, fused=False):
    if x.ndim == 3:
        mod = mod[:, None, :]
    scale, shift, gate = mx.split(mod, 3, axis=-1)
    normed = mx.fast.rms_norm(x.astype(F32), None, self.eps)
    out = normed * (1.0 + scale) + shift
    out_dtype = BF16 if "residual_fp32" in FLAGS else x.dtype
    if "final_fp32" in FLAGS and getattr(self, "is_final", False):
        out_dtype = F32
    gate_dtype = F32 if FLAGS & {"gate_fp32", "residual_fp32", "gate_fp32_round"} else x.dtype
    return out.astype(out_dtype), gate.astype(gate_dtype)


def rms_norm(self, x, cond=None, *, fused=False):
    out = mx.fast.rms_norm(x.astype(F32), 1.0 + self.weight, self.eps)
    return out.astype(BF16 if "residual_fp32" in FLAGS else x.dtype), None


def gated_residual(x, y, gate):
    if gate is None:
        return x.astype(F32) + y if "residual_fp32" in FLAGS else x + y
    if "residual_fp32" in FLAGS:
        return x.astype(F32) + y.astype(F32) * gate
    if "gate_fp32_round" in FLAGS:
        return (x.astype(F32) + y.astype(F32) * gate).astype(x.dtype)
    if "gate_fp32" in FLAGS:
        return x + (y.astype(F32) * gate).astype(x.dtype)
    return x + y * gate


def sdpa(q, k, v, scale, mask=None):
    if ("attn_fp32" in FLAGS and q.dtype != F32) or k.dtype != q.dtype:
        o = mx.fast.scaled_dot_product_attention(q.astype(F32), k.astype(F32), v.astype(F32), scale=scale, mask=mask)
        return o.astype(q.dtype)
    if "attn_eager" in FLAGS:  # openpi eager: bf16 scores, fp32 softmax rounded to bf16, bf16 P@V
        s = (q * mx.array(scale, q.dtype)) @ k.swapaxes(-1, -2) if "scale_q" in FLAGS else (q @ k.swapaxes(-1, -2)) * scale
        if mask is not None:
            s = mx.where(mask, s, mx.array(-1e9, s.dtype))
        p = mx.softmax(s.astype(F32), axis=-1).astype(q.dtype)
        return p @ v
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def attend(self, q, k, v, mask, *, attention_layout='plain', force_fused=False):
    if force_fused:
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask, force_fused=True)
    else:
        o = sdpa(q, k, v, self.scale, mask)
    b, _, n, _ = o.shape
    return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, n, -1))


def gelu(x):
    if "gelu_fp32" in FLAGS:
        return nn.gelu_approx(x.astype(F32)).astype(x.dtype)
    if "gelu_erf" in FLAGS:
        return nn.gelu(x.astype(F32)).astype(x.dtype)
    return nn.gelu_approx(x)


def mlp(self, x):
    g, u = self.gate_proj(x), self.up_proj(x)
    if "gelu_up_fp32" in FLAGS:
        return self.down_proj((nn.gelu_approx(g.astype(F32)) * u.astype(F32)).astype(x.dtype))
    return self.down_proj(gelu(g) * u)


def siglip_mlp(self, x, *, gelu_fp32=True):
    # This ablation controls GELU precision with FLAGS for each stage.
    return self.fc2(gelu(self.fc1(x)))


def siglip_attn(self, x, *, pad_heads=False):
    b, n, _ = x.shape

    def heads(t):
        return t.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    o = sdpa(heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)), self.head_dim**-0.5)
    return self.out_proj(o.transpose(0, 2, 1, 3).reshape(b, n, -1))


def siglip_vision(self, pixels, *, pad_heads=False, gelu_fp32=True):
    if "vision_residual_fp32" not in FLAGS:
        return _original_vision(self, pixels, pad_heads=pad_heads, gelu_fp32=gelu_fp32)
    x = self.embeddings(pixels)
    for layer in self.layers:
        x = x + layer.self_attn(layer.layer_norm1(x).astype(self.dtype)).astype(F32)
        x = x + layer.mlp(layer.layer_norm2(x).astype(self.dtype)).astype(F32)
    return self.projector(self.post_layernorm(x).astype(self.dtype))


_original_vision = S.SiglipVision.__call__
S.SiglipVision.__call__ = siglip_vision
L.AdaRMSNorm.apply = ada_apply
L.RMSNorm.__call__ = rms_norm
G.gated_residual = gated_residual
G.GemmaAttention.attend = attend
G.GemmaMLP.__call__ = mlp
S.SiglipMLP.__call__ = siglip_mlp
S.SiglipAttention.__call__ = siglip_attn


# --------------------------------------------------------------------------- runs
def prefill(m, prefix, flags=frozenset(), vision_flags=None, vision_model=None, exact_scale=False) -> PrefixCache:
    FLAGS.clear()
    FLAGS.update(flags if vision_flags is None else vision_flags)
    feats = (vision_model or m).vision(mx.concatenate(prefix.images, axis=0)).astype(m.dtype)
    FLAGS.clear()
    FLAGS.update(flags)
    lang = m.vlm.embed_tokens(prefix.tokens)
    w = m.cfg.vlm.width
    lang = (lang.astype(F32) * math.sqrt(w)).astype(m.dtype) if exact_scale else lang * mx.array(math.sqrt(w), dtype=m.dtype)
    x = mx.concatenate([feats[0:1], feats[1:2], feats[2:3], lang], axis=1)
    if "residual_fp32" in FLAGS:
        x = x.astype(F32)
    kv = m.vlm.prefill(x, 0, None)
    mx.eval(kv)
    FLAGS.clear()
    return PrefixCache(kv=kv, key_mask=None, length=x.shape[1], contiguous=True)


def cast(cache: PrefixCache, dtype) -> PrefixCache:
    return PrefixCache(kv=[(k.astype(dtype), v.astype(dtype)) for k, v in cache.kv], key_mask=None,
                       length=cache.length, contiguous=True)


def denoise(model, cache, state, noise, steps, flags=frozenset()):
    FLAGS.clear()
    FLAGS.update(flags)
    x, xs, dt = noise, [noise], -1.0 / steps
    v0 = None
    for i in range(steps):
        temb = sinusoidal_time_embedding_np(np.full((1,), 1.0 + i * dt), model.cfg.expert.width)
        if "residual_fp32" in FLAGS:  # suffix embedding enters the residual stream unrounded
            old, model.dtype = model.dtype, F32
            v = model.velocity(cache, state, x, temb)
            model.dtype = old
        else:
            v = model.velocity(cache, state, x, temb)
        x = x + dt * v
        mx.eval(x)
        v0 = np.array(v) if v0 is None else v0
        xs.append(x)
    FLAGS.clear()
    return v0, [np.array(a) for a in xs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, help="scripts/dump_trajectory.py output")
    ap.add_argument("--ckpt", default=str(CHECKPOINT_DIR))
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=0, help="use the first N samples (0 = all)")
    ap.add_argument("--variants", default="", help="comma-separated substrings of variant names")
    args = ap.parse_args()
    traj = np.load(Path(args.traj).expanduser())
    n = len({k.split("_")[0] for k in traj.files})
    seeds = range(args.seeds or n)

    f32 = load_pretrained(args.ckpt, dtype="float32")
    b16 = load_pretrained(args.ckpt, dtype="bfloat16")
    b16.expert.norm.is_final = True
    samples = []
    for s in seeds:
        ref = {k[len(f"s{s}_"):]: traj[k] for k in traj.files if k.startswith(f"s{s}_")}
        prefix = prefix_from_ref(ref, dense=True)
        state, noise = mx.array(ref["state"]), mx.array(ref["noise"])
        v32, xs32 = denoise(f32, f32.prefill(prefix, dense=True), state, noise, args.steps)
        samples.append((ref, prefix, state, noise, v32, xs32))

    variants = {
        "bf16 baseline": dict(),
        # whole-component promotions
        "VLM+SigLIP fp32 (KV rounded to bf16)": dict(pre=lambda p: cast(f32.prefill(p, dense=True), BF16)),
        "expert fp32 (bf16 KV cache)": dict(expert=f32, kv_dtype=F32),
        "SigLIP fp32": dict(vision_model=f32),
        "Gemma VLM fp32 (bf16 SigLIP features, KV rounded to bf16)": dict(vlm_f32=True),
        # single roundings, VLM side
        "exact sqrt(width) language scale": dict(exact_scale=True),
        "SigLIP gelu fp32": dict(vision_flags={"gelu_fp32"}),
        "SigLIP residual fp32": dict(vision_flags={"vision_residual_fp32"}),
        "SigLIP residual fp32 with gelu fp32": dict(vision_flags={"vision_residual_fp32", "gelu_fp32"}),
        "SigLIP gelu erf (fp32)": dict(vision_flags={"gelu_erf"}),
        "SigLIP attention fp32": dict(vision_flags={"attn_fp32"}),
        "SigLIP attention eager (openpi order)": dict(vision_flags={"attn_eager"}),
        "VLM gelu fp32 (SigLIP + Gemma)": dict(flags={"gelu_fp32"}),
        "VLM attention fp32 (SigLIP + Gemma)": dict(flags={"attn_fp32"}),
        "VLM attention eager (SigLIP + Gemma)": dict(flags={"attn_eager"}),
        "Gemma VLM attention fp32": dict(flags={"attn_fp32"}, vision_flags=set()),
        "Gemma VLM gelu fp32": dict(flags={"gelu_fp32"}, vision_flags=set()),
        "Gemma VLM residual fp32": dict(flags={"residual_fp32"}, vision_flags=set()),
        # expert side
        "expert attention fp32": dict(exp_flags={"attn_fp32"}),
        "expert gelu fp32": dict(exp_flags={"gelu_fp32"}),
        "expert gate multiply fp32": dict(exp_flags={"gate_fp32"}),
        "expert x + y*gate fp32, one rounding": dict(exp_flags={"gate_fp32_round"}),
        "expert residual fp32": dict(exp_flags={"residual_fp32"}),
        "expert final norm output fp32": dict(exp_flags={"final_fp32"}),
        # candidate fixes
        "fix: exact scale + VLM gelu fp32": dict(exact_scale=True, flags={"gelu_fp32"}),
        "fix: exact scale + VLM gelu fp32 + expert gelu fp32": dict(exact_scale=True, flags={"gelu_fp32"}, exp_flags={"gelu_fp32"}),
    }
    if args.variants:
        keep = args.variants.split(",")
        variants = {k: v for k, v in variants.items() if any(s in k for s in keep)}

    def report(name, per):
        a = np.array([p[1] for p in per])
        print(json.dumps({
            "variant": name,
            "v0_rel_rms_mean": round(float(np.mean([p[0] for p in per])), 5),
            "actions_rel_rms_mean": round(float(a.mean()), 5),
            "actions_rel_rms_median": round(float(np.median(a)), 5),
            "actions_rel_rms_max": round(float(a.max()), 5),
            "actions_cos_min": round(float(min(p[2] for p in per)), 6),
            "actions_cos_mean": round(float(np.mean([p[2] for p in per])), 7),
            "seed0": [round(per[0][0], 5), round(per[0][1], 5), round(per[0][2], 6)],
            "x_err_mean_per_step": [round(float(np.mean([p[3][i] for p in per])), 4) for i in range(args.steps)],
            "per_seed": [round(float(x), 4) for x in a],
        }), flush=True)

    per = []
    for ref, _, _, _, v32, xs32 in samples:
        m0, ma = metrics(ref["v0"], v32), metrics(ref["actions"], xs32[-1])
        per.append((m0["rel_rms"], ma["rel_rms"], ma["cos"], [metrics(ref[f"x{i}"], xs32[i])["rel_rms"] for i in range(1, args.steps + 1)]))
    report("torch-MPS bf16 (dump)", per)

    for name, o in variants.items():
        per = []
        for _, prefix, state, noise, v32, xs32 in samples:
            if "pre" in o:
                cache = o["pre"](prefix)
            elif o.get("vlm_f32"):
                feats = b16.vision(mx.concatenate(prefix.images, axis=0)).astype(F32)
                lang = f32.vlm.embed_tokens(prefix.tokens) * math.sqrt(f32.cfg.vlm.width)
                x = mx.concatenate([feats[0:1], feats[1:2], feats[2:3], lang], axis=1)
                cache = cast(PrefixCache(kv=f32.vlm.prefill(x, 0, None), key_mask=None, length=x.shape[1], contiguous=True), BF16)
            else:
                cache = prefill(b16, prefix, o.get("flags", frozenset()), o.get("vision_flags"), o.get("vision_model"), o.get("exact_scale", False))
            model = o.get("expert", b16)
            if "kv_dtype" in o:
                cache = cast(cache, o["kv_dtype"])
            v0, xs = denoise(model, cache, state, noise, args.steps, o.get("exp_flags", frozenset()))
            m0, ma = metrics(v0, v32), metrics(xs[-1], xs32[-1])
            per.append((m0["rel_rms"], ma["rel_rms"], ma["cos"], [metrics(xs[i], xs32[i])["rel_rms"] for i in range(1, args.steps + 1)]))
        report(name, per)


if __name__ == "__main__":
    main()
