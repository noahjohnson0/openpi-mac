"""Bisect prefill quantization on the fixed pi05_base observation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.prefill_quant import _Int8Linear, _projection
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, fuse_projections, kn_layout
from openpi_mac.sample import PROMPT, fixed_inputs

import harness


class _Tap(nn.Module):
    def __init__(self, linear, name, samples):
        super().__init__()
        self.linear = linear
        self._name = name
        self._samples = samples

    def __call__(self, x):
        y = self.linear(x)
        self._samples[self._name] = (x, y)
        return y


def _prefill(policy, inputs):
    pixels, tokens, key_mask, length, state, noise = inputs
    model = policy.model
    vision = model.vision
    h = vision.embeddings(pixels).astype(model.dtype)
    trace = {"vision.embeddings": h}
    for i, layer in enumerate(vision.layers):
        h = layer(h, pad_heads=policy.cfg.siglip_pad_heads, gelu_fp32=policy.cfg.siglip_gelu_fp32)
        trace[f"vision.{i}"] = h
    v = vision.projector(vision.post_layernorm(h)).astype(model.dtype)
    trace["vision.projector"] = v
    h = mx.concatenate([v.reshape(1, -1, v.shape[-1]), policy._embed_language(tokens)], axis=1)
    trace["vlm.embedding"] = h
    kv = []
    mask = key_mask[:, None, None, :] if key_mask is not None else None
    for i, layer in enumerate(model.vlm.layers):
        h, (k, v) = layer(h, 0, mask, kv_only=i == len(model.vlm.layers) - 1, fused_norm=True)
        if h is not None:
            trace[f"vlm.{i}"] = h
        trace[f"vlm.{i}.k"], trace[f"vlm.{i}.v"] = k, v
        kv.extend((k, v))
    return trace, policy._denoise(kv, key_mask, length, state, noise)[0]


def _relative(actual, expected):
    results = {}
    for key, val in actual.items():
        err, ref = val.astype(mx.float32) - expected[key].astype(mx.float32), expected[key].astype(mx.float32)
        results[key] = mx.sqrt(mx.sum(mx.square(err)) / mx.maximum(mx.sum(mx.square(ref)), 1e-30))
    mx.eval(results)
    return {name: val.item() for name, val in results.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="skip isolated layer runs")
    args = ap.parse_args()

    model = load_pretrained(args.checkpoint, action_horizon=10)
    fuse_projections(model, parts=("expert",))
    checkpoint_linears = {p: mod for p, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
                          if _projection(p, mod, len(model.vlm.layers) - 1)}
    kn_layout(model, parts=("vlm",))
    baseline_leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    opts = PolicyConfig(
        token_bucket=0, discrete_state_input=False, siglip_pad_heads=True, siglip_gelu_fp32=False,
        fused_vlm_norm=True, fused_expert_residual=True, expert_attention="split-kv", evaluation="overlap",
    )
    policy = Policy(model, cfg=opts)
    images, state, noise = fixed_inputs(cams=2, action_horizon=10)
    inputs = *policy.prepare(images, PROMPT, state), mx.array(noise)
    with np.load(args.reference) as data:
        ref = data["actions"]
    calibration = mx.load(str(args.calibration))
    samples = {}
    model.update_modules(tree_unflatten([(p, _Tap(baseline_leaves[p], p, samples)) for p in checkpoint_linears]))
    expected, bf16 = _prefill(policy, inputs)
    mx.eval(expected, bf16)
    model.update_modules(tree_unflatten([(p, baseline_leaves[p]) for p in checkpoint_linears]))
    np.testing.assert_allclose(bf16, policy(images, PROMPT, state, noise), rtol=1e-4, atol=1e-5)
    env = harness.environment()

    def log(record):
        with args.out.open("a") as out:
            out.write(harness.redact(json.dumps({**record, "env": env})) + "\n")

    smooth = {p: _Int8Linear(m, calibration[p], 0.5) for p, m in checkpoint_linears.items()}
    plain = {p: _Int8Linear(m, None, 0.5) for p, m in checkpoint_linears.items()}
    for name, (x, y) in samples.items():
        ratio = mx.max(mx.abs(x.astype(mx.float32)), axis=tuple(range(x.ndim - 1))) / mx.maximum(calibration[name], 1e-6)
        observed = {"amax_ratio": mx.max(ratio), "fraction_above_calibration": mx.mean(ratio > 1),
                    "inverse_max": mx.max(smooth[name].inverse), "inverse_min": mx.min(smooth[name].inverse)}
        errors = _relative({"plain": plain[name](x), "smooth": smooth[name](x)}, {"plain": y, "smooth": y})
        mx.eval(observed)
        log({"kind": "projection", "name": name, "local_rel_rms": errors,
             **{k: float(v.item()) for k, v in observed.items()}})

    def run(name, replacements):
        model.update_modules(tree_unflatten([(p, replacements.get(p, baseline_leaves[p])) for p in checkpoint_linears]))
        trace, action = _prefill(policy, inputs)
        errors = _relative(trace, expected)
        out = np.array(action)
        record = {"kind": "case", "name": name, "linears": len(replacements), "trace_rel_rms": errors,
                  "vs_bf16": metrics(out, bf16), "vs_fp32": metrics(out, ref)}
        log(record)
        print(name, f"{record['vs_fp32']['rel_rms']:.2%}", flush=True)

    run("bf16", {})
    run("all-smooth", smooth)
    run("all-plain", plain)
    stages = ("vision", "vlm")
    for stage in stages:
        for mode, linears in (("smooth", smooth), ("plain", plain)):
            run(f"{stage}-{mode}", {p: m for p, m in linears.items() if p.startswith(stage + ".")})
    run("flashrt-coverage", {p: plain[p] if p.startswith("vision.") else smooth[p]
                           for p in checkpoint_linears if p != "vision.projector"})
    run("keep-projector-bf16", {p: m for p, m in smooth.items() if p != "vision.projector"})
    for alpha in (0.25, 0.75):
        run(f"alpha-{alpha}", {p: _Int8Linear(m, calibration[p], alpha) for p, m in checkpoint_linears.items()})
    for stage in stages:
        groups = (("qkv", {"q_proj", "k_proj", "v_proj"}), ("out", {"out_proj", "o_proj"}),
                  ("gate-up", {"fc1", "gate_proj", "up_proj"}), ("down", {"fc2", "down_proj"}))
        for family, members in groups:
            run(f"{stage}-{family}", {p: m for p, m in smooth.items()
                                      if p.startswith(stage + ".") and p.rsplit(".", 1)[-1] in members})
    if not args.quick:
        by_layer = defaultdict(dict)
        for path, mod in smooth.items():
            block = ".".join(path.split(".")[:3]) if ".layers." in path else path
            by_layer[block][path] = mod
        for block, linears in by_layer.items():
            run(block, linears)

if __name__ == "__main__":
    main()
