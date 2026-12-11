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
from openpi_mac.mlx_pi.prefill_quant import _Int8Linear, _pad_last, _projection, observe_prefill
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


class _TensorScale(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def __call__(self, x):
        values = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        if self.linear.inverse is not None:
            values = values * self.linear.inverse
        step = mx.max(mx.abs(values)) / 127
        step = mx.where(step > 0, step, 1)
        codes = mx.clip(mx.round(values / step), -127, 127).astype(mx.int8)
        codes = _pad_last(codes, self.linear.padded_width)
        out = self.linear._multiply(codes, mx.broadcast_to(step, (len(codes),)), x.dtype)
        return out.reshape(*x.shape[:-1], self.linear.out_width)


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


def _coverage_cases(checkpoint_linears, calibration):
    vision = {p: _Int8Linear(m, None, 0.5) for p, m in checkpoint_linears.items()
              if p.startswith("vision.layers.") and not p.endswith(".fc2")}
    vision_attention = {p: m for p, m in vision.items() if ".self_attn." in p}
    gemma = {p: _Int8Linear(m, calibration[p], 0.5) for p, m in checkpoint_linears.items() if p.startswith("vlm.")}
    gemma_no_down = {p: m for p, m in gemma.items() if not p.endswith(".down_proj")}
    risk_layers = {3, 6, 7, 11, 12, 13, 14, 15}
    gemma_selective = {p: m for p, m in gemma.items()
                       if not (p.endswith(".down_proj") and int(p.split(".")[2]) in risk_layers)}
    return {
        "gemma": gemma,
        "gemma-no-down": gemma_no_down,
        "gemma-selective": gemma_selective,
        "repaired": gemma | vision,
        "repaired-no-gemma-down": gemma_no_down | vision,
        "repaired-selective": gemma_selective | vision,
        "vision-attention-gemma": vision_attention | gemma,
        "vision-attention-gemma-no-down": vision_attention | gemma_no_down,
        "vision-attention-gemma-selective": vision_attention | gemma_selective,
        "gemma-gate-up-only": {p: m for p, m in gemma.items() if p.endswith((".gate_proj", ".up_proj"))},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--controls", action="store_true", help="check folded RMS gains and shape-matched calibration")
    ap.add_argument("--coverage", action="store_true", help="score alternative BF16 coverage on held-out data")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--fixed-reference", type=Path)
    ap.add_argument("--recovery", action="store_true", help="screen the selective quantization candidates")
    ap.add_argument("--cams", type=int, choices=[2, 3], default=2)
    ap.add_argument("--horizon", type=int, choices=[10, 50], default=10)
    ap.add_argument("--quick", action="store_true", help="skip isolated layer runs")
    args = ap.parse_args()

    model = load_pretrained(args.checkpoint, action_horizon=args.horizon)
    fuse_projections(model, parts=("expert",))
    checkpoint_linears = {p: mod for p, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
                          if _projection(p, mod, len(model.vlm.layers) - 1)}
    kn_layout(model, parts=("vlm",))
    baseline_leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    opts = PolicyConfig(
        token_bucket=0, discrete_state_input=args.horizon != 10, siglip_pad_heads=True, siglip_gelu_fp32=False,
        fused_vlm_norm=True, fused_expert_residual=True, expert_attention="split-kv", evaluation="overlap",
    )
    policy = Policy(model, cfg=opts)
    images, state, noise = fixed_inputs(cams=args.cams, action_horizon=args.horizon)
    inputs = *policy.prepare(images, PROMPT, state), mx.array(noise)
    with np.load(args.reference) as data:
        ref = data["actions"]
    calibration = mx.load(str(args.calibration))
    if args.coverage:
        from prefill_accuracy import libero_samples

        if args.dataset is None or args.stats is None or args.fixed_reference is None:
            ap.error("--coverage requires --dataset, --stats, and --fixed-reference")
        observations = list(libero_samples(args.dataset, args.stats, "held-out", args.horizon))
        ids = [row[0] for row in observations]
        with np.load(args.reference) as data:
            np.testing.assert_array_equal(ids, data["ids"])
        with np.load(args.fixed_reference) as data:
            fixed_reference = data["actions"]

        def score(overrides):
            model.update_modules(tree_unflatten([(p, overrides.get(p, baseline_leaves[p])) for p in checkpoint_linears]))
            fixed = np.array(_prefill(policy, inputs)[1])
            outputs = []
            for _, images, prompt, state, noise in observations:
                px, ids, mask, length, st = policy.prepare(images, prompt, state)
                kv = policy._prefill_impl(px, ids, mask)
                outputs.append(np.array(policy._denoise(kv, mask, length, st, mx.array(noise))[0]))
            return fixed, np.stack(outputs)

        fixed_bf16, heldout_bf16 = score({})
        env = harness.environment()
        for name, variants in _coverage_cases(checkpoint_linears, calibration).items():
            fixed, heldout = score(variants)
            record = {"kind": "coverage", "name": name, "sample_ids": [row[0] for row in observations],
                      "fixed_bf16": metrics(fixed, fixed_bf16), "fixed_fp32": metrics(fixed, fixed_reference),
                      "heldout_bf16": metrics(heldout[..., :7], heldout_bf16[..., :7]),
                      "heldout_fp32": metrics(heldout[..., :7], ref[..., :7]),
                      "env": env}
            with args.out.open("a") as out:
                out.write(harness.redact(json.dumps(record)) + "\n")
            print(name, f"fixed {record['fixed_fp32']['rel_rms']:.2%}", f"held-out {record['heldout_fp32']['rel_rms']:.2%}", flush=True)
        return

    samples = {}
    model.update_modules(tree_unflatten([(p, _Tap(baseline_leaves[p], p, samples)) for p in checkpoint_linears]))
    expected, bf16 = _prefill(policy, inputs)
    mx.eval(expected, bf16)
    model.update_modules(tree_unflatten([(p, baseline_leaves[p]) for p in checkpoint_linears]))
    np.testing.assert_allclose(bf16, policy(images, PROMPT, state, noise), rtol=1e-4, atol=1e-5)
    env = harness.environment()

    def log(record):
        with args.out.open("a") as out:
            out.write(harness.redact(json.dumps({**record, "cams": args.cams, "horizon": args.horizon, "env": env})) + "\n")

    smooth = {p: _Int8Linear(m, calibration[p], 0.5) for p, m in checkpoint_linears.items()}
    plain = {p: _Int8Linear(m, None, 0.5) for p, m in checkpoint_linears.items()}
    if not args.recovery and not args.controls:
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

    if args.controls:
        # The FlashRT checkpoint folds intrinsic RMSNorm gains into the
        # immediate projection weights before calibrating SmoothQuant.
        name = "vlm.layers.0.self_attn.q_proj"
        linear = checkpoint_linears[name]
        norm = model.vlm.layers[0].input_layernorm
        gain = 1 + norm.weight
        unit = mx.fast.rms_norm(expected["vlm.embedding"].astype(mx.float32), None, norm.eps).astype(mx.bfloat16)
        w = linear.weight.astype(mx.float32) * gain
        folded = nn.Linear(w.shape[-1], w.shape[0], bias=False)
        folded.weight = w.astype(mx.bfloat16)
        xmax = mx.where(gain == 0, 0, calibration[name] / mx.maximum(mx.abs(gain), 1e-12))
        q = _Int8Linear(folded, xmax, 0.5)
        x, truth = samples[name]
        local = {"folded_bf16": folded(unit), "folded_int8": q(unit), "unfolded_int8": smooth[name](x)}
        log({"kind": "folding", "name": name, "local_rel_rms": _relative(local, dict.fromkeys(local, truth))})

        model.update_modules(tree_unflatten(list(checkpoint_linears.items())))
        with observe_prefill(model) as observers:
            for seed in (1, 2, 3, 4):
                im, st, _ = fixed_inputs(seed=seed, cams=args.cams, action_horizon=args.horizon)
                pixels, tokens, mask, _, _ = policy.prepare(im, PROMPT, st)
                kv = policy._prefill_impl(pixels, tokens, mask)
                mx.eval(kv, [v.maximum for v in observers.values()])
            synthetic_maxima = {p: obs.maximum for p, obs in observers.items()}
        run("all-smooth-real-calibration", smooth)
        run("all-smooth-shape-matched-calibration",
            {p: _Int8Linear(m, synthetic_maxima[p], 0.5) for p, m in checkpoint_linears.items()})
        return

    if args.recovery:
        first = "vision.layers.0.mlp.fc2"
        second = "vision.layers.1.mlp.fc2"
        x, y = samples[first]
        observed = mx.max(mx.abs(x.astype(mx.float32)), axis=(0, 1))
        channel = int(mx.argmax(observed / mx.maximum(calibration[first], 1e-6)).item())
        for label, mod in (("plain", plain[first]), ("smooth", smooth[first])):
            codes, scales = mod._quantize(x)
            raw = x.astype(mx.float32) if mod.inverse is None else x.astype(mx.float32) * mod.inverse
            errors = _relative({"row": mod(x), "tensor": _TensorScale(mod)(x)}, {"row": y, "tensor": y})
            saturation = mx.abs(raw.reshape(-1, x.shape[-1])) > 127.001 * scales[:, None]
            log({"name": f"first-down-{label}", "kind": "scaling", "local_rel_rms": errors,
                 "channel": channel, "fixture_amax": observed[channel].item(), "calib_amax": calibration[first][channel].item(),
                 "median_row_step": mx.median(scales).item(), "tensor_step": (mx.max(mx.abs(raw)) / 127).item(),
                 "zero_fraction": mx.mean(codes[:, :x.shape[-1]] == 0).item(), "clipped_fraction": mx.mean(saturation).item()})

        run("bf16", {})
        for alpha in (0.5, 0.25, 0.35, 0.65):
            prefix = {p: _Int8Linear(m, calibration[p], alpha) for p, m in checkpoint_linears.items()
                      if p.startswith("vlm.")}
            vision = {p: mod for p, mod in plain.items() if p.startswith("vision.layers.")}
            run(f"prefix-only-{alpha}", prefix)
            run(f"vision-plain-{alpha}", prefix | vision)
            run(f"first-down-bf16-{alpha}", prefix | {p: m for p, m in vision.items() if p != first})
            run(f"first-two-down-bf16-{alpha}", prefix | {p: m for p, m in vision.items() if p not in (first, second)})
            if alpha == 0.5:
                run("vision-down-bf16", prefix | {p: m for p, m in vision.items() if not p.endswith(".fc2")})
        return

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
