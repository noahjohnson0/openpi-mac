"""Measure pi0.5 vision, Gemma handoffs, and a three-engine MLP split."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time

import coremltools as ct
import harness
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from openpi_mac.ane.export import DEFAULT_MODEL
from openpi_mac.ane.export import compile_model
from openpi_mac.ane.export import compute_plan_report
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.layers import gated_residual
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import PolicyConfig
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from run import MLX_CKPT


def mlp(x, weights):
    gate, up, down = weights
    return (nn.gelu_approx(x @ gate.T) * (x @ up.T)) @ down.T


def mlp_weights(layer, start, stop):
    return (layer.gate_proj.weight[start:stop], layer.up_proj.weight[start:stop], layer.down_proj.weight[:, start:stop])


def export_mlp(weights, shape, path):
    """Export one channel block of the first Gemma MLP as three fixed-weight convolutions."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    weights = [np.ascontiguousarray(np.array(w.astype(mx.float16))[:, :, None, None]) for w in weights]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(hidden):
        gate, up = (mb.conv(x=hidden, weight=w) for w in weights[:2])
        h = mb.mul(x=mb.gelu(x=gate, mode="TANH_APPROXIMATION"), y=up)
        return mb.conv(x=h, weight=weights[2], name="partial")

    model = ct.convert(
        prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16,
        outputs=[ct.TensorType(name="partial", dtype=np.float16)], skip_model_load=True,
    )
    model.save(str(path))


def cpu_worker(conn, shared, shape, weights):
    # MLX scheduling is process-local. Use its Accelerate backend in a separate process
    # so a CPU GEMM cannot serialize submission on the GPU stream.
    mx.set_default_device(mx.cpu)
    shared = np.frombuffer(shared, dtype=np.float16).reshape(2, *shape)
    weights = tuple(mx.array(w) for w in weights)
    run = mx.compile(lambda x: mlp(x, weights))
    while conn.recv():
        shared[1] = np.array(run(mx.array(shared[0])))
        conn.send(True)


def vision_flops(cfg, width):
    s, d = cfg.num_patches, cfg.width
    patch = 2 * s * 3 * cfg.patch_size**2 * d
    blocks = cfg.depth * (2 * s * (4 * d**2 + 2 * d * cfg.mlp_dim) + 4 * s**2 * d)
    return patch + blocks + 2 * s * d * width


def profile(args):
    args.work.mkdir(parents=True, exist_ok=True)
    model = load_pretrained(MLX_CKPT)
    policy = Policy(model, cfg=PolicyConfig(ane_model=args.ane_model))
    images, state, _ = fixed_inputs()
    pixels, tokens, mask, _, _ = policy.prepare(images, PROMPT, state)
    host_pixels = np.array(pixels)
    vision = policy._vision
    feats = vision(pixels)
    lang = policy._language(tokens)
    mx.eval(feats, lang)
    key_mask = mask[:, None, None, :]
    prefix = mx.concatenate([feats.reshape(1, -1, feats.shape[-1]), lang], axis=1)
    layer = model.vlm.layers[0]
    n = model.cfg.vlm.depth - 1

    def activation():
        h, gate = layer.input_layernorm(prefix, None)
        q, k, v = layer.self_attn.qkv(h, 0)
        x = gated_residual(prefix, layer.self_attn.attend(q, k, v, key_mask), gate)
        return layer.post_attention_layernorm(x, None)[0]

    x = activation()
    mx.eval(x)
    rows, width = x.shape[1:]
    ane_channels, cpu_channels = args.ane_channels, args.cpu_channels
    shape = (1, width, 1, rows)
    path = args.work / f"mlp_{rows}_{ane_channels}.mlpackage"
    if not path.exists():
        export_mlp(mlp_weights(layer.mlp, 0, ane_channels), shape, path)
    compiled = compile_model(path)
    plan = compute_plan_report(path)
    ane_mlp = ct.models.CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)

    total_channels = model.cfg.vlm.mlp_dim

    def gpu_mlp(start):
        weights = tuple(mx.contiguous(w) for w in mlp_weights(layer.mlp, start, total_channels))
        mx.eval(weights)
        return mx.compile(lambda a: mlp(a, weights))

    gpu_whole = gpu_mlp(0)
    gpu_after_ane = gpu_mlp(ane_channels)
    gpu_after_both = gpu_mlp(ane_channels + cpu_channels)
    cpu_weights = [np.array(w.astype(mx.float16)) for w in
                   mlp_weights(layer.mlp, ane_channels, ane_channels + cpu_channels)]
    ctx = mp.get_context("spawn")
    pipe, child_pipe = ctx.Pipe()
    raw = ctx.RawArray("h", 2 * rows * width)
    shared = np.frombuffer(raw, dtype=np.float16).reshape(2, 1, rows, width)
    worker = ctx.Process(target=cpu_worker, args=(child_pipe, raw, x.shape, cpu_weights))
    worker.start()
    child_pipe.close()

    def to_host():
        return np.array(x.astype(mx.float16))

    def ane_input(a):
        return {"hidden": np.ascontiguousarray(a.transpose(0, 2, 1)[:, :, None])}

    def ane_forward(inputs):
        out = ane_mlp.predict(inputs)["partial"]
        return np.ascontiguousarray(out[:, :, 0, :].transpose(0, 2, 1))

    host_x = to_host()
    ane_x = ane_input(host_x)

    def cpu_start(a):
        shared[0] = a
        pipe.send(True)

    def cpu_only():
        cpu_start(host_x)
        pipe.recv()

    with ThreadPoolExecutor(max_workers=1) as executor:
        def hybrid(gpu, use_cpu=False):
            host = to_host()
            ane = executor.submit(ane_forward, ane_input(host))
            if use_cpu:
                cpu_start(host)
            g = gpu(x)
            mx.async_eval(g)
            y = g.astype(mx.float32) + mx.array(ane.result()).astype(mx.float32)
            if use_cpu:
                pipe.recv()
                y = y + mx.array(shared[1].copy()).astype(mx.float32)
            y = y.astype(mx.bfloat16)
            mx.eval(y)
            return y

        def vision_split():
            f = policy._ane.submit(host_pixels, 1)
            g = vision(pixels[1:])
            mx.async_eval(g)
            f.result.result()
            mx.eval(g)

        def handoff():
            # GPU-side fp16 pack and a host round trip for one bf16 token matrix.
            host = ane_input(to_host())["hidden"]
            mx.eval(mx.array(host[:, :, 0, :].transpose(0, 2, 1)).astype(mx.bfloat16))

        def prefill_synced():
            h = prefix
            cache = []
            for i, decoder_layer in enumerate(model.vlm.layers):
                h, kv = decoder_layer(h, 0, key_mask, kv_only=(i == n))
                cache.append(kv)
                mx.eval(kv if h is None else h)
            mx.eval(cache)

        vf = vision_flops(model.cfg.vision, width)
        mf = 6 * rows * width
        cases = {
            "vision_gpu1": (lambda: mx.eval(vision(pixels[:1])), vf),
            "vision_ane1": (lambda: policy._ane.encode(host_pixels[:1]), vf),
            "vision_gpu2": (lambda: mx.eval(vision(pixels[1:])), 2 * vf),
            "vision_gpu3": (lambda: mx.eval(vision(pixels)), 3 * vf),
            "vision_split": (vision_split, 3 * vf),
            "vision_ane3": (lambda: policy._ane.encode(host_pixels), 3 * vf),
            "lang_qkv": (lambda: mx.eval(layer.self_attn.qkv(layer.input_layernorm(lang, None)[0], 0)),
                         2 * lang.shape[1] * width * (width + 2 * model.cfg.vlm.head_dim)),
            "gemma_gpu": (lambda: mx.eval(policy._feature_prefill(feats, lang, mask)), None),
            "gemma_synced": (prefill_synced, None),
            "mlp_gpu": (lambda: mx.eval(gpu_whole(x)), mf * total_channels),
            "mlp_ane_slice": (lambda: ane_forward(ane_x), mf * ane_channels),
            "mlp_2way": (lambda: hybrid(gpu_after_ane), mf * total_channels),
            "mlp_sme_slice": (cpu_only, mf * cpu_channels),
            "mlp_3way": (lambda: hybrid(gpu_after_both, use_cpu=True), mf * total_channels),
            "handoff": (handoff, None),
        }
        try:
            ref = np.array(gpu_whole(x).astype(mx.float32))
            accuracy = {
                "mlp_2way": metrics(np.array(hybrid(gpu_after_ane).astype(mx.float32)), ref),
                "mlp_3way": metrics(np.array(hybrid(gpu_after_both, use_cpu=True).astype(mx.float32)), ref),
            }
            for _ in range(args.rounds):
                time.sleep(args.idle_before)
                before = harness.system_snapshot()
                result = {"rows": rows, "width": width, "ane_channels": ane_channels, "cpu_channels": cpu_channels,
                          "placement": plan, "accuracy": accuracy, "measurements": {}}
                for name, (fn, flops) in cases.items():
                    row = harness.time_it(fn)
                    if flops:
                        row["tflops"] = round(flops / (row["median_ms"] * 1e9), 2)
                    result["measurements"][name] = row
                harness.record("mlx_pi05_engine_profile", result, before, harness.system_snapshot(), out=args.out)
        finally:
            pipe.send(False)
            pipe.close()
            worker.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ane-model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--work", type=Path, default=Path(".scratch/ane-profile"))
    ap.add_argument("--out", type=Path, default=Path(".scratch/ane-profile.jsonl"))
    ap.add_argument("--ane-channels", type=int, default=4096)
    ap.add_argument("--cpu-channels", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--idle-before", type=float, default=7)
    args = ap.parse_args()
    if min(args.ane_channels, args.cpu_channels) < 1 or args.ane_channels + args.cpu_channels >= 16384:
        ap.error("ANE and CPU must each have a positive share of the 16384 MLP channels, leaving work for the GPU")
    profile(args)


if __name__ == "__main__":
    main()
