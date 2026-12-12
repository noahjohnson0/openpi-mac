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
import numpy as np
from openpi_mac.ane.export import DEFAULT_MODEL
from openpi_mac.ane.export import compile_model
from openpi_mac.ane.export import compute_plan_report
from openpi_mac.ane.gemma import mlp
from openpi_mac.ane.gemma import mlp_weights
from openpi_mac.ane.gemma import save_block
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.layers import gated_residual
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import PolicyConfig
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from run import MLX_CKPT


def cpu_worker(conn, shared, shape, weights, precision):
    # MLX scheduling is process-local. Use its Accelerate backend in a separate process
    # so a CPU GEMM cannot serialize submission on the GPU stream.
    mx.set_default_device(mx.cpu)
    shared = np.frombuffer(shared, dtype=np.float16).reshape(2, *shape)
    dtype = mx.float32 if precision == "float32" else mx.float16
    weights = tuple(mx.array(w, dtype=dtype) for w in weights)
    run = mx.compile(lambda x: mlp(x, weights))
    while conn.recv():
        shared[1] = np.array(run(mx.array(shared[0], dtype=dtype)).astype(mx.float16))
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
    from openpi_mac.ane.export import weight_digest

    block = mlp_weights(layer.mlp, 0, ane_channels)
    digest = weight_digest(zip(("gate", "up", "down"), block, strict=True))
    path = args.work / f"mlp_{rows}_{ane_channels}_{digest[:24]}.mlpackage"
    if not path.exists():
        save_block(block, shape, path)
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
    worker = ctx.Process(target=cpu_worker, args=(child_pipe, raw, x.shape, cpu_weights, args.cpu_dtype))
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
            checkpoint = harness.checkpoint_id(MLX_CKPT)
            text_tokens = int(policy.tok.tokenize(PROMPT, state)[1].sum())
            official = 0
            for _ in range(args.attempts):
                time.sleep(args.idle_before)
                before = harness.system_snapshot()
                result = {"kind": "component profile", "warmup": 5, "iters": 30, "rows": rows, "width": width, "ane_channels": ane_channels, "cpu_channels": cpu_channels,
                          "cpu_dtype": args.cpu_dtype, "checkpoint": checkpoint, "input_seed": 0,
                          "cams": 3, "image_shape": [224, 224, 3], "prompt_tokens": text_tokens,
                          "boundary": "prepared component inputs to synchronized component output",
                          "model_dtype": model.cfg.dtype, "ane_dtype": "float16", "placement": plan, "accuracy": accuracy, "measurements": {}}
                for name, (fn, flops) in cases.items():
                    if args.mlp_only and not name.startswith("mlp_") and name != "handoff":
                        continue
                    row = harness.time_it(fn)
                    if flops:
                        row["tflops"] = round(flops / (row["median_ms"] * 1e9), 2)
                    result["measurements"][name] = row
                rec = harness.record("mlx_pi05_engine_profile", result, before, harness.system_snapshot(), out=args.out)
                official += rec["label"] == "official"
                if official == args.rounds:
                    break
            if official != args.rounds:
                raise SystemExit(f"{official}/{args.rounds} official rounds")
        finally:
            pipe.send(False)
            pipe.close()
            worker.join()
            policy.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ane-model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--work", type=Path, default=Path(".scratch/ane-profile"))
    ap.add_argument("--out", type=Path, default=Path(".scratch/ane-profile.jsonl"))
    ap.add_argument("--ane-channels", type=int, default=4096)
    ap.add_argument("--cpu-channels", type=int, default=1024)
    ap.add_argument("--cpu-dtype", choices=("float32", "float16"), default="float32")
    ap.add_argument("--mlp-only", action="store_true", help="time the channel split and handoff")
    ap.add_argument("--rounds", type=int, default=3, help="official rounds required")
    ap.add_argument("--attempts", type=int, default=9)
    ap.add_argument("--idle-before", type=float, default=7)
    args = ap.parse_args()
    if min(args.ane_channels, args.cpu_channels) < 1 or args.ane_channels + args.cpu_channels >= 16384:
        ap.error("ANE and CPU must each have a positive share of the 16384 MLP channels, leaving work for the GPU")
    profile(args)


if __name__ == "__main__":
    main()
