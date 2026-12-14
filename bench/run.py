"""Benchmarks. Every run records a system snapshot, git commit and versions (bench/harness.py).

  uv run python bench/run.py mlx --steps 10 --cams 3
  uv run python bench/run.py mlx --fuse --quant expert:8
  uv run python bench/run.py mlx --engine metal --cams 2 --horizon 10   (standalone Metal engine)
  uv run python bench/run.py mps --dtype bfloat16 --attn sdpa
  uv run python bench/run.py cuda --attn sdpa [--torch-compile max-autotune]   (Linux/WSL + NVIDIA)

Add --idle-before 120 for the cold (post-idle) thermal check.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import dataclasses
import hashlib
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

from openpi_mac.sample import PROMPT  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402

from openpi_mac.config import CHECKPOINT_DIR, DATA_HOME
from openpi_mac.inference_options import add_mlx_args, parse_mlx_args, policy_from_options

MLX_CKPT = DATA_HOME / "pi05_base_mlx_bf16"


def build_policy(args, *, action_horizon=None, discrete_state_input=None):
    """MLX policy from CLI args; shared by the benchmark and bench/fidelity.py."""
    from openpi_mac.mlx_pi.convert import load_pretrained

    src = getattr(args, "checkpoint", None) or (MLX_CKPT if args.dtype == "bfloat16" else CHECKPOINT_DIR)
    if getattr(args, "engine", "mlx") == "metal":
        from openpi_mac.metal_engine.engine import MetalPolicy
        from openpi_mac.metal_engine.options import EngineOptions

        return MetalPolicy(src, action_horizon=action_horizon or 50, num_steps=args.steps,
                           discrete_state_input=discrete_state_input,
                           options=EngineOptions.parse(getattr(args, "engine_option", None)))
    model = load_pretrained(src, dtype=args.dtype, action_horizon=action_horizon)
    return policy_from_options(model, args, discrete_state_input)


def bench_mlx(args) -> tuple[str, dict]:
    if args.engine == "metal":
        return bench_metal(args)
    with closing(build_policy(args, action_horizon=args.horizon, discrete_state_input=args.discrete_state_input)) as pol:
        return time_mlx_policy(args, pol)


def time_mlx_policy(args, pol):
    import mlx.core as mx

    images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=pol.model.cfg.action_horizon)
    tokens, key_mask, length, st = pol._prepare_prompt(len(images), PROMPT, state)
    image_tokens = len(images) * pol.image_tokens_per_camera
    prefix_tokens = image_tokens + tokens.shape[-1] if key_mask is None else int(mx.sum(key_mask).item())
    splits: dict[str, list[float]] = {}

    if args.boundary == "prepared":
        from openpi_mac.mlx_pi.runtime import to_model_pixels
        import numpy as np

        pixels = np.stack([to_model_pixels(image) for image in images.values()])
        lang = np.array(pol._embed_language(tokens).astype(mx.float32))
        state_host = np.array(st)
        prefill = mx.compile(pol._prefill_embedded) if pol.cfg.compile else pol._prefill_embedded

        def prepared():
            t0 = time.perf_counter()
            args = mx.array(pixels), mx.array(lang, dtype=pol.model.dtype), key_mask
            kv = prefill(*args)
            overlap = pol.cfg.evaluation == "overlap"
            if overlap:
                mx.async_eval(kv)
                actions = pol._denoise(kv, key_mask, length, mx.array(state_host), mx.array(noise))
            mx.eval(kv)
            t1 = time.perf_counter()
            if not overlap:
                actions = pol._denoise(kv, key_mask, length, mx.array(state_host), mx.array(noise))
            mx.eval(actions)
            t2 = time.perf_counter()
            pol.last_timing = {"prefill_ms": (t1 - t0) * 1e3, "denoise_ms": (t2 - t1) * 1e3}
            return np.array(actions[0])

        np.testing.assert_array_equal(prepared(), pol(images, PROMPT, state, noise))

    pending = None
    submitted = 0.0
    latencies = []

    def run():
        nonlocal pending, submitted
        if args.pipeline:
            if pending is None:
                submitted = time.perf_counter()
                pending = pol.submit_vision(images)
            current, started = pending, submitted
            submitted = time.perf_counter()
            pending = pol.submit_vision(images)
            pol(current, PROMPT, state, noise)
            latencies.append((time.perf_counter() - started) * 1e3)
        elif args.boundary == "prepared":
            prepared()
        else:
            pol(images, PROMPT, state, noise)
        for k, value in pol.last_timing.items():
            splits.setdefault(k, []).append(value)

    mx.reset_peak_memory()
    res = harness.time_it(run, warmup=args.warmup, iters=args.iters)
    timed = slice(args.warmup, None)
    if pending is not None:
        pending.result.result()
        res["latency_median_ms"] = round(statistics.median(latencies[timed]), 2)
        res["latency_p90_ms"] = round(harness.pct(latencies[timed], 90), 2)
    res["chunks_per_s"] = round(1000 / res["mean_ms"], 3)

    for k, v in splits.items():
        res[k.replace("_ms", "_median_ms")] = round(statistics.median(v[timed]), 2)
    res["boundary_details"] = (
        "Prepared CPU pixels, language embeddings, state and noise to raw CPU actions"
        if args.boundary == "prepared" else "CPU uint8 RGB, text, normalized state and noise to raw CPU actions"
    )
    res["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    res["active_mem_gb"] = round(mx.get_active_memory() / 1e9, 2)
    res["memory"] = mlx_memory(pol)
    res.update(
        {"framework": "mlx", "dtype": args.dtype, "steps": args.steps, "cams": args.cams, "fuse": args.fuse,
         "quant": args.quant, "kn": args.kn,
         "compile": not args.no_compile, "token_bucket": args.bucket,
         "horizon": pol.model.cfg.action_horizon, "boundary": args.boundary,
         "seed": args.seed, "prompt_tokens": prefix_tokens - image_tokens, "prefix_tokens": prefix_tokens,
         "stored_prefix_tokens": tokens.shape[-1] + image_tokens, "image_tokens": image_tokens,
         "action_dim": pol.model.cfg.action_dim,
         **dataclasses.asdict(pol.cfg)}
    )
    name = f"mlx_pi05_{args.dtype}_s{args.steps}_c{args.cams}" + (f"_fuse{args.fuse.replace('+', '')}" if args.fuse else "") + (
        f"_q{args.quant.replace(':', '')}" if args.quant else ""
    ) + (f"_kn{args.kn.replace('+', '')}" if args.kn else "")
    if getattr(args, "fast", False):
        res["fast_preset"] = True
    if args.prefill_calibration:
        res["calibration_sha256"] = hashlib.sha256(Path(args.prefill_calibration).read_bytes()).hexdigest()
    if args.vision == "ane":
        name += f"_ane{args.ane_cameras or 'all'}" + ("_pipeline" if args.pipeline else "")
        res.update({"vision": "ane", "ane_cameras": args.ane_cameras, "ane_model": str(args.ane_model),
                    "pipeline": args.pipeline})
    if args.ane_gemma:
        name += "_gemma-ane"
        res["ane_gemma"] = str(args.ane_gemma)
    res["device"] = str(mx.default_device())
    return name, res


def mlx_memory(pol) -> dict:
    """Memory of an MLX policy process after timing: MLX's own counters, every Metal allocation of the
    process (MTLDevice.currentAllocatedSize, MLX's buffer cache included), the process footprint, and
    the model's parameter bytes; peak minus parameters bounds activations, KV cache and temporaries."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from openpi_mac.metal_engine.host import default_device_allocated

    weights = sum(v.nbytes for _, v in tree_flatten(pol.model.parameters()))
    device = default_device_allocated()
    return {"source": "mlx", "weight_gb": round(weights / 1e9, 3),
            "peak_minus_weight_gb": round((mx.get_peak_memory() - weights) / 1e9, 3),
            "mlx_cache_gb": round(mx.get_cache_memory() / 1e9, 3),
            "device_allocated_gb": None if device is None else round(device / 1e9, 3),
            **(harness.process_footprint() or {})}


def engine_memory(engine, device_peak: int) -> dict:
    """Memory of a Metal engine process: buffer bytes by origin (uploaded weights and tables; working
    buffers for activations, KV cache and scratch), the device's allocations and the process footprint."""
    ctx = engine.ctx
    return {"source": "metal-engine", "weight_gb": round(ctx.uploaded_bytes / 1e9, 3),
            "working_gb": round(ctx.working_bytes / 1e9, 3), "kv_gb": round(engine.expert.kv.nbytes / 1e9, 3),
            "device_allocated_gb": round(ctx.device_allocated() / 1e9, 3),
            "device_peak_gb": round(device_peak / 1e9, 3), **(harness.process_footprint() or {})}


def bench_metal(args) -> tuple[str, dict]:
    """The standalone Metal engine at the MLX policy boundary: CPU uint8 RGB, text, state, noise to CPU actions."""
    with closing(build_policy(args, action_horizon=args.horizon, discrete_state_input=args.discrete_state_input)) as pol:
        images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=pol.model.cfg.action_horizon)
        _, tokens = pol.prepare(images, PROMPT, state)
        splits: dict[str, list[float]] = {}

        device_peak = 0

        def run():
            nonlocal device_peak
            pol(images, PROMPT, state, noise)
            device_peak = max(device_peak, pol.engine.ctx.device_allocated())
            for k, value in pol.last_timing.items():
                splits.setdefault(k, []).append(value)

        res = harness.time_it(run, warmup=args.warmup, iters=args.iters)
        # The engine allocates every buffer up front, so its device memory is the same before and after
        # a call; peak is the largest value seen after any call.
        res["peak_mem_gb"] = round(device_peak / 1e9, 2)
        res["active_mem_gb"] = round(pol.engine.ctx.device_allocated() / 1e9, 2)
        res["memory"] = engine_memory(pol.engine, device_peak)
        timed = slice(args.warmup, None)
        res["chunks_per_s"] = round(1000 / res["mean_ms"], 3)
        for k, v in splits.items():
            res[k.replace("_ms", "_median_ms")] = round(statistics.median(v[timed]), 2)
        image_tokens = args.cams * pol.engine.patches
        res.update(
            {"framework": "metal-engine", "dtype": "bfloat16", "steps": args.steps, "cams": args.cams,
             "horizon": pol.model.cfg.action_horizon, "boundary": args.boundary,
             "boundary_details": "CPU uint8 RGB, text, normalized state and noise to raw CPU actions",
             "seed": args.seed, "prompt_tokens": len(tokens), "prefix_tokens": image_tokens + len(tokens),
             "image_tokens": image_tokens, "action_dim": pol.model.cfg.action_dim,
             "dispatches": len(pol.engine.program(args.cams, len(tokens))),
             "engine_options": dataclasses.asdict(pol.engine.options),
             "metal_library": harness.checkpoint_id(pol.engine.ctx.library_path),
             # The work done, under the names the MLX records use, so scripts/check_claims.py can hold
             # the two to the same settings. The engine implements only these values.
             "num_steps": args.steps, "expert_attention": "split-kv", "expert_linear": None,
             "prefill_quant": None, "quant": None, "token_bucket": 0, "image_keep_ratio": 1.0,
             "discrete_state_input": args.discrete_state_input})
        return f"metal_engine_pi05_bf16_s{args.steps}_c{args.cams}", res


def bench_torch(args) -> tuple[str, dict]:
    """openpi's own PyTorch pi0.5 (vendored) on MPS or CUDA: same weights, inputs and steps as MLX."""
    import torch

    from openpi_mac.config import Pi0Config
    from openpi_mac.tokenizer import PaligemmaTokenizer
    from openpi_mac.torch_policy import load_model
    from openpi_mac.torch_policy import make_observation
    from openpi_mac.torch_policy import sync

    dev = torch.device(args.target)
    cfg = Pi0Config(dtype=args.dtype, attn_impl=args.attn, pytorch_compile_mode=args.torch_compile)
    if args.horizon is not None:
        cfg = dataclasses.replace(cfg, action_horizon=args.horizon)
    model = load_model(cfg, checkpoint=(args.checkpoint or CHECKPOINT_DIR) / "model.safetensors", device=dev)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=cfg.action_horizon)
    obs = make_observation(images, PROMPT, state, tok, dev, discrete_state_input=args.discrete_state_input)
    nz = torch.from_numpy(noise).to(dev)

    def run():
        model.sample_actions(dev, obs, noise=nz, num_steps=args.steps)
        sync(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res = harness.time_it(run, warmup=args.warmup, iters=args.iters)
    if dev.type == "mps":
        res["mps_current_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
        res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        # MPS keeps no peak counter; the driver's allocation after timing is its high-water mark.
        res["peak_mem_gb"], res["active_mem_gb"] = res["mps_driver_gb"], res["mps_current_gb"]
        res["memory"] = {"source": "torch-mps", **(harness.process_footprint() or {})}
    else:
        res["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["peak_mem_gb"] = res["cuda_peak_gb"]
        res["active_mem_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        res["gpu"] = torch.cuda.get_device_name()
    res.update(prompt_tokens=int(obs.tokenized_prompt_mask.sum()), boundary="device-prepared observation and noise to synchronized device actions")
    res.update({"framework": f"torch-{dev.type}", "dtype": args.dtype, "attn": args.attn, "steps": args.steps,
                "cams": args.cams, "compile": args.torch_compile, "torch": torch.__version__,
                "horizon": cfg.action_horizon, "discrete_state_input": cfg.pi05 if args.discrete_state_input is None else args.discrete_state_input})
    name = f"{dev.type}_pi05_{args.dtype}_{args.attn}_s{args.steps}_c{args.cams}"
    return name + (f"_{args.torch_compile}" if args.torch_compile else ""), res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["mlx", "mps", "cuda"])
    add_mlx_args(ap)
    ap.add_argument("--checkpoint", type=Path, help="model directory (default: cached pi05_base)")
    ap.add_argument("--cams", type=int, choices=[1, 2, 3], default=3)
    ap.add_argument("--horizon", type=int, help="action horizon (50 for the base checkpoint, 10 for LIBERO)")
    ap.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, default=None,
                    help="include discretized state in the prompt (disable for LIBERO)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--torch-compile", default=None, help="torch.compile mode, e.g. max-autotune (openpi's default)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--idle-before", type=float, default=0, help="seconds to stay idle first (cold run)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--boundary", choices=["end-to-end", "prepared"], default="end-to-end")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--pipeline", action="store_true", help="submit the next observation's ANE frames one chunk ahead")
    ap.add_argument("--out", type=Path, help="JSONL output path (default: results/bench.jsonl)")
    args = parse_mlx_args(ap)
    if args.fast and args.target != "mlx":
        ap.error("--fast requires the MLX target")
    if args.horizon is not None and args.horizon < 1:
        ap.error("--horizon must be positive")
    if args.boundary == "prepared" and (args.target != "mlx" or args.vision != "mlx" or args.ane_gemma
                                        or args.engine != "mlx"):
        ap.error("prepared boundary requires MLX-only inference")
    if args.steps < 1 or args.warmup < 0 or args.iters < 1:
        ap.error("steps and timed calls must be positive, and warmups nonnegative")
    if args.pipeline and (args.target != "mlx" or args.vision != "ane"):
        ap.error("--pipeline requires the MLX policy with --vision ane")
    if args.ane_cameras is not None and (args.vision != "ane" or args.ane_cameras < 1):
        ap.error("--ane-cameras requires --vision ane and a positive count")
    if args.idle_before:
        time.sleep(args.idle_before)
    before = harness.system_snapshot()
    name, res = {"mlx": bench_mlx, "mps": bench_torch, "cuda": bench_torch}[args.target](args)
    if args.idle_before:
        res["cold_after_idle_s"] = args.idle_before
    after = harness.system_snapshot()
    checkpoint = MLX_CKPT if args.target == "mlx" and args.dtype == "bfloat16" else CHECKPOINT_DIR
    res.update(checkpoint=harness.checkpoint_id(args.checkpoint or checkpoint), input_seed=args.seed, noise_seed=args.seed,
               round=args.round, attempt=args.attempt, image_shape=[224, 224, 3])
    harness.record(name + (f"_{args.tag}" if args.tag else ""), res, before, after, out=args.out)


if __name__ == "__main__":
    main()
