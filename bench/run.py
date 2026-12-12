"""Benchmarks. Every run records a system snapshot, git commit and versions (bench/harness.py).

  uv run python bench/run.py mlx --steps 10 --cams 3
  uv run python bench/run.py mlx --fuse --quant expert:8
  uv run python bench/run.py mps --dtype bfloat16 --attn sdpa
  uv run python bench/run.py cuda --attn sdpa [--torch-compile max-autotune]   (Linux/WSL + NVIDIA)
  uv run python bench/run.py train-mlx --lora      (see openpi_mac.mlx_pi.train)
  <other venv>/bin/python bench/pi0mlx_bench.py   (tokimoa/pi0-mlx baseline)

Add --idle-before 120 for the cold (post-idle) thermal check.
"""

from __future__ import annotations

import argparse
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

MLX_CKPT = Path("~/.cache/openpi-mac/pi05_base_mlx_bf16").expanduser()


def mlx_checkpoint(args) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint).expanduser()
    return MLX_CKPT if args.dtype == "bfloat16" else Path("~/.cache/openpi-mac/pi05_base").expanduser()


def build_policy(args, *, action_horizon=None, discrete_state_input=None):
    """MLX policy from CLI args; shared by the benchmark and bench/fidelity.py."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.mlx_pi.runtime import fuse_projections
    from openpi_mac.mlx_pi.runtime import kn_layout
    from openpi_mac.mlx_pi.runtime import quantize

    model = load_pretrained(mlx_checkpoint(args), dtype=args.dtype, action_horizon=action_horizon)
    if args.fuse:
        fuse_projections(model, parts=tuple(args.fuse.split("+")))
    if args.quant:
        scope, bits = args.quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    if args.kn:
        kn_layout(model, parts=tuple(p for p in args.kn.split("+") if p != "vlm" or args.prefill_quant is None))
    ane_model = args.ane_model if args.vision == "ane" else None
    return Policy(model, cfg=PolicyConfig(
        num_steps=args.steps, compile=not args.no_compile, token_bucket=args.bucket,
        discrete_state_input=discrete_state_input,
        expert_attention=args.expert_attention, siglip_pad_heads=args.siglip_pad_heads,
        siglip_gelu_fp32=args.siglip_gelu_fp32,
        fused_vlm_norm=args.fused_vlm_norm, fused_expert_residual=args.fused_expert_residual, evaluation=args.evaluation,
        prefill_quant=args.prefill_quant, prefill_calibration=args.prefill_calibration, smooth_alpha=args.smooth_alpha,
        ane_model=ane_model, ane_cameras=args.ane_cameras, ane_gemma=args.ane_gemma,
    ))


def bench_mlx(args) -> tuple[str, dict]:
    import mlx.core as mx

    pol = build_policy(args, action_horizon=args.horizon, discrete_state_input=args.discrete_state_input)
    images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=pol.model.cfg.action_horizon)
    tokens, key_mask, length, st = pol._prepare_prompt(len(images), PROMPT, state)
    image_tokens = len(images) * pol.model.cfg.vision.num_patches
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
    res["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    res["active_mem_gb"] = round(mx.get_active_memory() / 1e9, 2)
    res.update(
        {"framework": "mlx", "dtype": args.dtype, "steps": args.steps, "cams": args.cams, "fuse": args.fuse,
         "quant": args.quant, "kn": args.kn,
         "compile": not args.no_compile, "token_bucket": args.bucket,
         "horizon": pol.model.cfg.action_horizon, "boundary": args.boundary, "checkpoint": str(mlx_checkpoint(args)),
         "seed": args.seed, "prompt_tokens": prefix_tokens - image_tokens, "prefix_tokens": prefix_tokens,
         "stored_prefix_tokens": tokens.shape[-1] + image_tokens, "action_dim": pol.model.cfg.action_dim,
         **dataclasses.asdict(pol.cfg)}
    )
    name = f"mlx_pi05_{args.dtype}_s{args.steps}_c{args.cams}" + (f"_fuse{args.fuse.replace('+', '')}" if args.fuse else "") + (
        f"_q{args.quant.replace(':', '')}" if args.quant else ""
    ) + (f"_kn{args.kn.replace('+', '')}" if args.kn else "")
    if args.prefill_calibration:
        res["calibration_sha256"] = hashlib.sha256(Path(args.prefill_calibration).read_bytes()).hexdigest()
    if args.vision == "ane":
        name += f"_ane{args.ane_cameras or 'all'}" + ("_pipeline" if args.pipeline else "")
        res.update({"vision": "ane", "ane_cameras": args.ane_cameras, "ane_model": str(args.ane_model),
                    "pipeline": args.pipeline})
    if args.ane_gemma:
        name += "_gemma-ane"
        res["ane_gemma"] = str(args.ane_gemma)
    return name, res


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
    model = load_model(cfg, device=dev)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    images, state, noise = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=cfg.action_horizon)
    obs = make_observation(images, PROMPT, state, tok, dev)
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
    else:
        res["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["gpu"] = torch.cuda.get_device_name()
    res.update({"framework": f"torch-{dev.type}", "dtype": args.dtype, "attn": args.attn, "steps": args.steps,
                "cams": args.cams, "compile": args.torch_compile, "torch": torch.__version__,
                "horizon": cfg.action_horizon})
    name = f"{dev.type}_pi05_{args.dtype}_{args.attn}_s{args.steps}_c{args.cams}"
    return name + (f"_{args.torch_compile}" if args.torch_compile else ""), res


def add_mlx_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--checkpoint", help="MLX checkpoint directory or safetensors (default: pi05_base)")
    ap.add_argument("--dtype", default="bfloat16")
    from openpi_mac.mlx_pi.prefill_quant import add_prefill_quant_args

    add_prefill_quant_args(ap)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="seed for the fixed observation and noise")
    ap.add_argument("--fuse", nargs="?", const="vlm+expert", default=None,
                    help="fuse q/k/v and gate/up: 'expert', 'vlm' or 'vlm+expert' (bare flag)")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--kn", nargs="?", const="expert", default=None,
                    help="[K, N] weight layout for thin GEMMs: 'expert' (bare flag) or 'vlm+expert'")
    ap.add_argument("--bucket", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--expert-attention", choices=["plain", "packed", "split-kv"], default="plain",
                    help="pack expert heads that share one K/V head and mask into one query matrix")
    ap.add_argument("--siglip-pad-heads", action="store_true", help="pad SigLIP's 72-wide heads to 96 for SDPA")
    ap.add_argument("--siglip-bf16-gelu", dest="siglip_gelu_fp32", action="store_false",
                    help="evaluate SigLIP's GELU in bf16 (the LIBERO run's numerics) instead of float32")
    ap.add_argument("--fused-vlm-norm", action="store_true")
    ap.add_argument("--fused-expert-residual", action="store_true", help="fuse the gated residual with expert adaRMS")
    ap.add_argument("--evaluation", choices=["separate", "overlap"], default="separate")
    from openpi_mac.ane.export import DEFAULT_MODEL

    ap.add_argument("--vision", choices=["mlx", "ane"], default="mlx")
    ap.add_argument("--ane-model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--ane-cameras", type=int, help="number of cameras to offload (default: all)")
    ap.add_argument("--ane-gemma", type=Path, help="directory of Core ML Gemma MLP channel blocks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["mlx", "mps", "cuda"])
    add_mlx_args(ap)
    ap.add_argument("--cams", type=int, default=3)
    ap.add_argument("--horizon", type=int, help="action horizon (50 for the base checkpoint, 10 for LIBERO)")
    ap.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, default=None,
                    help="include discretized state in the MLX prompt (disable for LIBERO)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--torch-compile", default=None, help="torch.compile mode, e.g. max-autotune (openpi's default)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--idle-before", type=float, default=0, help="seconds to stay idle first (cold run)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--boundary", choices=["end-to-end", "prepared"], default="end-to-end")
    ap.add_argument("--pipeline", action="store_true", help="submit the next observation's ANE frames one chunk ahead")
    ap.add_argument("--out", type=Path, help="JSONL output path (default: results/bench.jsonl)")
    args = ap.parse_args()
    if args.horizon is not None and args.horizon < 1:
        ap.error("--horizon must be positive")
    if args.target != "mlx" and args.discrete_state_input is not None:
        ap.error("--discrete-state-input is only supported for MLX")
    if args.boundary == "prepared" and (args.target != "mlx" or args.vision != "mlx" or args.ane_gemma):
        ap.error("prepared boundary requires MLX-only inference")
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
    harness.record(name + (f"_{args.tag}" if args.tag else ""), res, before, after, out=args.out)


if __name__ == "__main__":
    main()
