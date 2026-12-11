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
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

from openpi_mac.sample import PROMPT  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402

MLX_CKPT = Path("~/.cache/openpi-mac/pi05_base_mlx_bf16").expanduser()


def build_policy(args):
    """MLX policy from CLI args; shared by the benchmark and bench/fidelity.py."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.mlx_pi.runtime import fuse_projections
    from openpi_mac.mlx_pi.runtime import kn_layout
    from openpi_mac.mlx_pi.runtime import quantize

    src = MLX_CKPT if args.dtype == "bfloat16" else Path("~/.cache/openpi-mac/pi05_base").expanduser()
    model = load_pretrained(src, dtype=args.dtype)
    if args.fuse:
        fuse_projections(model, parts=tuple(args.fuse.split("+")))
    if args.quant:
        scope, bits = args.quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    if args.kn:
        kn_layout(model, parts=tuple(args.kn.split("+")))
    ane_model = args.ane_model if args.vision == "ane" else None
    return Policy(model, cfg=PolicyConfig(
        num_steps=args.steps, compile=not args.no_compile, token_bucket=args.bucket,
        ane_model=ane_model, ane_cameras=args.ane_cameras, ane_gemma=args.ane_gemma,
    ))


def bench_mlx(args) -> tuple[str, dict]:
    import mlx.core as mx

    pol = build_policy(args)
    images, state, noise = fixed_inputs(cams=args.cams)
    splits: dict[str, list[float]] = {"prefill_ms": [], "denoise_ms": [], "prep_ms": []}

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
        else:
            pol(images, PROMPT, state, noise)
        for k in splits:
            splits[k].append(pol.last_timing[k])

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
         "quant": args.quant, "kn": args.kn, "compile": not args.no_compile, "token_bucket": args.bucket}
    )
    name = f"mlx_pi05_{args.dtype}_s{args.steps}_c{args.cams}" + (f"_fuse{args.fuse.replace('+', '')}" if args.fuse else "") + (
        f"_q{args.quant.replace(':', '')}" if args.quant else ""
    ) + (f"_kn{args.kn.replace('+', '')}" if args.kn else "")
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
    model = load_model(cfg, device=dev)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    images, state, noise = fixed_inputs(cams=args.cams)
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
                "cams": args.cams, "compile": args.torch_compile, "torch": torch.__version__})
    name = f"{dev.type}_pi05_{args.dtype}_{args.attn}_s{args.steps}_c{args.cams}"
    return name + (f"_{args.torch_compile}" if args.torch_compile else ""), res


def add_mlx_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--fuse", nargs="?", const="vlm+expert", default=None,
                    help="fuse q/k/v and gate/up: 'expert', 'vlm' or 'vlm+expert' (bare flag)")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--kn", nargs="?", const="expert", default=None,
                    help="[K, N] weight layout for thin GEMMs: 'expert' (bare flag) or 'vlm+expert'")
    ap.add_argument("--bucket", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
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
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--torch-compile", default=None, help="torch.compile mode, e.g. max-autotune (openpi's default)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--idle-before", type=int, default=0, help="seconds to stay idle first (cold run)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pipeline", action="store_true", help="submit the next observation's ANE frames one chunk ahead")
    ap.add_argument("--out", type=Path, help="benchmark JSONL destination")
    args = ap.parse_args()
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
