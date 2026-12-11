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
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

from openpi_mac.sample import PROMPT  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402

MLX_CKPT = Path("~/.cache/openpi-mac/pi05_base_mlx_bf16").expanduser()


def build_policy(args, *, action_horizon=None, discrete_state_input=None):
    """MLX policy from CLI args; shared by the benchmark and bench/fidelity.py."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.mlx_pi.runtime import fuse_projections
    from openpi_mac.mlx_pi.runtime import kn_layout
    from openpi_mac.mlx_pi.runtime import pad_expert_gemms
    from openpi_mac.mlx_pi.runtime import quantize

    src = MLX_CKPT if args.dtype == "bfloat16" else Path("~/.cache/openpi-mac/pi05_base").expanduser()
    model = load_pretrained(src, dtype=args.dtype, action_horizon=action_horizon)
    if args.fuse:
        fuse_projections(model, parts=tuple(args.fuse.split("+")))
    if args.quant:
        scope, bits = args.quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    if args.kn_projections and not args.kn:
        raise ValueError("--kn-projections requires --kn")
    if args.kn:
        parts = tuple(args.kn.split("+"))
        projections = tuple(args.kn_projections.split("+")) if args.kn_projections else None
        if projections and "expert" in parts:
            count = kn_layout(model, parts=("expert",), projections=projections)
            other_parts = tuple(p for p in parts if p != "expert")
            if other_parts:
                kn_layout(model, parts=other_parts)
        else:
            count = kn_layout(model, parts=parts, projections=projections)
        if args.kn_projections and not count:
            raise ValueError(f"no float projections matched --kn-projections {args.kn_projections!r}")
    if args.expert_gemm_rows is not None:
        pad_expert_gemms(model, args.expert_gemm_rows)
    return Policy(model, cfg=PolicyConfig(
        num_steps=args.steps, compile=not args.no_compile, token_bucket=args.bucket,
        discrete_state_input=discrete_state_input, vlm_attention=args.vlm_attention,
        expert_attention=args.expert_attention, siglip_pad_heads=args.siglip_pad_heads,
        fused_vlm_norm=args.fused_vlm_norm, fused_expert_norm=args.fused_expert_norm,
        fused_expert_residual=args.fused_expert_residual, update_kv=args.update_kv, evaluation=args.evaluation,
    ))


def bench_mlx(args) -> tuple[str, dict]:
    import mlx.core as mx

    pol = build_policy(args, action_horizon=args.horizon, discrete_state_input=args.discrete_state_input)
    images, state, noise = fixed_inputs(cams=args.cams, action_horizon=pol.model.cfg.action_horizon)
    splits: dict[str, list[float]] = {}

    def run():
        pol(images, PROMPT, state, noise)
        for k, value in pol.last_timing.items():
            splits.setdefault(k, []).append(value)

    mx.reset_peak_memory()
    res = harness.time_it(run, warmup=args.warmup, iters=args.iters)
    timed = slice(args.warmup, None)
    for k, v in splits.items():
        res[k.replace("_ms", "_median_ms")] = round(statistics.median(v[timed]), 2)
    res["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    res["active_mem_gb"] = round(mx.get_active_memory() / 1e9, 2)
    res.update(
        {"framework": "mlx", "dtype": args.dtype, "steps": args.steps, "cams": args.cams, "fuse": args.fuse,
         "quant": args.quant, "kn": args.kn, "kn_projections": args.kn_projections,
         "expert_gemm_rows": args.expert_gemm_rows, "compile": not args.no_compile, "token_bucket": args.bucket,
         "horizon": pol.model.cfg.action_horizon, **dataclasses.asdict(pol.cfg)}
    )
    name = f"mlx_pi05_{args.dtype}_s{args.steps}_c{args.cams}" + (f"_fuse{args.fuse.replace('+', '')}" if args.fuse else "") + (
        f"_q{args.quant.replace(':', '')}" if args.quant else ""
    ) + (f"_kn{args.kn.replace('+', '')}" if args.kn else "")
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
    images, state, noise = fixed_inputs(cams=args.cams, action_horizon=cfg.action_horizon)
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
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--fuse", nargs="?", const="vlm+expert", default=None,
                    help="fuse projections in any combination of 'expert', 'vlm' and 'vision'")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--kn", nargs="?", const="expert", default=None,
                    help="[K, N] weight layout for thin GEMMs: 'expert' (bare flag) or 'vlm+expert'")
    ap.add_argument("--kn-projections",
                    help="plus-separated projection names to convert with --kn (expert only if both parts are used)")
    ap.add_argument("--expert-gemm-rows", type=int, help="pad expert projections to at least this many GEMM rows")
    ap.add_argument("--bucket", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--vlm-attention", choices=["plain", "packed", "fused"], default="plain")
    ap.add_argument("--expert-attention", choices=["plain", "packed", "fused", "segmented"], default="plain")
    ap.add_argument("--siglip-pad-heads", action="store_true", help="pad SigLIP's 72-wide heads to 96 for SDPA")
    ap.add_argument("--fused-vlm-norm", action="store_true")
    ap.add_argument("--fused-expert-norm", action="store_true")
    ap.add_argument("--fused-expert-residual", action="store_true", help="fuse the gated residual with expert adaRMS")
    ap.add_argument("--update-kv", nargs="?", const="static", choices=["static", "dynamic"],
                    help="allocate suffix space once and replace it with static or dynamic slice updates")
    ap.add_argument("--evaluation", choices=["separate", "overlap", "joint"], default="separate")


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
    ap.add_argument("--out", type=Path, help="JSONL output path (default: results/bench.jsonl)")
    args = ap.parse_args()
    if args.horizon is not None and args.horizon < 1:
        ap.error("--horizon must be positive")
    if args.target != "mlx" and args.discrete_state_input is not None:
        ap.error("--discrete-state-input is only supported for MLX")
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
