"""Inference options shared by serving, evaluation, and timing tools."""

import argparse
from pathlib import Path
from typing import get_args

from openpi_mac.config import DATA_HOME
from openpi_mac.mlx_pi.expert_linear import ExpertLinear
from openpi_mac.mlx_pi.prefill_quant import add_prefill_quant_args


def add_mlx_args(ap: argparse.ArgumentParser) -> None:
    parts = ("vlm", "expert", "vlm+expert", "expert+vlm")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--fuse", nargs="?", const="vlm+expert", choices=parts, default=None,
                    help="fuse q/k/v and gate/up: 'expert', 'vlm' or 'vlm+expert' (bare flag)")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--expert-linear", choices=get_args(ExpertLinear),
                    help="action expert projection implementation (default: bf16 MLX)")
    ap.add_argument("--kn", nargs="?", const="expert", choices=parts, default=None,
                    help="[K, N] weight layout for thin GEMMs: 'expert' (bare flag) or 'vlm+expert'")
    ap.add_argument("--adapter", type=Path, help="merge a trainer LoRA checkpoint file or directory before tuning")
    ap.add_argument("--bucket", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--tuned", action="store_true", help="use the tuned MLX inference preset")
    ap.add_argument("--fast", action="store_true",
                    help="approximate LIBERO preset: one step, 75%% image tokens, oMLX affine8 expert")
    ap.add_argument("--expert-attention", choices=["plain", "packed", "split-kv"],
                    help="expert attention layout (default: plain, or packed with --tuned)")
    add_prefill_quant_args(ap)
    ap.add_argument("--hadamard-down", action="store_true",
                    help="rotate Gemma down inputs and weights before grouped INT8")
    ap.add_argument("--image-keep-ratio", type=float, default=1.0,
                    help="fraction of SigLIP image tokens retained per camera in Gemma")
    ap.add_argument("--siglip-pad-heads", action="store_true", help="pad SigLIP's 72-wide heads to 96 for SDPA")
    ap.add_argument("--siglip-bf16-gelu", dest="siglip_gelu_fp32", action="store_false",
                    help="evaluate SigLIP GELU in the encoder dtype (bf16 in the historical LIBERO run)")
    ap.add_argument("--fused-vlm-norm", action="store_true")
    ap.add_argument("--fused-expert-residual", action="store_true", help="fuse the gated residual with expert adaRMS")
    ap.add_argument("--evaluation", choices=["separate", "overlap"], default="separate")
    ap.add_argument("--vision", choices=["mlx", "ane"], default="mlx")
    ap.add_argument("--ane-model", type=Path, default=DATA_HOME / "ane/pi05_base_siglip.mlpackage")
    ap.add_argument("--ane-cameras", type=int, help="number of cameras to offload (default: all)")
    ap.add_argument("--ane-gemma", type=Path, help="directory of Core ML Gemma MLP channel blocks")
    ap.add_argument("--engine", choices=["mlx", "metal"], default="mlx",
                    help="metal: the standalone Metal engine (BF16 π0.5, numerics of --tuned; native/metal_engine)")
    ap.add_argument("--engine-option", action="append", metavar="NAME=VALUE",
                    help="override one Metal engine option for an A/B run (openpi_mac/metal_engine/options.py)")


def parse_mlx_args(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    """Resolve the fast preset before model loading or serializing benchmark settings."""
    settings = {
        "dtype": "bfloat16", "steps": 1, "tuned": True,
        "expert_attention": "split-kv", "expert_linear": "omlx-affine8",
        "prefill_quant": "metal-int8", "smooth_alpha": 0.5, "image_keep_ratio": 0.75,
        "fuse": None, "quant": None, "kn": None, "hadamard_down": False, "no_compile": False,
        "vision": "mlx", "ane_cameras": None, "ane_gemma": None,
    }
    # argparse keeps pre-existing namespace values when an option is omitted.
    unset = object()
    args = parser.parse_args(argv, namespace=argparse.Namespace(**dict.fromkeys(settings, unset)))
    if args.fast and args.prefill_calibration is None:
        parser.error("--fast requires --prefill-calibration")
    for name, value in settings.items():
        supplied = getattr(args, name)
        if args.fast:
            if supplied is not unset and supplied != value:
                parser.error(f"--fast conflicts with --{name.replace('_', '-')}")
            setattr(args, name, value)
        elif supplied is unset:
            setattr(args, name, parser.get_default(name))
    if args.engine == "metal" and (args.fast or args.prefill_quant or args.quant or args.adapter
                                   or args.expert_linear or args.vision != "mlx" or args.image_keep_ratio != 1.0
                                   or args.dtype != "bfloat16"):
        parser.error("--engine metal runs the BF16 model without quantization, adapters, ANE or token pruning")
    if args.engine_option and args.engine != "metal":
        parser.error("--engine-option requires --engine metal")
    if args.engine == "metal":
        from openpi_mac.metal_engine.options import EngineOptions

        try:
            EngineOptions.parse(args.engine_option)
        except ValueError as error:
            parser.error(str(error))
        if args.hadamard_down or args.fuse or args.kn or args.ane_gemma or args.ane_cameras is not None \
                or args.expert_attention not in (None, "split-kv"):
            parser.error("--engine metal has one implementation: split-KV expert attention, no --hadamard-down, "
                         "--fuse, --kn or ANE options")
        # Run records serialize these arguments: state what the engine computes, not the MLX defaults.
        args.expert_attention, args.siglip_gelu_fp32, args.bucket = "split-kv", False, 0
    return args


def policy_from_options(model, args, discrete_state_input=None, *, lerobot_preprocessing=False, adapter=None):
    from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, fuse_projections, kn_layout, quantize

    if (adapter := adapter or args.adapter) is not None:
        from openpi_mac.mlx_pi.lora import load_adapter, merge_adapters

        if args.vision == "ane" or args.ane_gemma:
            raise ValueError("Use a merged checkpoint to export matching ANE models before serving an adapter")
        horizon = model.cfg.action_horizon
        trained_state_input = load_adapter(model, adapter)
        if model.cfg.action_horizon != horizon:
            raise ValueError("adapter horizon does not match the policy configuration")
        if discrete_state_input is None:
            discrete_state_input = trained_state_input
        elif trained_state_input is not None and trained_state_input != discrete_state_input:
            raise ValueError("adapter state token mode does not match the policy configuration")
        merge_adapters(model)

    fuse = args.fuse or ("expert" if args.tuned else None)
    kn = args.kn or ("vlm" if args.tuned and not args.prefill_quant else None)
    parts = tuple(part for part in kn.split("+") if part != "vlm" or not args.prefill_quant) if kn else ()
    if args.expert_linear and ("expert" in parts or args.quant and args.quant.split(":")[0] in ("all", "expert")):
        raise ValueError("--expert-linear overlaps with --kn or --quant on expert projections")
    if args.quant:
        scope = args.quant.split(":")[0]
        if parts and (scope == "all" or set(parts).intersection(scope.split("+"))):
            raise ValueError("KN layout and quantization overlap")
    if fuse:
        fuse_projections(model, parts=tuple(fuse.split("+")))
    if args.quant:
        scope, bits = args.quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    if parts and not kn_layout(model, parts=parts):
        raise ValueError("no projections changed to KN layout")
    if args.ane_cameras is not None and args.vision != "ane":
        raise ValueError("--ane-cameras requires --vision ane")
    ane_model = args.ane_model if args.vision == "ane" else None
    return Policy(model, cfg=PolicyConfig(
        num_steps=args.steps, compile=not args.no_compile, token_bucket=0 if args.tuned else args.bucket,
        discrete_state_input=discrete_state_input, lerobot_preprocessing=lerobot_preprocessing,
        expert_attention=args.expert_attention or ("packed" if args.tuned else "plain"),
        expert_linear=args.expert_linear,
        siglip_pad_heads=args.tuned or args.siglip_pad_heads, image_keep_ratio=args.image_keep_ratio,
        siglip_gelu_fp32=args.siglip_gelu_fp32 and not args.tuned,
        fused_vlm_norm=args.tuned or args.fused_vlm_norm,
        fused_expert_residual=args.tuned or args.fused_expert_residual,
        evaluation="overlap" if args.tuned else args.evaluation,
        prefill_quant=args.prefill_quant, prefill_calibration=args.prefill_calibration, smooth_alpha=args.smooth_alpha,
        hadamard_down=args.hadamard_down,
        ane_model=ane_model, ane_cameras=args.ane_cameras, ane_gemma=args.ane_gemma,
    ))


def inference_arguments(args):
    """Serialize all effective settings for a child server and its run record."""
    result = []
    for name in ("dtype", "steps", "fuse", "quant", "kn", "adapter", "bucket", "expert_attention", "evaluation",
                 "vision", "ane_model", "ane_cameras", "ane_gemma",
                 "prefill_quant", "prefill_calibration", "smooth_alpha", "image_keep_ratio", "expert_linear"):
        value = getattr(args, name)
        if value is not None:
            result.extend(["--" + name.replace("_", "-"), str(value)])
    for name in ("no_compile", "siglip_pad_heads", "fused_vlm_norm", "fused_expert_residual", "tuned", "hadamard_down"):
        if getattr(args, name):
            result.append("--" + name.replace("_", "-"))
    if not args.siglip_gelu_fp32:
        result.append("--siglip-bf16-gelu")
    if getattr(args, "engine", "mlx") != "mlx":
        result.extend(["--engine", args.engine])
        for item in getattr(args, "engine_option", None) or ():
            result.extend(["--engine-option", item])
    return result
