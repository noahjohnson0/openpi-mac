"""Inference options shared by serving, evaluation, and timing tools."""

import argparse
from pathlib import Path

from openpi_mac.config import DATA_HOME


def add_mlx_args(ap: argparse.ArgumentParser) -> None:
    parts = ("vlm", "expert", "vlm+expert", "expert+vlm")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--fuse", nargs="?", const="vlm+expert", choices=parts, default=None,
                    help="fuse q/k/v and gate/up: 'expert', 'vlm' or 'vlm+expert' (bare flag)")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--kn", nargs="?", const="expert", choices=parts, default=None,
                    help="[K, N] weight layout for thin GEMMs: 'expert' (bare flag) or 'vlm+expert'")
    ap.add_argument("--bucket", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--expert-attention", choices=["plain", "packed"], default="plain",
                    help="pack expert heads that share one K/V head and mask into one query matrix")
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


def policy_from_options(model, args, discrete_state_input=None):
    from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, fuse_projections, kn_layout, quantize

    parts = set(args.kn.split("+")) if args.kn else set()
    if args.quant:
        scope = args.quant.split(":")[0]
        if parts and (scope == "all" or parts.intersection(scope.split("+"))):
            raise ValueError("KN layout and quantization overlap")
    if args.fuse:
        fuse_projections(model, parts=tuple(args.fuse.split("+")))
    if args.quant:
        scope, bits = args.quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    if args.kn:
        if not kn_layout(model, parts=tuple(args.kn.split("+"))):
            raise ValueError("no projections changed to KN layout")
    if args.ane_cameras is not None and args.vision != "ane":
        raise ValueError("--ane-cameras requires --vision ane")
    ane_model = args.ane_model if args.vision == "ane" else None
    return Policy(model, cfg=PolicyConfig(
        num_steps=args.steps, compile=not args.no_compile, token_bucket=args.bucket,
        discrete_state_input=discrete_state_input,
        expert_attention=args.expert_attention, siglip_pad_heads=args.siglip_pad_heads,
        siglip_gelu_fp32=args.siglip_gelu_fp32,
        fused_vlm_norm=args.fused_vlm_norm, fused_expert_residual=args.fused_expert_residual, evaluation=args.evaluation,
        ane_model=ane_model, ane_cameras=args.ane_cameras, ane_gemma=args.ane_gemma,
    ))


def inference_arguments(args):
    """Serialize all effective settings for a child server and its run record."""
    result = []
    for name in ("dtype", "steps", "fuse", "quant", "kn", "bucket", "expert_attention", "evaluation",
                 "vision", "ane_model", "ane_cameras", "ane_gemma"):
        value = getattr(args, name)
        if value is not None:
            result.extend(["--" + name.replace("_", "-"), str(value)])
    for name in ("no_compile", "siglip_pad_heads", "fused_vlm_norm", "fused_expert_residual"):
        if getattr(args, name):
            result.append("--" + name.replace("_", "-"))
    if not args.siglip_gelu_fp32:
        result.append("--siglip-bf16-gelu")
    return result
