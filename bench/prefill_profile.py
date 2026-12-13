"""Time independent stages of the compiled MLX prefill under the GPU lock."""

import argparse
from contextlib import closing
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

import harness
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.inference_options import add_mlx_args, parse_mlx_args
from openpi_mac.sample import PROMPT, fixed_inputs
from run import MLX_CKPT, adapter_id, build_policy


def stages(policy, pixels, tokens, mask, serial):
    def image_encode(x):
        if serial:
            return mx.concatenate([policy._encode(x[i:i + 1]) for i in range(len(x))], axis=0)
        return policy._encode(x)

    features, language = policy._encode(pixels), policy._embed_language(tokens)
    mx.eval(pixels, tokens, mask, features, language)
    return {
        "siglip": (image_encode, (pixels,)),
        "token_embed": (policy._embed_language, (tokens,)),
        "gemma_prefix": (policy._prefill_features, (features, language, mask)),
        "prefill": (policy._prefill, (pixels, tokens, mask)),
    }


def varied_states(policy, pixels, state_dim, seed):
    cases = []
    for offset in range(1, 31):
        state_seed = seed + offset
        state = np.random.default_rng(state_seed).uniform(-1, 1, state_dim).astype(np.float32)
        tokens, mask, _, _ = policy._prepare_prompt(len(pixels), PROMPT, state)
        actual = int(policy.tok.tokenize(PROMPT, state)[1].sum())
        cases.append((state_seed, actual, (pixels, tokens, mask)))
    mx.eval([case[2] for case in cases])
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mlx_args(parser)
    parser.add_argument("--checkpoint", type=Path, default=MLX_CKPT)
    parser.add_argument("--cams", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--state-dim", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--serial-vision", action="store_true", help="run the isolated SigLIP stage camera by camera")
    parser.add_argument("--stage", action="append", choices=("siglip", "token_embed", "gemma_prefix", "prefill"))
    parser.add_argument("--vary-state", action="store_true", help="time a sequence of discretized states after warmup")
    parser.add_argument("--tag", default="profile")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--idle-before", type=float, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parse_mlx_args(parser)
    if args.vary_state and args.stage != ["prefill"]:
        parser.error("--vary-state requires --stage prefill")
    if args.vision != "mlx" or args.ane_gemma or args.image_keep_ratio != 1:
        parser.error("the stage profile requires MLX prefill with full image retention")

    images, state, _ = fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=args.horizon, state_dim=args.state_dim)
    with closing(build_policy(args, action_horizon=args.horizon, discrete_state_input=True)) as policy:
        pixels, tokens, mask, _, _ = policy.prepare(images, PROMPT, state)
        prompt_tokens = int(policy.tok.tokenize(PROMPT, state)[1].sum())
        info = {
            "kind": "component profile", "cams": args.cams, "horizon": args.horizon, "state_dim": args.state_dim, "image_shape": [224, 224, 3],
            "steps": args.steps, "dtype": args.dtype, "compile": not args.no_compile, "checkpoint": harness.checkpoint_id(args.checkpoint),
            "adapter": adapter_id(args.adapter), "tokenizer": harness.checkpoint_id(TOKENIZER_PATH),
            "input_seed": args.seed, "prompt_tokens": prompt_tokens, "stored_prompt_tokens": tokens.shape[-1],
            "siglip_pad_heads": policy.cfg.siglip_pad_heads, "siglip_gelu_fp32": policy.cfg.siglip_gelu_fp32,
            "fused_vlm_norm": policy.cfg.fused_vlm_norm, "kn": args.kn or ("vlm" if args.tuned else None),
            "fuse": args.fuse or ("expert" if args.tuned else None), "token_bucket": policy.cfg.token_bucket,
            "split_prefill": policy.cfg.split_prefill, "fused_prefix_attention": policy.cfg.fused_prefix_attention,
            "round": args.round, "device": str(mx.default_device()),
        }
        cases = varied_states(policy, pixels, args.state_dim, args.seed) if args.vary_state else []
        for name, (stage, inputs) in stages(policy, pixels, tokens, mask, args.serial_vision).items():
            if args.stage and name not in args.stage:
                continue
            graph = mx.compile(stage) if policy.cfg.compile and name != "prefill" else stage
            time.sleep(args.idle_before)
            before = harness.system_snapshot()
            start = time.perf_counter()
            mx.eval(graph(*inputs))
            initial_ms = (time.perf_counter() - start) * 1e3
            if cases:
                for _ in range(5):
                    mx.eval(graph(*inputs))
                samples = []
                for state_seed, length, case in cases:
                    start = time.perf_counter()
                    mx.eval(graph(*case))
                    samples.append({"seed": state_seed, "prompt_tokens": length, "stored_tokens": case[1].shape[-1],
                                    "ms": (time.perf_counter() - start) * 1e3})
                result = harness.timing_stats([sample["ms"] for sample in samples], warmup=5)
                result["state_samples"] = samples
            else:
                result = harness.time_it(lambda: mx.eval(graph(*inputs)))
            after = harness.system_snapshot()
            boundary = {
                "siglip": "device pixels to evaluated image embeddings",
                "token_embed": "device token IDs to evaluated language embeddings",
                "gemma_prefix": "device image and language embeddings to evaluated prefix KV",
                "prefill": "device pixels and token IDs to evaluated prefix KV",
            }[name]
            result.update(info, stage=name, boundary=boundary, first_call_ms=round(initial_ms, 2),
                          serial_vision=args.serial_vision and name == "siglip")
            harness.record(f"prefill_{args.tag}_{name}", result, before, after, out=args.out)


if __name__ == "__main__":
    main()
