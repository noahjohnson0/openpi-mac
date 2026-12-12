"""Compare synchronous vision splits with variants alternating each iteration."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import statistics
import time

import harness
from openpi_mac.ane.export import DEFAULT_MODEL
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import PolicyConfig
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from run import MLX_CKPT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ane-model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--ane-gemma", type=Path, help="compare the Gemma split with and without a SigLIP split")
    ap.add_argument("--cams", type=int, choices=(2, 3), default=3)
    ap.add_argument("--rounds", type=int, default=3, help="official rounds required")
    ap.add_argument("--attempts", type=int, default=9)
    ap.add_argument("--idle-before", type=int, default=7)
    ap.add_argument("--wait-idle", type=float, default=0, help="seconds to recheck the contention gate before timing")
    ap.add_argument("--out", type=Path, default=Path(".scratch/ane-ab.jsonl"))
    args = ap.parse_args()

    with ExitStack() as resources:
        benchmark(args, resources)


def benchmark(args, resources):
    model = load_pretrained(MLX_CKPT)

    def make_policy(cfg=None):
        result = Policy(model, cfg=cfg)
        resources.callback(result.close)
        return result

    images, state, noise = fixed_inputs(cams=args.cams)
    policies = {"gpu": make_policy()}
    for n_ane in range(1, args.cams if args.ane_gemma is None else 2):
        policies[f"ane{n_ane}"] = make_policy(PolicyConfig(ane_model=args.ane_model, ane_cameras=n_ane))
    if args.ane_gemma is not None:
        for tag, package in (("gemma-ane", None), ("ane1-gemma-ane", args.ane_model)):
            policies[tag] = make_policy(PolicyConfig(
                ane_model=package, ane_cameras=1 if package else None, ane_gemma=args.ane_gemma,
            ))
        pixels, tokens, *_ = policies["gpu"].prepare(images, PROMPT, state)
        total = len(pixels) * model.cfg.vision.num_patches + tokens.shape[1]
        if total != policies["gemma-ane"]._gemma.tokens:
            raise ValueError(f"this benchmark needs a Gemma ANE export for {total} prefix tokens")
    checkpoint = harness.checkpoint_id(MLX_CKPT)
    text_tokens = int(policies["gpu"].tok.tokenize(PROMPT, state)[1].sum())
    variants = list(policies.items())
    warmup, iters = 5, 30
    n = len(policies)
    official = 0
    for attempt in range(args.attempts):
        time.sleep(args.idle_before)
        before = harness.system_snapshot()
        deadline = time.monotonic() + args.wait_idle
        while before["contended"] and time.monotonic() < deadline:
            time.sleep(max(0, min(3, deadline - time.monotonic())))
            before = harness.system_snapshot()
        times = [[] for _ in policies]
        splits = [[] for _ in policies]
        for step in range(warmup + iters):
            # Rotate which variant runs first so adjacent policy switches and clock changes
            # are shared across the variants.
            for j in range(n):
                i = (attempt + step + j) % n
                _, policy = variants[i]
                start = time.perf_counter()
                policy(images, PROMPT, state, noise)
                elapsed = (time.perf_counter() - start) * 1000
                if step >= warmup:
                    times[i].append(elapsed)
                    splits[i].append(policy.last_timing)
        after = harness.system_snapshot()
        all_official = True
        for i, samples in enumerate(times):
            res = harness.timing_stats(samples, warmup)
            res["chunks_per_s"] = round(1000 / res["mean_ms"], 3)
            for key in ("prefill", "denoise", "prep"):
                res[f"{key}_median_ms"] = round(statistics.median(x[f"{key}_ms"] for x in splits[i]), 2)
            suffix, policy = variants[i]
            res.update({"round": attempt + 1, "dtype": "bfloat16", "cams": args.cams, "steps": 10,
                        "checkpoint": checkpoint, "input_seed": 0, "noise_seed": 0, "prompt_tokens": text_tokens,
                        "image_shape": [224, 224, 3], "boundary": "CPU uint8 RGB and text to raw CPU actions",
                        "horizon": model.cfg.action_horizon, "siglip_gelu_fp32": policy.cfg.siglip_gelu_fp32,
                        "ane_model": str(policy.cfg.ane_model or ""), "ane_cameras": policy.cfg.ane_cameras, "ane_gemma": str(policy.cfg.ane_gemma or ""),
                        "interleave": "iteration", "token_bucket": 32})
            rec = harness.record(f"mlx_pi05_bfloat16_s10_c{args.cams}_{suffix}", res, before, after, out=args.out)
            all_official &= rec["label"] == "official"
        official += all_official
        if official == args.rounds:
            return
    raise SystemExit(f"{official}/{args.rounds} official rounds")


if __name__ == "__main__":
    main()
