"""Compare synchronous vision splits with variants alternating each iteration."""

from __future__ import annotations

import argparse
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
    ap.add_argument("--cams", type=int, choices=(2, 3), default=3)
    ap.add_argument("--rounds", type=int, default=3, help="official rounds required")
    ap.add_argument("--attempts", type=int, default=9)
    ap.add_argument("--idle-before", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path(".scratch/ane-ab.jsonl"))
    args = ap.parse_args()

    model = load_pretrained(MLX_CKPT)
    policies = [Policy(model)]
    for n_ane in range(1, args.cams):
        policies.append(Policy(model, cfg=PolicyConfig(ane_model=args.ane_model, ane_cameras=n_ane)))
    images, state, noise = fixed_inputs(cams=args.cams)
    warmup, iters = 5, 30
    n = len(policies)
    official = 0
    for attempt in range(args.attempts):
        time.sleep(args.idle_before)
        before = harness.system_snapshot()
        times = [[] for _ in policies]
        splits = [[] for _ in policies]
        for step in range(warmup + iters):
            # Rotate which variant runs first so adjacent policy switches and clock changes
            # are shared across the variants.
            for j in range(n):
                i = (attempt + step + j) % n
                policy = policies[i]
                start = time.perf_counter()
                policy(images, PROMPT, state, noise)
                elapsed = (time.perf_counter() - start) * 1000
                if step >= warmup:
                    times[i].append(elapsed)
                    splits[i].append(policy.last_timing)
        after = harness.system_snapshot()
        for i, samples in enumerate(times):
            res = harness.timing_stats(samples, warmup)
            res["chunks_per_s"] = round(1000 / res["mean_ms"], 3)
            for key in ("prefill", "denoise", "prep"):
                res[f"{key}_median_ms"] = round(statistics.median(x[f"{key}_ms"] for x in splits[i]), 2)
            res.update({"round": attempt + 1, "dtype": "bfloat16", "cams": args.cams, "steps": 10,
                        "ane_cameras": i, "interleave": "iteration", "token_bucket": 32})
            suffix = f"ane{i}" if i else "gpu"
            rec = harness.record(f"mlx_pi05_bfloat16_s10_c{args.cams}_{suffix}", res, before, after, out=args.out)
        official += rec["label"] == "official"
        if official == args.rounds:
            return
    raise SystemExit(f"{official}/{args.rounds} official rounds")


if __name__ == "__main__":
    main()
