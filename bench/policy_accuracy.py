"""Compare a shipped MLX policy option set with the plain fp32 policy on identical inputs."""

import argparse
import gc
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

import harness
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.inference_options import add_mlx_args, inference_arguments
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.sample import PROMPT, fixed_inputs
from run import build_policy


def evaluate(args, images_and_noise, horizon, discrete):
    policy = build_policy(args, action_horizon=horizon, discrete_state_input=discrete)
    try:
        outputs = [policy(images, PROMPT, state, noise) for images, state, noise in images_and_noise]
        tokens = [int(policy.tok.tokenize(PROMPT, state if discrete else None)[1].sum())
                  for _, state, _ in images_and_noise]
        return outputs, tokens
    finally:
        policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mlx_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True, help="one source checkpoint for both compute dtypes")
    parser.add_argument("--cams", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--reference-steps", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.horizon, args.seeds, args.steps, args.reference_steps) < 1:
        parser.error("horizon, seeds and flow steps must be positive")
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint requires a model directory")
    if mx.default_device() == mx.gpu and os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("set MLX_ENABLE_TF32=0 for the fp32 comparison")
    defaults = argparse.ArgumentParser(add_help=False)
    add_mlx_args(defaults)
    reference = defaults.parse_args([])
    reference.dtype, reference.steps, reference.checkpoint = "float32", args.reference_steps, args.checkpoint

    inputs = [fixed_inputs(seed=i, cams=args.cams, action_horizon=args.horizon) for i in range(args.seeds)]
    environment = harness.environment()
    before = harness.system_snapshot()
    truth, reference_tokens = evaluate(reference, inputs, args.horizon, args.discrete_state_input)
    gc.collect()
    candidate, prompt_tokens = evaluate(args, inputs, args.horizon, args.discrete_state_input)
    after = harness.system_snapshot()
    if prompt_tokens != reference_tokens:
        raise ValueError("token counts differ between candidate and reference")
    samples = []
    for seed, (actual, expected) in enumerate(zip(candidate, truth, strict=True)):
        error = metrics(actual, expected)
        if not np.isfinite(list(error.values())).all():
            raise ValueError(f"nonfinite metric for seed {seed}")
        samples.append({"seed": seed, "prompt_tokens": prompt_tokens[seed], **error})
    record = {"name": "mlx_policy_accuracy", "env": environment, "checkpoint": harness.checkpoint_id(args.checkpoint),
              "tokenizer": harness.checkpoint_id(TOKENIZER_PATH), "cams": args.cams, "image_shape": [224, 224, 3],
              "horizon": args.horizon, "steps": args.steps, "dtype": args.dtype, "reference_dtype": reference.dtype,
              "reference_steps": reference.steps,
              "boundary": "CPU uint8 images, text, normalized state and fixed noise to full raw CPU action chunk",
              "inference_argv": inference_arguments(args), "discrete_state_input": args.discrete_state_input,
              "samples": samples, "mean_rel_rms": float(np.mean([e["rel_rms"] for e in samples])),
              "system_before": before, "system_after": after}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as stream:
        stream.write(harness.redact(json.dumps(record)) + "\n")
    print(f"mean relative RMS {record['mean_rel_rms']:.6g} over {len(samples)} fixed inputs")


if __name__ == "__main__":
    main()
