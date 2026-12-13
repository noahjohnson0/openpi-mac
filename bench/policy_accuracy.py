"""Compare a shipped MLX policy option set with the plain fp32 policy on identical inputs."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

import harness
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.inference_options import add_mlx_args, inference_arguments, parse_mlx_args
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.sample import PROMPT, fixed_inputs
from run import adapter_id, build_policy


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
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--reference-steps", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--compare-tuned-bf16", action="store_true",
                        help="also score against the tuned BF16 policy with matched weights and flow steps")
    parser.add_argument("--candidate-checkpoint", type=Path, help="converted weights for the timed candidate")
    parser.add_argument("--out", type=Path, required=True)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save-reference", action="store_true", help="write the FP32 arrays to --out")
    files.add_argument("--reference", type=Path, help="score the candidate against saved FP32 arrays")
    args = parse_mlx_args(parser)
    if min(args.horizon, args.seeds, args.steps, args.reference_steps) < 1:
        parser.error("horizon, seeds and flow steps must be positive")
    if not 1 <= args.state_dim <= 32:
        parser.error("--state-dim must be in [1, 32]")
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint requires a model directory")
    if args.reference is None and mx.default_device() == mx.gpu and os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("set MLX_ENABLE_TF32=0 for the fp32 comparison")
    defaults = argparse.ArgumentParser(add_help=False)
    add_mlx_args(defaults)
    reference = defaults.parse_args([])
    reference.dtype, reference.steps, reference.checkpoint = "float32", args.reference_steps, args.checkpoint

    reference.adapter = args.adapter
    inputs = [fixed_inputs(seed=i, cams=args.cams, action_horizon=args.horizon, state_dim=args.state_dim)
              for i in range(args.seeds)]
    environment = harness.environment()
    before = harness.system_snapshot()
    checkpoint = harness.checkpoint_id(args.checkpoint)
    geometry = {"checkpoint": checkpoint, "tokenizer": harness.checkpoint_id(TOKENIZER_PATH),
                "cams": args.cams, "horizon": args.horizon, "discrete_state_input": args.discrete_state_input,
                "reference_steps": args.reference_steps, "seeds": args.seeds}
    if args.state_dim != 8:
        geometry["state_dim"] = args.state_dim
    if args.adapter is not None:
        geometry["adapter"] = adapter_id(args.adapter)
    if args.reference is None:
        truth, reference_tokens = evaluate(reference, inputs, args.horizon, args.discrete_state_input)
        if args.save_reference:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.out, actions=truth, prompt_tokens=reference_tokens, geometry=json.dumps(geometry),
                     environment=json.dumps(environment))
            return
        reference_environment = environment
        reference_digest = None
    else:
        with np.load(args.reference) as saved:
            if json.loads(saved["geometry"].item()) != geometry:
                parser.error("saved FP32 reference does not match the checkpoint and input geometry")
            truth = saved["actions"]
            reference_tokens = saved["prompt_tokens"].tolist()
            reference_environment = json.loads(saved["environment"].item())
        reference_digest = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    gc.collect()
    if args.candidate_checkpoint is not None:
        args.checkpoint = args.candidate_checkpoint
    candidate, prompt_tokens = evaluate(args, inputs, args.horizon, args.discrete_state_input)
    control = None
    if args.compare_tuned_bf16:
        control_args = defaults.parse_args(["--tuned"])
        control_args.checkpoint, control_args.adapter, control_args.steps = args.checkpoint, args.adapter, args.steps
        control, control_tokens = evaluate(control_args, inputs, args.horizon, args.discrete_state_input)
        if prompt_tokens != control_tokens:
            raise ValueError("token counts differ between candidate and tuned BF16")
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
              "reference_checkpoint": checkpoint, "reference_env": reference_environment,
              "reference_sha256": reference_digest, "tokenizer": geometry["tokenizer"],
              "cams": args.cams, "image_shape": [224, 224, 3],
              "horizon": args.horizon, "steps": args.steps, "dtype": args.dtype, "reference_dtype": reference.dtype,
              "reference_steps": reference.steps,
              "boundary": "CPU uint8 images, text, normalized state and fixed noise to full raw CPU action chunk",
              "inference_argv": inference_arguments(args), "discrete_state_input": args.discrete_state_input,
              "samples": samples, "mean_rel_rms": float(np.mean([e["rel_rms"] for e in samples])),
              "system_before": before, "system_after": after}
    if control is not None:
        for sample, actual, expected in zip(samples, candidate, control, strict=True):
            sample["vs_tuned_bf16"] = metrics(actual, expected)
        record["tuned_bf16_argv"] = inference_arguments(control_args)
    if "adapter" in geometry:
        record["adapter"] = geometry["adapter"]
    record["state_dim"] = args.state_dim
    if args.prefill_calibration:
        record["prefill_calibration"] = harness.checkpoint_id(Path(args.prefill_calibration))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as stream:
        stream.write(harness.redact(json.dumps(record)) + "\n")
    print(f"mean relative RMS {record['mean_rel_rms']:.6g} over {len(samples)} fixed inputs")


if __name__ == "__main__":
    main()
