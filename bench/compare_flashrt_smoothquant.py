"""Matched BF16/SmoothQuant replay on the standalone OpenPI Mac checkout."""
import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import harness
import mlx.core as mx
import numpy as np
from openpi_mac.config import CHECKPOINT_DIR, TOKENIZER_PATH
from openpi_mac.inference_options import add_mlx_args, policy_from_options
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, to_model_pixels
from openpi_mac.sample import PROMPT, fixed_inputs
from openpi_mac.tokenizer import PaligemmaTokenizer
import torch

STEPS = 10
CALIBRATION_SEEDS = (1, 2, 3, 4)
BACKENDS = ("mlx-bf16", "mlx-int8", "flashrt-bf16", "flashrt-int8")


def token_ids(tokenizer, state, horizon):
    ids, mask = tokenizer.tokenize(PROMPT, state if horizon == 50 else None)
    return ids[mask]


def normalized_pixels(images):
    return np.stack([to_model_pixels(image) for image in images.values()])


def mlx_calls(args, images, state, noise, tokens, pixels, *, quantized):
    model = load_pretrained(CHECKPOINT_DIR, dtype="bfloat16", action_horizon=args.horizon)
    parser = argparse.ArgumentParser(add_help=False)
    add_mlx_args(parser)
    flags = ["--tuned"]
    if quantized:
        prefill_mode = "metal-int8" if args.horizon == 10 else "metal-int8-selective"
        expert_layout = "split-kv" if args.horizon == 10 else "packed"
        flags.extend(["--prefill-quant", prefill_mode, "--prefill-calibration", str(args.mlx_calibration),
                      "--expert-attention", expert_layout])
    policy = policy_from_options(model, parser.parse_args(flags), discrete_state_input=args.horizon == 50)
    device_tokens, key_mask, length, st = policy._prepare_prompt(len(images), PROMPT, state)
    np.testing.assert_array_equal(np.array(device_tokens[0]), tokens)
    prefill = mx.compile(policy._prefill_embedded)
    lang = np.array(policy._embed_language(device_tokens).astype(mx.float32))
    state_host = np.array(st)

    def prepared():
        kv = prefill(mx.array(pixels), mx.array(lang, dtype=model.dtype), key_mask)
        mx.async_eval(kv)
        actions = policy._denoise(kv, key_mask, length, mx.array(state_host), mx.array(noise))
        mx.eval(actions)
        return np.array(actions[0])

    config = dataclasses.asdict(policy.cfg)
    return (lambda: policy(images, PROMPT, state, noise), prepared), config


def flashrt_calls(args, tokenizer, images, state, noise, tokens, pixels):
    from flash_rt.frontends.torch.pi05_checkpoint import convert_pi05_safetensors
    from flash_rt.frontends.torch.pi05_mps import _prepare_weights
    from flash_rt.models.pi05.native_plan_mps import NativePi05Plan
    from flash_rt.models.pi05.pipeline_mps import Pi05PipelineMps

    flashrt = args.flashrt.resolve()
    library = flashrt / ".cache/apple-int8/libflashrt_apple_plan.dylib"
    weights = _prepare_weights(convert_pi05_safetensors(CHECKPOINT_DIR / "model.safetensors"), STEPS)
    embedding = weights.pop("embedding_weight")
    source = Pi05PipelineMps({k: v.to("mps").contiguous() for k, v in weights.items()},
                           num_views=args.cams, chunk_size=args.horizon, num_steps=STEPS)
    del weights

    def embed(ids):
        return torch.nn.functional.embedding(torch.from_numpy(ids), embedding) * float(embedding.shape[-1] ** 0.5)

    def prepared_inputs(pix, ids, nz):
        return torch.from_numpy(pix).bfloat16(), embed(ids), torch.from_numpy(nz[0]).bfloat16()

    maxima = {}
    observers = {}
    try:
        for seed in CALIBRATION_SEEDS:
            im, st, nz = fixed_inputs(seed=seed, cams=args.cams, action_horizon=args.horizon)
            ids = token_ids(tokenizer, st, args.horizon)
            if len(ids) not in observers:
                observers[len(ids)] = NativePi05Plan(
                    source, len(ids), library=library, dynamic_prompt=False,
                    int8_options={"stages": ("prefix",), "observe": True},
                )
            observer = observers[len(ids)]
            observer.forward(*prepared_inputs(normalized_pixels(im), ids, nz))
            for key, value in observer.plan.activation_maxima().items():
                maxima[key] = np.maximum(maxima.get(key, value), value)
    finally:
        for observer in observers.values():
            observer.close()
    if len(maxima) != 70:
        raise ValueError(f"Expected 70 SmoothQuant sites, got {len(maxima)}")

    bf16 = NativePi05Plan(source, len(tokens), library=library, dynamic_prompt=False)
    int8 = NativePi05Plan(
        source, len(tokens), library=library, dynamic_prompt=False,
        int8_options={"stages": ("vision", "prefix", "decode"), "smooth_amax": maxima, "smooth_alpha": 0.5},
    )
    prepared = prepared_inputs(pixels, tokens, noise)
    sizes = Counter(site["stage"] for site in int8.plan.linears if site["precision"] == "int8")
    if set(sizes) != {"vision", "prefix", "decode"}:
        raise ValueError(f"Unexpected INT8 coverage: {sizes}")

    def calls(plan):
        def end_to_end():
            ids = token_ids(tokenizer, state, args.horizon)
            return plan.forward(normalized_pixels(images), embed(ids), noise[0])[0]

        replay, _ = plan.forward(*prepared)
        direct, _ = plan.forward(*prepared, execution="direct")
        np.testing.assert_array_equal(replay, direct)
        return end_to_end, lambda: plan.forward(*prepared)[0]

    meta = {
        "flashrt_commit": subprocess.check_output(["git", "-C", str(flashrt), "rev-parse", "HEAD"], text=True).strip(),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "calibration_seeds": CALIBRATION_SEEDS,
        "smooth_alpha": 0.5,
        "smooth_sites": len(maxima),
        "int8_linears": dict(sizes),
    }
    return calls(bf16), calls(int8), meta


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flashrt", type=Path, required=True)
    ap.add_argument("--horizon", type=int, choices=[10, 50], required=True)
    ap.add_argument("--cams", type=int, choices=[2, 3], required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--mlx-calibration", type=Path, help="calibrated MLX prefix input maxima")
    ap.add_argument("--max-retries", type=int, default=12, help="contended attempts allowed per round")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["reference", "check", "benchmark"], default="benchmark")
    args = ap.parse_args()
    if args.max_retries < 0:
        ap.error("--max-retries must be nonnegative")
    if args.mode != "reference" and args.mlx_calibration is None:
        ap.error("--mlx-calibration is required when comparing INT8 backends")
    torch.set_num_threads(4)

    images, state, noise = fixed_inputs(cams=args.cams, action_horizon=args.horizon)
    tokenizer = PaligemmaTokenizer()
    tokens = token_ids(tokenizer, state, args.horizon)
    pixels = normalized_pixels(images)
    if args.mode == "reference":
        if os.environ.get("MLX_ENABLE_TF32") != "0":
            ap.error("The fp32 reference requires MLX_ENABLE_TF32=0")
        model = load_pretrained(CHECKPOINT_DIR, dtype="float32", action_horizon=args.horizon)
        policy = Policy(model, tokenizer, PolicyConfig(
            num_steps=STEPS, token_bucket=0, discrete_state_input=args.horizon == 50,
        ))
        truth = policy(images, PROMPT, state, noise)
        np.savez(args.reference, actions=truth, pixels=pixels, tokens=tokens, noise=noise)
        print(json.dumps({"reference": str(args.reference), "shape": truth.shape}), flush=True)
        return
    if os.environ.get("MLX_ENABLE_TF32") == "0":
        ap.error("Use the original BF16 benchmark environment for timed and matched calls")
    import flash_rt
    if Path(flash_rt.__file__).resolve().parent.parent != args.flashrt.resolve():
        ap.error("Import FlashRT from the specified checkout")
    with np.load(args.reference) as reference:
        for name, val in (("pixels", pixels), ("tokens", tokens), ("noise", noise)):
            np.testing.assert_array_equal(reference[name], val)
        truth = reference["actions"]
    mlx_bf16, mlx_bf16_cfg = mlx_calls(args, images, state, noise, tokens, pixels, quantized=False)
    mlx_int8, mlx_int8_cfg = mlx_calls(args, images, state, noise, tokens, pixels, quantized=True)
    flash_bf16, flash_int8, meta = flashrt_calls(args, tokenizer, images, state, noise, tokens, pixels)
    calls = {}
    outputs = {}
    for backend, (e2e, prepared) in zip(BACKENDS, (mlx_bf16, mlx_int8, flash_bf16, flash_int8), strict=True):
        calls[backend, "end-to-end"] = e2e
        calls[backend, "prepared"] = prepared
        output = e2e()
        if output.shape != (args.horizon, 32) or not np.isfinite(output).all():
            raise ValueError(f"Wrong output shape or nonfinite actions from {backend}")
        np.testing.assert_array_equal(output, prepared())
        outputs[backend] = output
    errors = {k: {"mlx_bf16": metrics(v, outputs["mlx-bf16"]), "fp32": metrics(v, truth)}
              for k, v in outputs.items()}
    info = {
        "cams": args.cams, "horizon": args.horizon, "steps": STEPS, "prompt_tokens": len(tokens),
        "prefix_tokens": 256 * args.cams + len(tokens), "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fp32_reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "checkpoint": harness.checkpoint_id(CHECKPOINT_DIR), "tokenizer": harness.checkpoint_id(TOKENIZER_PATH),
        "image_shape": [224, 224, 3], "input_seed": 0, "noise_seed": 0, **meta,
    }
    print(json.dumps({**info, "accuracy": errors}), flush=True)
    if args.mode == "check":
        return

    backend_info = {
        "mlx-bf16": {"mlx_policy": mlx_bf16_cfg, "weight_precision": "bf16"},
        "mlx-int8": {"mlx_policy": mlx_int8_cfg, "weight_precision": "mixed int8/bf16",
                     "mlx_calibration_sha256": hashlib.sha256(args.mlx_calibration.read_bytes()).hexdigest()},
        "flashrt-bf16": {"weight_precision": "bf16"},
        "flashrt-int8": {"weight_precision": "mixed int8/bf16"},
    }
    order = list(calls)
    for rnd in range(3):
        offset = rnd * 3
        pending = order[offset:] + order[:offset]
        retries = 0
        attempts = Counter()
        while pending:
            backend, boundary = pending.pop(0)
            attempts[backend, boundary] += 1
            time.sleep(4)
            before = harness.system_snapshot()
            result = harness.time_it(calls[backend, boundary], warmup=5, iters=30)
            after = harness.system_snapshot()
            result.update(info, **backend_info[backend], backend=backend, dtype="bfloat16", boundary=boundary,
                          round=rnd + 1, attempt=attempts[backend, boundary], accuracy=errors[backend])
            name = f"{backend}_{boundary}_c{args.cams}_h{args.horizon}"
            rec = harness.record(name, result, before, after, out=args.out)
            if rec["label"] != "official":
                if retries >= args.max_retries:
                    raise SystemExit(f"official-run retry budget exhausted in round {rnd + 1}")
                retries += 1
                pending.append((backend, boundary))


if __name__ == "__main__":
    main()
