"""Time official openpi (JAX) pi0.5 inference at the MLX benchmark's end-to-end boundary.

Runs inside an openpi checkout's environment (see setup.sh) on one CUDA GPU, from an
openpi-mac source tree (bench/run.py's fixed inputs come from src/openpi_mac/sample.py).
The policy is openpi's own: create_trained_policy on the pi05_libero config and checkpoint,
bf16 weights, its module_jit'ed sample_actions, ten flow steps and horizon 10.

Each timed call starts at CPU uint8 RGB images, task text, normalized state and fixed noise
and ends with the full raw action chunk as a NumPy array, like the MLX records. Inside the
call it does what Policy.infer does around the model: tokenize the prompt (openpi pads to
max_token_len), pad the state, batch onto the device, split the rng, Observation.from_dict
(uint8 to [-1, 1] on the device), sample_actions, and copy the chunk back. Input transforms
beyond tokenization and padding, and output unnormalization, are outside the boundary.

Layouts:
  three-slot  openpi's LIBERO layout: two images plus a zero right-wrist slot with mask False.
              SigLIP still encodes the masked slot (768 image tokens, 256 masked).
  two-slot    preprocess_observation restricted to the two present cameras (512 image tokens),
              the same token count as the MLX two-camera records. One wrapper, no model edits.

    cd openpi && .venv/bin/python ROOT/bench/openpi_cuda/infer_openpi.py --layout two-slot \
        --records out.jsonl --host-manifest host.json --source-commit SHA
"""

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "bench")]
import harness
import train_updates_openpi as cuda

CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"


def load_sample():
    spec = importlib.util.spec_from_file_location("openpi_mac_sample", ROOT / "src/openpi_mac/sample.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(array):
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build(args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import openpi.models.model as _model
    import openpi.models.tokenizer as _tokenizer
    import openpi.training.config as _config
    import openpi.transforms as _transforms
    from openpi.policies import policy_config

    sample = load_sample()
    config = _config.get_config("pi05_libero")
    model_cfg = config.model
    policy = policy_config.create_trained_policy(config, CHECKPOINT)
    images, state, noise = sample.fixed_inputs(seed=args.seed, cams=args.cams, action_horizon=model_cfg.action_horizon)
    present = list(images)
    if args.layout == "three-slot":
        slots = list(_model.IMAGE_KEYS)
    else:
        slots = present
        # sample_actions calls _model.preprocess_observation by module attribute; restrict it to the present cameras.
        _model.preprocess_observation = functools.partial(_model.preprocess_observation, image_keys=tuple(present))
    tokenizer = _tokenizer.PaligemmaTokenizer(model_cfg.max_token_len)
    state_input = None if not model_cfg.discrete_state_input else state
    sample_actions = policy._sample_actions
    rng = jax.random.key(args.seed)

    def call():
        nonlocal rng
        tokens, mask = tokenizer.tokenize(sample.PROMPT, state_input)
        inputs = {
            "image": {k: images[k] if k in images else np.zeros_like(images[present[0]]) for k in slots},
            "image_mask": {k: np.bool_(k in images) for k in slots},
            "state": _transforms.pad_to_dim(state, model_cfg.action_dim),
            "tokenized_prompt": tokens, "tokenized_prompt_mask": mask,
        }
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        rng, sample_rng = jax.random.split(rng)
        observation = _model.Observation.from_dict(inputs)
        actions = sample_actions(sample_rng, observation, noise=jnp.asarray(noise), num_steps=args.steps)
        return np.asarray(actions[0, ...])

    _, mask = tokenizer.tokenize(sample.PROMPT, state_input)
    workload = {
        "checkpoint": CHECKPOINT, "config": "pi05_libero", "layout": args.layout, "cams": len(present),
        "image_slots": slots, "image_tokens": 256 * len(slots), "masked_image_tokens": 256 * (len(slots) - len(present)),
        "horizon": model_cfg.action_horizon, "action_dim": model_cfg.action_dim, "steps": args.steps,
        "dtype": model_cfg.dtype, "weights_dtype": "bfloat16", "pi05": model_cfg.pi05,
        "discrete_state_input": model_cfg.discrete_state_input, "max_token_len": model_cfg.max_token_len,
        "prompt": sample.PROMPT, "prompt_tokens": int(mask.sum()), "text_positions": int(mask.size),
        "input_seed": args.seed, "noise_seed": args.seed, "image_shape": list(images[present[0]].shape),
        "inputs_sha256": {**{k: sha(v) for k, v in images.items()}, "state": sha(state), "noise": sha(noise)},
        "sample_py_sha256": cuda.digest(ROOT / "src/openpi_mac/sample.py"),
    }
    return call, workload


def run(args, gpu):
    import jax
    import numpy as np

    call, workload = build(args)
    t0 = time.perf_counter()
    first = call()
    compile_s = time.perf_counter() - t0
    for _ in range(args.warmup - 1):
        call()
    device = jax.devices()[0]
    ts, outputs = [], []
    start = time.perf_counter()
    for _ in range(args.iters):
        t = time.perf_counter()
        out = call()
        ts.append((time.perf_counter() - t) * 1000)
        outputs.append(out)
    end = time.perf_counter()
    stats = device.memory_stats() or {}
    return {
        **workload, **harness.timing_stats(ts, args.warmup), "latencies_ms": [round(t, 3) for t in ts],
        "chunks_per_s": round(1000 / statistics.fmean(ts), 3), "first_call_s": round(compile_s, 2),
        "deterministic": all(np.array_equal(o, first) for o in outputs),
        "actions_shape": list(first.shape), "actions_sha256": sha(first),
        "actions": [[round(float(v), 6) for v in row] for row in first],
        "peak_gpu_gib": round(stats.get("peak_bytes_in_use", 0) / 2**30, 2),
        # JAX allocator counters (not nvidia-smi, which shows the preallocated pool unless
        # XLA_PYTHON_CLIENT_PREALLOCATE=false).
        "peak_mem_gb": round(stats.get("peak_bytes_in_use", 0) / 1e9, 2),
        "active_mem_gb": round(stats.get("bytes_in_use", 0) / 1e9, 2),
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true"),
        "gpu_during_timed_calls": gpu.summary(start, end),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=["two-slot", "three-slot"], required=True)
    parser.add_argument("--cams", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--host-manifest", type=Path)
    parser.add_argument("--source-commit", required=True, help="openpi-mac commit this script comes from")
    parser.add_argument("--checkpoint-digest", type=Path, help="cache file for the checkpoint tree digest")
    args = parser.parse_args()
    if args.warmup < 5 or args.iters < 30:
        parser.error("requires five warmups and thirty timed calls")

    from openpi.shared import download

    ckpt_dir = Path(download.maybe_download(CHECKPOINT))
    if args.checkpoint_digest and args.checkpoint_digest.exists():
        ckpt = args.checkpoint_digest.read_text().strip()
    else:
        ckpt = cuda.tree_digest(ckpt_dir)
        if args.checkpoint_digest:
            args.checkpoint_digest.write_text(ckpt)

    env = cuda.environment(args)
    env["script_sha256"] = cuda.digest(Path(__file__))
    env["helper_sha256"] = {name: cuda.digest(path) for name, path in
                            {"train_updates_openpi.py": HERE / "train_updates_openpi.py",
                             "harness.py": ROOT / "bench/harness.py"}.items()}
    result = {
        "framework": "openpi-jax", "round": args.round, "checkpoint_tree_sha256": ckpt,
        "boundary": "CPU uint8 images, text, normalized state and noise to full raw CPU action chunk",
        "boundary_details": "tokenize, pad state, batch to device, rng split, Observation.from_dict, jitted "
        "sample_actions, np.asarray of the chunk; excludes Policy input transforms and output unnormalization",
    }
    gpu = cuda.GpuSampler(period_ms=100)
    before = cuda.snapshot(before_updates=True)
    try:
        result.update(run(args, gpu))
        status = None
    except Exception as e:  # noqa: BLE001 - record the failure, then exit nonzero
        status = e
        traceback.print_exc()
        result["error"] = type(e).__name__
    after = cuda.snapshot()
    sampler_stopped = gpu.stop()
    reasons = before["contention_reasons"] + after["contention_reasons"]
    if not sampler_stopped:
        reasons.append("GPU sampler unavailable or failed to stop")
    has_gpu_data = bool(env["gpu"] and env["driver_cuda_version"] and result.get("gpu_during_timed_calls", {}).get("coverage_ok"))
    if not has_gpu_data:
        reasons.append("GPU identity or timed telemetry unavailable")
    if status is None and not result["deterministic"]:
        reasons.append("timed calls returned different actions")
    if env["openpi_git_dirty"]:
        reasons.append("openpi checkout is dirty")
    label = "failed" if status is not None else "contended" if reasons else "official"
    name = f"openpi_jax_pi05_libero_s{args.steps}_c{args.cams}_{args.layout}"
    rec = {"name": name, "label": label, "label_reasons": reasons, "result": result, "env": env,
           "system_before": before, "system_after": after}
    args.records.parent.mkdir(parents=True, exist_ok=True)
    with args.records.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"name": name, "label": label, "reasons": reasons,
                      **{k: result.get(k) for k in ("median_ms", "p90_ms", "min_ms", "max_ms", "prompt_tokens",
                                                    "image_tokens", "peak_gpu_gib", "first_call_s")}}))
    sys.stdout.flush()
    os._exit(1 if status is not None or label != "official" else 0)


if __name__ == "__main__":
    main()
