"""Compare MLX with a separately built FlashRT BF16 Metal ICB.

Run from the repository root with the GPU lock and a Python environment containing both packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import harness
import mlx.core as mx
import numpy as np
from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.model import scale_language
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import PolicyConfig
from openpi_mac.mlx_pi.runtime import fuse_projections
from openpi_mac.mlx_pi.runtime import kn_layout
from openpi_mac.mlx_pi.runtime import to_model_pixels
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from openpi_mac.tokenizer import PaligemmaTokenizer
import torch


def mlx_calls(checkpoint, horizon, tokenizer, images, state, noise, tokens, pixels):
    model = load_pretrained(checkpoint, dtype="bfloat16", action_horizon=horizon)
    fuse_projections(model, parts=("expert",))
    kn_layout(model, parts=("vlm",))
    policy = Policy(model, tokenizer, PolicyConfig(
        discrete_state_input=horizon == 50, token_bucket=0, fused_vlm_norm=True, fused_expert_residual=True,
        siglip_pad_heads=True, expert_attention="packed", evaluation="overlap",
    ))
    prefill = mx.compile(policy._prefill_embedded)
    lang = scale_language(model.vlm.embed_tokens(mx.array(tokens[None])), model.cfg.vlm.width, model.dtype)
    lang_host = np.array(lang.astype(mx.float32))
    state_host = np.pad(state, (0, model.cfg.action_dim - state.size))[None]
    length = len(images) * model.cfg.vision.num_patches + len(tokens)

    def prepared():
        kv = prefill(mx.array(pixels), mx.array(lang_host, dtype=model.dtype), None)
        mx.async_eval(kv)
        actions = policy._denoise(kv, None, length, mx.array(state_host), mx.array(noise))
        mx.eval(kv)
        mx.eval(actions)
        return np.array(actions[0])

    return lambda: policy(images, PROMPT, state, noise), prepared


def flashrt_calls(checkpoint, horizon, library, tokenizer, images, state, noise, tokens, pixels):
    from flash_rt.frontends.torch.pi05_checkpoint import convert_pi05_safetensors
    from flash_rt.frontends.torch.pi05_mps import _prepare_weights
    from flash_rt.models.pi05.pipeline_mps import Pi05PipelineMps

    weights = _prepare_weights(convert_pi05_safetensors(checkpoint / "model.safetensors"), 10)
    embedding = weights.pop("embedding_weight")
    pipeline = Pi05PipelineMps(
        {k: v.to("mps").contiguous() for k, v in weights.items()}, num_views=len(images), chunk_size=horizon, num_steps=10
    )
    del weights
    pipeline.enable_native_pipeline(len(tokens), library=library, dynamic_prompt=False)

    def embed(ids):
        return torch.nn.functional.embedding(torch.from_numpy(ids), embedding) * float(embedding.shape[-1] ** 0.5)

    prompt_host = embed(tokens)
    pixels_host = torch.from_numpy(pixels).bfloat16()
    noise_host = torch.from_numpy(noise[0]).bfloat16()

    def end_to_end():
        ids, mask = tokenizer.tokenize(PROMPT, state if horizon == 50 else None)
        normalized = np.stack([to_model_pixels(im) for im in images.values()])
        return pipeline.forward_native(normalized, embed(ids[mask]), noise[0])

    return end_to_end, lambda: pipeline.forward_native(pixels_host, prompt_host, noise_host)


@torch.inference_mode()
def main():
    import flash_rt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flashrt", type=Path, required=True, help="FlashRT source checkout with the BF16 SDK build")
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    ap.add_argument("--horizon", type=int, choices=[10, 50], default=10)
    ap.add_argument("--out", type=Path, required=True, help="benchmark JSONL path")
    ap.add_argument("--check", action="store_true", help="verify the two boundaries without timing")
    args = ap.parse_args()
    flashrt = args.flashrt.resolve()
    if Path(flash_rt.__file__).resolve().parent.parent != flashrt:
        ap.error("import FlashRT from the specified checkout (install it editable)")
    library = flashrt / ".cache/apple-native/libflashrt_apple_plan.dylib"
    if not library.is_file():
        ap.error(f"build the BF16 native library at {library}")
    revision = subprocess.check_output(["git", "-C", str(flashrt), "rev-parse", "HEAD"], text=True).strip()
    build = hashlib.sha256(library.read_bytes()).hexdigest()

    images, state, noise = fixed_inputs(cams=2, action_horizon=args.horizon)
    tokenizer = PaligemmaTokenizer(path=args.tokenizer)
    ids, mask = tokenizer.tokenize(PROMPT, state if args.horizon == 50 else None)
    tokens = ids[mask]
    pixels = np.stack([to_model_pixels(im) for im in images.values()])
    mlx = mlx_calls(args.checkpoint, args.horizon, tokenizer, images, state, noise, tokens, pixels)
    native = flashrt_calls(args.checkpoint, args.horizon, library, tokenizer, images, state, noise, tokens, pixels)
    calls = {}
    for backend, (end_to_end, prepared) in (("mlx", mlx), ("flashrt", native)):
        calls[backend, "end-to-end"] = end_to_end
        calls[backend, "prepared"] = prepared
    outputs = {key: fn() for key, fn in calls.items()}
    for result in outputs.values():
        if result.shape != (args.horizon, 32) or not np.isfinite(result).all():
            raise ValueError("Unexpected output from a comparison path")
    for backend in ("mlx", "flashrt"):
        np.testing.assert_array_equal(outputs[backend, "end-to-end"], outputs[backend, "prepared"])
    error = metrics(outputs["flashrt", "prepared"], outputs["mlx", "prepared"])
    print(json.dumps({"horizon": args.horizon, "prompt_tokens": len(tokens), "flashrt_commit": revision,
                      "flashrt_vs_mlx_actions": error}), flush=True)
    if args.check:
        return

    checkpoint = harness.checkpoint_id(args.checkpoint)
    order = list(calls)
    for round_index in range(3):
        pending = order[round_index:] + order[:round_index]
        retries = 0
        while pending:
            backend, boundary = pending.pop(0)
            time.sleep(4)
            before = harness.system_snapshot()
            result = harness.time_it(calls[backend, boundary])
            after = harness.system_snapshot()
            result.update(
                backend=backend, boundary=boundary, checkpoint=checkpoint, input_seed=0, noise_seed=0, cams=2, steps=10, horizon=args.horizon, dtype="bfloat16",
                prompt_tokens=len(tokens), flashrt_commit=revision, flashrt_library_sha256=build,
                round=round_index + 1, flashrt_vs_mlx_actions=error,
            )
            rec = harness.record(f"{backend}_{boundary}_h{args.horizon}", result, before, after, out=args.out)
            if rec["label"] != "official":
                if retries >= 8:
                    raise SystemExit("official-run retry budget exhausted")
                retries += 1
                pending.append((backend, boundary))


if __name__ == "__main__":
    main()
