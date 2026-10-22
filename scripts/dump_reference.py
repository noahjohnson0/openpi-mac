"""Dump PyTorch (openpi) reference activations for MLX parity tests.

uv run python scripts/dump_reference.py --device cpu --dtype float32 --out ~/.cache/openpi-mac/parity/ref_pi05_fp32.npz
uv run python scripts/dump_reference.py --pi0 --ckpt ~/.cache/openpi-mac/pi0-mlx --key-prefix model. ...

Records: inputs, per-camera image features, per-layer prefix K/V, per-layer expert outputs on
the first denoise step, the first-step velocity, and the final action chunk.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.config import Pi0Config
from openpi_mac.tokenizer import PaligemmaTokenizer
from openpi_mac.torch_model import pi0_pytorch as P
from openpi_mac.torch_policy import load_model
from openpi_mac.torch_policy import make_observation

PROMPT = "balance on one leg and hop to the red marker"


def fixed_inputs(seed: int = 0, action_horizon: int = 50, action_dim: int = 32, cams: int = 3):
    rng = np.random.default_rng(seed)
    # Smooth synthetic images (random noise is out-of-distribution and amplifies diffs).
    yy, xx = np.mgrid[0:224, 0:224] / 223.0
    images = {}
    for i, k in enumerate(["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"][:cams]):
        f = rng.uniform(1, 4, 3)
        img = np.stack([0.5 + 0.5 * np.sin(2 * np.pi * (f[c] * xx + (c + i) * yy)) for c in range(3)], -1)
        images[k] = (img * 255).astype(np.uint8)
    state = rng.uniform(-1, 1, 8).astype(np.float32)
    noise = rng.standard_normal((1, action_horizon, action_dim)).astype(np.float32)
    return images, state, noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--pi0", action="store_true")
    ap.add_argument("--ckpt", default=str(CHECKPOINT_DIR))
    ap.add_argument("--key-prefix", default="")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pi05 = not args.pi0
    cfg = Pi0Config(pi05=pi05, dtype=args.dtype, attn_impl="eager", max_token_len=200 if pi05 else 48)
    ckpt = Path(args.ckpt).expanduser()
    ckpt = ckpt / "model.safetensors" if ckpt.is_dir() else ckpt
    device = torch.device(args.device)
    model = load_model(cfg, checkpoint=ckpt, device=device, key_prefix=args.key_prefix)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    images, state, noise_np = fixed_inputs(action_horizon=cfg.action_horizon)
    obs = make_observation(images, PROMPT, state, tok, device, pi05=pi05)
    noise = torch.from_numpy(noise_np).to(device)

    rec = {}
    pwe = model.paligemma_with_expert
    hooks = []
    feats = []
    orig_embed_image = pwe.embed_image

    def embed_image(img):
        out = orig_embed_image(img)
        feats.append(out.float().cpu().numpy())
        return out

    pwe.embed_image = embed_image
    expert_out = {}
    first_step = {"done": False}

    def mk(i):
        def hook(mod, inp, out):
            if not first_step["done"]:
                h = out[0] if isinstance(out, tuple) else out
                expert_out[i] = h.float().cpu().numpy()

        return hook

    for i, layer in enumerate(pwe.gemma_expert.model.layers):
        hooks.append(layer.register_forward_hook(mk(i)))

    orig_denoise = model.denoise_step
    v_list = []

    def denoise_step(*a, **k):
        v = orig_denoise(*a, **k)
        if not first_step["done"]:
            first_step["done"] = True
            v_list.append(v.float().cpu().numpy())
        return v

    model.denoise_step = denoise_step
    # Capture the prefix K/V cache.
    orig_forward = pwe.forward
    caches = []

    def fwd(*a, **k):
        out = orig_forward(*a, **k)
        if out[1] is not None:
            caches.append(out[1])
        return out

    pwe.forward = fwd

    t0 = time.perf_counter()
    with torch.no_grad():
        actions = model.sample_actions(device, obs, noise=noise, num_steps=args.steps)
    print(f"reference sample_actions {time.perf_counter() - t0:.1f}s on {device} {args.dtype}")

    cache = caches[0]
    valid = obs.tokenized_prompt_mask[0].cpu().numpy()
    n_valid_tok = int(valid.sum())
    for i in range(len(cache)):
        k, v = cache[i] if isinstance(cache, (list, tuple)) else (cache.key_cache[i], cache.value_cache[i])
        rec[f"k{i}"] = k.float().cpu().numpy()
        rec[f"v{i}"] = v.float().cpu().numpy()
    for i, f in enumerate(feats):
        rec[f"img{i}"] = f
    for i, h in expert_out.items():
        rec[f"exp{i}"] = h
    rec["v_t0"] = v_list[0]
    rec["actions"] = actions.float().cpu().numpy()
    rec["tokens"] = obs.tokenized_prompt.cpu().numpy()
    rec["token_mask"] = obs.tokenized_prompt_mask.cpu().numpy()
    rec["n_valid_tokens"] = np.array(n_valid_tok)
    rec["state"] = obs.state.cpu().numpy()
    rec["noise"] = noise_np
    for i, k in enumerate(["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]):
        rec[f"pixels{i}"] = obs.images[k].permute(0, 2, 3, 1).float().cpu().numpy()  # NHWC [-1,1]
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **rec)
    print(f"wrote {out} ({len(rec)} arrays), valid tokens {n_valid_tok}")


if __name__ == "__main__":
    main()
