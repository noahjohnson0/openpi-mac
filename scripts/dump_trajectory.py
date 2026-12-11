"""Dump the per-step flow trajectory (x_t and velocity at every Euler step) of the openpi
PyTorch model on the synthetic inputs fixed_inputs(seed) for several seeds, together with the
model inputs, for comparing bf16 drift between backends (scripts/bf16_ablate.py).

  uv run python scripts/dump_trajectory.py --device mps --dtype bfloat16 --seeds 16 \
      --out ~/.cache/openpi-mac/parity/traj_pi05_bf16_mps.npz

Keys per seed s: s{s}_x{i} / s{s}_v{i} (x_t and v_t at step i), s{s}_actions, and the inputs
s{s}_tokens, s{s}_token_mask, s{s}_state, s{s}_noise, s{s}_pixels{c} (NHWC in [-1, 1]).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.config import Pi0Config
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from openpi_mac.tokenizer import PaligemmaTokenizer
from openpi_mac.torch_policy import load_model
from openpi_mac.torch_policy import make_observation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ckpt", default=str(CHECKPOINT_DIR))
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Pi0Config(pi05=True, dtype=args.dtype, attn_impl="eager", max_token_len=200)
    ckpt = Path(args.ckpt).expanduser()
    ckpt = ckpt / "model.safetensors" if ckpt.is_dir() else ckpt
    device = torch.device(args.device)
    model = load_model(cfg, checkpoint=ckpt, device=device)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    rec = {}
    orig = model.denoise_step
    steps: list[tuple[np.ndarray, np.ndarray]] = []

    def denoise_step(state, prefix_pad_masks, past_key_values, x_t, timestep):
        v = orig(state, prefix_pad_masks, past_key_values, x_t, timestep)
        steps.append((x_t.float().cpu().numpy(), v.float().cpu().numpy()))
        return v

    model.denoise_step = denoise_step
    for seed in range(args.seeds):
        images, state, noise_np = fixed_inputs(seed=seed, action_horizon=cfg.action_horizon)
        obs = make_observation(images, PROMPT, state, tok, device, pi05=True)
        steps.clear()
        with torch.no_grad():
            actions = model.sample_actions(device, obs, noise=torch.from_numpy(noise_np).to(device), num_steps=args.steps)
        p = f"s{seed}_"
        for i, (x, v) in enumerate(steps):
            rec[f"{p}x{i}"], rec[f"{p}v{i}"] = x, v
        rec[f"{p}actions"] = rec[f"{p}x{args.steps}"] = actions.float().cpu().numpy()
        rec[f"{p}tokens"] = obs.tokenized_prompt.cpu().numpy()
        rec[f"{p}token_mask"] = obs.tokenized_prompt_mask.cpu().numpy()
        rec[f"{p}n_valid_tokens"] = np.array(int(obs.tokenized_prompt_mask.sum()))
        rec[f"{p}state"] = obs.state.cpu().numpy()
        rec[f"{p}noise"] = noise_np
        for c, k in enumerate(["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]):
            rec[f"{p}pixels{c}"] = obs.images[k].permute(0, 2, 3, 1).float().cpu().numpy()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **rec)
    print(f"wrote {out} ({len(rec)} arrays)")


if __name__ == "__main__":
    main()
