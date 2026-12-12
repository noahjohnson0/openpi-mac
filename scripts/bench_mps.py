"""Benchmark openpi PyTorch pi0.5 inference on MPS.

uv run python scripts/bench_mps.py --dtype bfloat16 --attn sdpa --steps 10
"""

import argparse
import json
from pathlib import Path
import tempfile
import statistics
import time

import numpy as np
import torch

from openpi_mac.config import Pi0Config
from openpi_mac.tokenizer import PaligemmaTokenizer
from openpi_mac.torch_policy import load_model
from openpi_mac.torch_policy import make_observation
from openpi_mac.torch_policy import sync


def sample_obs(tok, device, n_cams=3, seed=0):
    rng = np.random.default_rng(seed)
    keys = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"][:n_cams]
    images = {k: rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for k in keys}
    state = rng.uniform(-1, 1, 8).astype(np.float32)
    return make_observation(images, "balance on one leg and hop to the red marker", state, tok, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa", choices=["eager", "sdpa"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cams", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--compile", default=None, help="torch.compile mode, e.g. default")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = Pi0Config(dtype=args.dtype, attn_impl=args.attn, pytorch_compile_mode=args.compile)
    model = load_model(cfg, device=device)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    obs = sample_obs(tok, device, args.cams)
    noise = torch.randn(1, cfg.action_horizon, cfg.action_dim, generator=torch.Generator().manual_seed(0)).to(device)

    def run():
        out = model.sample_actions(device, obs, noise=noise, num_steps=args.steps)
        sync(device)
        return out

    t0 = time.perf_counter()
    out = run()
    first = time.perf_counter() - t0
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)

    # Prefix-only timing (vision + PaliGemma prefill) to split the budget.
    from openpi_mac.torch_model import pi0_pytorch as P

    def prefix_only():
        with torch.no_grad():
            images, img_masks, lang, lang_m, _ = model._preprocess_observation(obs, train=False)
            e, pm, am = model.embed_prefix(images, img_masks, lang, lang_m)
            m4 = model._prepare_attention_masks_4d(P.make_att_2d_masks(pm, am))
            pos = torch.cumsum(pm, dim=1) - 1
            model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = args.attn
            model.paligemma_with_expert.forward(
                attention_mask=m4, position_ids=pos, past_key_values=None,
                inputs_embeds=[e.to(model.compute_dtype), None], use_cache=True,
            )
        sync(device)

    prefix_only()
    ptimes = []
    for _ in range(max(3, args.iters // 2)):
        t0 = time.perf_counter()
        prefix_only()
        ptimes.append(time.perf_counter() - t0)

    res = {
        "device": args.device,
        "dtype": args.dtype,
        "attn": args.attn,
        "steps": args.steps,
        "cams": args.cams,
        "compile": args.compile,
        "first_call_s": round(first, 3),
        "median_ms": round(1000 * statistics.median(times), 1),
        "min_ms": round(1000 * min(times), 1),
        "prefix_median_ms": round(1000 * statistics.median(ptimes), 1),
        "finite": bool(torch.isfinite(out).all()),
        "action_abs_mean": float(out.abs().mean()),
    }
    if device.type == "mps":
        res["mps_current_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
        res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    if args.out:
        directory = Path(args.out).parent
        directory.mkdir(parents=True, exist_ok=True)
        prefix = f"{Path(args.out).stem}_{args.device}_{args.dtype}_{args.attn}_s{args.steps}_c{args.cams}_"
        with tempfile.NamedTemporaryFile(prefix=prefix, suffix=".npy", dir=directory, delete=False) as f:
            np.save(f, out.detach().float().cpu().numpy(), allow_pickle=False)
            res["actions_file"] = Path(f.name).name
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
