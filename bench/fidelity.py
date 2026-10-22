"""Action fidelity: compare an MLX config's action chunks against the bf16 baseline and a PyTorch fp32 reference.

Fixed sample set: 20 LIBERO frames (5 episodes x 4 time points; 3rd camera = flipped base frame) plus 4
synthetic `fixed_inputs(seed)` observations, each with its own fixed noise.

  python bench/fidelity.py dump-torch                     # PyTorch fp32 reference on MPS (once)
  python bench/fidelity.py dump --name baseline           # bf16, 10 steps, unfused, bucket 32 (once)
  python bench/fidelity.py check --name fuse-expert --fuse expert [--steps 5 ...]

`check` dumps the config's actions and prints MSE / max-abs / cosine vs the baseline and vs torch, appending a
record to results/fidelity.jsonl. Baseline-vs-torch is the bf16 noise floor for the exact tier.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
from run import add_mlx_args  # noqa: E402
from run import build_policy  # noqa: E402

from openpi_mac.mlx_pi.runtime import resize_with_pad  # noqa: E402
from openpi_mac.sample import CAMERAS  # noqa: E402
from openpi_mac.sample import PROMPT  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402

DATA = Path("~/.cache/openpi-mac/data/libero").expanduser()
OUT = Path("~/.cache/openpi-mac/fidelity").expanduser()
N_EPISODES, N_TIMES, N_SYNTH = 5, 4, 4


def _decode(cell) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def samples() -> list[tuple[dict, str, np.ndarray, np.ndarray]]:
    """[(images {cam: 224x224 uint8}, prompt, normalized state, noise [1, 50, 32])]."""
    import pyarrow.parquet as pq

    tasks = {}
    for line in (DATA / "meta" / "tasks.jsonl").read_text().splitlines():
        t = json.loads(line)
        tasks[t["task_index"]] = t["task"]
    stats = json.loads((DATA / "norm_stats.json").read_text())["norm_stats"]["state"]
    q01, q99 = np.array(stats["q01"], np.float32), np.array(stats["q99"], np.float32)
    files = sorted(DATA.glob("data/chunk-*/episode_*.parquet"))
    picks = [files[round(i * (len(files) - 1) / (N_EPISODES - 1))] for i in range(N_EPISODES)]
    rng = np.random.default_rng(1234)
    out = []
    for f in picks:
        t = pq.read_table(f).to_pylist()
        for j in range(N_TIMES):
            row = t[round(j * (len(t) - 1) / (N_TIMES - 1))]
            base, wrist = resize_with_pad(_decode(row["image"])), resize_with_pad(_decode(row["wrist_image"]))
            images = {CAMERAS[0]: base, CAMERAS[1]: wrist, CAMERAS[2]: np.ascontiguousarray(base[:, ::-1])}
            # openpi quantile normalization to [-1, 1]
            state = ((np.array(row["state"], np.float32) - q01) / (q99 - q01 + 1e-6) * 2 - 1).clip(-1, 1)
            noise = rng.standard_normal((1, 50, 32)).astype(np.float32)
            out.append((images, tasks[row["task_index"]], state, noise))
    for seed in range(N_SYNTH):
        images, state, noise = fixed_inputs(seed=100 + seed)
        out.append((images, PROMPT, state, noise))
    return out


def run_mlx(args) -> np.ndarray:
    pol = build_policy(args)
    return np.stack([pol(im, pr, st, nz) for im, pr, st, nz in samples()])


def run_torch() -> np.ndarray:
    import torch

    from openpi_mac.config import Pi0Config
    from openpi_mac.tokenizer import PaligemmaTokenizer
    from openpi_mac.torch_policy import load_model
    from openpi_mac.torch_policy import make_observation

    dev = torch.device("mps")
    cfg = Pi0Config(dtype="float32", attn_impl="sdpa")
    model = load_model(cfg, device=dev)
    tok = PaligemmaTokenizer(cfg.max_token_len)
    outs = []
    with torch.no_grad():
        for im, pr, st, nz in samples():
            obs = make_observation(im, pr, st, tok, dev)
            a = model.sample_actions(dev, obs, noise=torch.from_numpy(nz).to(dev), num_steps=10)
            outs.append(a[0].float().cpu().numpy())
    return np.stack(outs)


def metrics(a: np.ndarray, ref: np.ndarray, dims: int = 8) -> dict:
    """Per-sample metrics over the first `dims` action dims (the rest is padding the robot never sees)."""
    a, ref = a[..., :dims].astype(np.float64), ref[..., :dims].astype(np.float64)
    mse = ((a - ref) ** 2).mean(axis=(1, 2))
    mx_abs = np.abs(a - ref).max(axis=(1, 2))
    fa, fr = a.reshape(len(a), -1), ref.reshape(len(ref), -1)
    cos = (fa * fr).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fr, axis=1) + 1e-12)
    return {"mse_mean": float(mse.mean()), "mse_worst": float(mse.max()), "max_abs": float(mx_abs.max()),
            "cos_min": float(cos.min()), "cos_mean": float(cos.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["dump-torch", "dump", "check"])
    ap.add_argument("--name", default="baseline")
    add_mlx_args(ap)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "dump-torch":
        np.save(OUT / "torch_fp32.npy", run_torch())
        return
    acts = run_mlx(args)
    np.save(OUT / f"{args.name}.npy", acts)
    if args.mode == "dump":
        return
    rec = {"name": args.name, "config": {k: v for k, v in vars(args).items() if k not in ("mode", "name")}}
    for ref in ("baseline", "torch_fp32"):
        f = OUT / f"{ref}.npy"
        if f.exists():
            rec[f"vs_{ref}"] = metrics(acts, np.load(f))
    rec["env"] = {"git_commit": harness.environment()["git_commit"]}
    with open(harness.RESULTS / "fidelity.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k.startswith("vs_")}, indent=1))


if __name__ == "__main__":
    main()
