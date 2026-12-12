"""Parity report for any pi0.5 checkpoint: MLX vs a PyTorch reference dump (scripts/dump_reference.py).

tests/test_parity.py covers pi05_base only; this prints the same metrics for another checkpoint, e.g.
a fine-tune converted with openpi's examples/convert_jax_model_to_pytorch.py:

  python scripts/dump_reference.py --device cpu --dtype float32 --ckpt ~/.cache/openpi-mac/pi05_libero \
      --out ~/.cache/openpi-mac/parity/ref_pi05_libero_fp32.npz
  MLX_ENABLE_TF32=0 python scripts/parity_report.py ~/.cache/openpi-mac/pi05_libero \
      ~/.cache/openpi-mac/parity/ref_pi05_libero_fp32.npz --dtype float32

CKPT is a PyTorch-format dir/file or an MLX-converted dir. Prints the worst relative RMS per activation
group and the full metrics for the first-step velocity and the action chunk, as one JSON line.
On GPUs with matmul units MLX runs fp32 matmuls as TF32 unless MLX_ENABLE_TF32=0.
"""

from __future__ import annotations

import argparse
import json
import os

import mlx.core as mx
import numpy as np

from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.parity import compare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("ref")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--sparse", action="store_true", help="padded (non-dense) prefix path")
    args = ap.parse_args()
    model = load_pretrained(args.ckpt, dtype=args.dtype)
    with np.load(os.path.expanduser(args.ref)) as reference:
        ref_model = str(reference["reference_model"]) if "reference_model" in reference else "unrecorded"
        steps = int(reference["steps"]) if "steps" in reference else 10
        res = compare(model, reference, dense=not args.sparse, num_steps=steps)
    groups: dict[str, float] = {}
    for k, v in res.items():
        if not np.isfinite(list(v.values())).all():
            raise ValueError(f"nonfinite parity metric in {k}")
        g = k.split("_")[0]
        groups[g] = max(groups.get(g, 0.0), v["rel_rms"])
    print(json.dumps({
        "reference_model": ref_model, "ckpt": args.ckpt, "dtype": model.cfg.dtype, "dense": not args.sparse, "mlx": mx.__version__,
        "MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32", "default"),
        "worst_rel_rms": {g: float(f"{v:.3g}") for g, v in groups.items()},
        "velocity_step0": {k: float(f"{v:.4g}") for k, v in res["velocity_step0"].items()},
        "actions": {k: float(f"{v:.4g}") for k, v in res["actions"].items()},
    }))


if __name__ == "__main__":
    main()
