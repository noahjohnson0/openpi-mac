"""Where does bf16 error enter the action chunk? Per-step drift of an MLX bf16 model against
the PyTorch fp32 reference dump (scripts/dump_reference.py).

For each flow step it reports the error of the velocity evaluated on the *reference-free*
bf16 trajectory and on the fp32 trajectory (teacher-forced), so integration drift and
per-evaluation error can be told apart. Run with MLX_ENABLE_TF32=0 so the fp32 model is exact.

  MLX_ENABLE_TF32=0 uv run python scripts/bf16_drift.py --ref ~/.cache/openpi-mac/parity/ref_pi05_fp32.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.model import sinusoidal_time_embedding_np
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.parity import prefix_from_ref


def trajectory(model, ref, steps: int, teacher: list[np.ndarray] | None = None):
    """Returns (x_t per step, v per step). With teacher, v is evaluated at teacher[i]."""
    cache = model.prefill(prefix_from_ref(ref, dense=True), dense=True)
    state, x = mx.array(ref["state"]), mx.array(ref["noise"])
    xs, vs, dt = [], [], -1.0 / steps
    for i in range(steps):
        xi = mx.array(teacher[i]) if teacher is not None else x
        temb = sinusoidal_time_embedding_np(np.full((1,), 1.0 + i * dt), model.cfg.expert.width)
        v = model.velocity(cache, state, xi, temb)
        mx.eval(v)
        xs.append(np.array(xi))
        vs.append(np.array(v))
        x = xi + dt * v
    xs.append(np.array(x))
    return xs, vs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ckpt", default=str(CHECKPOINT_DIR))
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    ref = np.load(Path(args.ref).expanduser())
    f32 = load_pretrained(args.ckpt, dtype="float32")
    xs32, vs32 = trajectory(f32, ref, args.steps)
    print(json.dumps({"fp32_actions_vs_ref": metrics(xs32[-1], ref["actions"])}))
    del f32
    b16 = load_pretrained(args.ckpt, dtype="bfloat16")
    xsb, vsb = trajectory(b16, ref, args.steps)
    _, vsb_tf = trajectory(b16, ref, args.steps, teacher=xs32[:-1])
    for i in range(args.steps):
        print(json.dumps({
            "step": i,
            "x_err": round(metrics(xsb[i], xs32[i])["rel_rms"], 6),
            "v_err_free": round(metrics(vsb[i], vs32[i])["rel_rms"], 6),
            "v_err_teacher": round(metrics(vsb_tf[i], vs32[i])["rel_rms"], 6),
            "v_norm": round(float(np.sqrt((vs32[i] ** 2).mean())), 4),
        }))
    print(json.dumps({"bf16_actions_vs_fp32": metrics(xsb[-1], xs32[-1]),
                      "bf16_actions_vs_ref": metrics(xsb[-1], ref["actions"])}))


if __name__ == "__main__":
    main()
