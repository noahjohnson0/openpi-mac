"""Can the CPU take the prefix's last rows from the Metal engine? Times the Gemma MLP projections of one layer for
the text rows in Accelerate (float32, which uses the CPU's matrix unit), interleaved with the engine's GPU kernels
for the whole prefix.

The two-camera prefix is 512 image rows plus the text rows, and the GPU runs the text rows as one short tile.
Moving them to the CPU can only shorten the chunk if the CPU finishes them before the GPU finishes all rows.
Writes one component record.

    python bench/cpu_tail.py --checkpoint CKPT --out results/x.jsonl
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

import numpy as np  # noqa: E402

from openpi_mac.metal_engine.engine import Pi05Engine  # noqa: E402
from openpi_mac.preprocess import to_model_pixels  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402

ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
ROW_MAJOR, NO_TRANS, TRANS = 101, 111, 112


def sgemm(lib: ctypes.CDLL, x: np.ndarray, w: np.ndarray, y: np.ndarray) -> None:
    """y[m, n] = x[m, k] @ w[n, k].T"""
    def ptr(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    (m, k), n = x.shape, w.shape[0]
    lib.cblas_sgemm(ROW_MAJOR, NO_TRANS, TRANS, m, n, k, ctypes.c_float(1), ptr(x), k, ptr(w), k,
                    ctypes.c_float(0), ptr(y), n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--text", type=int, default=12, help="prompt tokens, the rows the CPU computes")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--idle-before", type=float, default=4, help="seconds between the setup and the system snapshot")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    engine = Pi05Engine(args.checkpoint, cameras=2, horizon=10, steps=10)
    images, _, noise = fixed_inputs(seed=0, cams=2, action_horizon=10)
    pixels = np.stack([to_model_pixels(i) for i in images.values()])
    engine(pixels, np.arange(2, 2 + args.text), noise.reshape(10, -1))
    prog = engine.program(2, args.text)
    # A layer's gate_up is one dispatch; its down is a split GEMM and the reduction.
    roles = np.array(prog.roles)
    gate_up, down = np.flatnonzero(roles == "prefill.gate_up"), np.flatnonzero(roles == "prefill.down")
    layers = len(gate_up)
    spans = {"gate_up": (gate_up[args.layer], gate_up[args.layer] + 1),
             "down": (down[len(down) // layers * args.layer], down[len(down) // layers * (args.layer + 1) - 1] + 1)}

    lib = ctypes.CDLL(ACCELERATE)
    mlp = f"vlm.layers.{args.layer}.mlp"
    weights = {"gate_up": np.concatenate([engine.ck.f32(f"{mlp}.{n}_proj.weight") for n in ("gate", "up")]),
               "down": np.ascontiguousarray(engine.ck.f32(f"{mlp}.down_proj.weight"))}
    rng = np.random.default_rng(0)
    xs = {n: rng.standard_normal((args.text, w.shape[1])).astype(np.float32) for n, w in weights.items()}
    ys = {n: np.zeros((args.text, w.shape[0]), np.float32) for n, w in weights.items()}
    time.sleep(args.idle_before)
    before = harness.system_snapshot()
    times: dict[str, list[float]] = {f"{d}_{n}": [] for n in weights for d in ("cpu_text_rows", "gpu_all_rows")}
    for _ in range(args.warmup + args.iters):
        for name, w in weights.items():
            t0 = time.perf_counter()
            sgemm(lib, xs[name], w, ys[name])
            times[f"cpu_text_rows_{name}"].append((time.perf_counter() - t0) * 1e3)
            first, last = (int(i) for i in spans[name])
            times[f"gpu_all_rows_{name}"].append(prog.run(first=first, last=last).gpu_ms)
    after = harness.system_snapshot()
    for name, w in weights.items():
        if not np.allclose(ys[name], xs[name] @ w.T, rtol=1e-3, atol=1e-2):
            raise SystemExit(f"{name}: wrong CPU result")
    allocated = round(engine.ctx.device_allocated() / 1e9, 2)
    result = {"kind": "component profile", "framework": "metal-engine", "dtype": "bfloat16", "cpu_dtype": "float32",
              "checkpoint": harness.checkpoint_id(args.checkpoint), "cams": 2, "prompt_tokens": args.text,
              "horizon": 10, "steps": 10, "input_seed": 0, "layer": args.layer,
              "shapes_nk": {n: list(w.shape) for n, w in weights.items()},
              "warmup": args.warmup, "iters": args.iters,
              "boundary": "one projection of one prefix layer: CPU wall time for the text rows, GPU time for all rows",
              "peak_mem_gb": allocated, "active_mem_gb": allocated,
              "memory": {"source": "metal-engine device allocation", **(harness.process_footprint() or {})},
              **{k: harness.timing_stats(v[args.warmup:], args.warmup) for k, v in times.items()}}
    harness.record("cpu_prefix_tail_vs_engine", result, before, after, args.out)


if __name__ == "__main__":
    main()
