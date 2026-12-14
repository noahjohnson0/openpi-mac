"""Can the Neural Engine take a camera from the Metal engine? Times SigLIP for one camera on the ANE (fp16 Core ML
export, openpi_mac.ane.export) beside the engine's SigLIP stage for one and two cameras on the GPU, interleaved. Core ML may use the CPU as well
(CPU_AND_NE).

Running one camera on each device can only shorten a two-camera chunk if the ANE finishes its camera before the
GPU would finish both. The export must carry the digest of the checkpoint's vision weights. Writes one component record.

    python bench/ane_vision.py --checkpoint CKPT --ane-model siglip.mlpackage --out results/x.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

import numpy as np  # noqa: E402

from openpi_mac.ane.runtime import AneVision  # noqa: E402
from openpi_mac.metal_engine.engine import Pi05Engine  # noqa: E402
from openpi_mac.mlx_pi.convert import load_pretrained  # noqa: E402
from openpi_mac.preprocess import to_model_pixels  # noqa: E402
from openpi_mac.sample import fixed_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--ane-model", type=Path, required=True, help=".mlpackage exported from the same checkpoint")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--idle-before", type=float, default=10, help="seconds between the setup and the system snapshot")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.ane_model.suffix != ".mlpackage":
        ap.error("--ane-model must be the exported .mlpackage")

    engine = Pi05Engine(args.checkpoint, cameras=2, horizon=10, steps=10)
    images, _, _ = fixed_inputs(seed=0, cams=2, action_horizon=10)
    pixels = np.stack([to_model_pixels(i) for i in images.values()])
    engine.vision.set_pixels(pixels)
    programs = {n: engine.vision.record(images=n) for n in (1, 2)}
    ane = AneVision(args.ane_model, load_pretrained(args.checkpoint).vision)  # refuses another checkpoint's export
    time.sleep(args.idle_before)
    before = harness.system_snapshot()
    times: dict[str, list[float]] = {"ane_1_camera": [], "gpu_1_camera": [], "gpu_2_cameras": []}
    for _ in range(args.warmup + args.iters):
        t0 = time.perf_counter()
        ane.encode(pixels[:1])
        times["ane_1_camera"].append((time.perf_counter() - t0) * 1e3)
        times["gpu_1_camera"].append(programs[1].run().wall_ms)
        times["gpu_2_cameras"].append(programs[2].run().wall_ms)
    after = harness.system_snapshot()
    ane.close()
    result = {"kind": "component profile", "framework": "metal-engine", "dtype": "bfloat16", "ane_dtype": "float16",
              "ane_model": harness.checkpoint_id(args.ane_model / "Data/com.apple.CoreML/weights/weight.bin"),
              "ane_compute_units": "CPU_AND_NE",
              "checkpoint": harness.checkpoint_id(args.checkpoint), "cams": 2, "prompt_tokens": 0, "input_seed": 0,
              "warmup": args.warmup, "iters": args.iters, "boundary": "host wall time of the SigLIP stage alone",
              "peak_mem_gb": round(engine.ctx.device_allocated() / 1e9, 2),
              "active_mem_gb": round(engine.ctx.device_allocated() / 1e9, 2),
              "memory": {"source": "Metal allocations of this process, MLX model of the export check included; Core ML memory is only in "
                                   "the footprint",
                         **(harness.process_footprint() or {})},
              **{k: harness.timing_stats(v[args.warmup:], args.warmup) for k, v in times.items()}}
    harness.record("ane_siglip_vs_engine", result, before, after, args.out)


if __name__ == "__main__":
    main()
