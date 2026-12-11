"""MLX matmul microbenchmark: achieved TFLOPS and effective GB/s for given GEMM shapes.

Each shape is timed as y = x @ w.T (the nn.Linear layout used by the model), cycling over enough
distinct weight matrices that the working set exceeds the GPU's system-level cache, so weights
stream from DRAM as they do in a forward pass. `--chain` matmuls are evaluated per graph to amortize
launch and sync overhead.

  python scripts/matmul_bench.py                                 # pi0.5 prefill + expert shapes, bf16
  python scripts/matmul_bench.py --dtypes bfloat16 float16 float32 --shapes 832x2048x16384 50x1024x4096

Useful environment variables (read by MLX at startup):
  MLX_ENABLE_TF32=0                 fp32 matmuls in full fp32 instead of TF32 (on GPUs with matmul units)
  MLX_METAL_GPU_ARCH=applegpu_g16s  override the detected GPU architecture (MLX >= 0.32.5); a gen-16
                                    name turns off the Neural Accelerator (NAX) kernels on M5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import mlx.core as mx

DEFAULT_SHAPES = ["832x2048x16384", "50x1024x4096"]  # (M, K, N): Gemma-2B MLP up-proj at prefill, expert MLP


def bench(m: int, k: int, n: int, dtype, chain: int, reps: int, ws_mb: float) -> dict:
    itemsize = mx.zeros((1,), dtype=dtype).itemsize
    w_bytes = n * k * itemsize
    n_w = max(1, min(chain, int(ws_mb * 2**20 // w_bytes) + 1))
    mx.random.seed(0)
    ws = [(mx.random.normal((n, k)) * 0.02).astype(dtype) for _ in range(n_w)]
    x = mx.random.normal((m, k)).astype(dtype)
    mx.eval(ws, x)

    def step():
        outs = [x @ ws[i % n_w].T for i in range(chain)]
        mx.eval(outs)

    for _ in range(3):
        step()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        step()
        ts.append((time.perf_counter() - t0) / chain)
    t = statistics.median(ts)
    flops = 2 * m * n * k
    bytes_moved = (m * k + n * k + m * n) * itemsize
    return {
        "shape": f"{m}x{k}x{n}",
        "dtype": str(dtype).split(".")[-1],
        "us_per_matmul": round(t * 1e6, 2),
        "tflops": round(flops / t / 1e12, 2),
        "gbps": round(bytes_moved / t / 1e9, 1),
        "distinct_weights": n_w,
        "chain": chain,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES, help="MxKxN")
    ap.add_argument("--dtypes", nargs="+", default=["bfloat16"])
    ap.add_argument("--chain", type=int, default=32, help="matmuls per evaluated graph")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--working-set-mb", type=float, default=512, help="weights cycled per graph, MB")
    args = ap.parse_args()
    info = mx.device_info()
    env = {k: os.environ[k] for k in ("MLX_ENABLE_TF32", "MLX_METAL_GPU_ARCH") if k in os.environ}
    print(json.dumps({"mlx": mx.__version__, "device": info.get("device_name"), "arch": info.get("architecture"),
                      "env": env}))
    for s in args.shapes:
        m, k, n = (int(v) for v in s.split("x"))
        for d in args.dtypes:
            print(json.dumps(bench(m, k, n, getattr(mx, d), args.chain, args.reps, args.working_set_mb)), flush=True)


if __name__ == "__main__":
    main()
