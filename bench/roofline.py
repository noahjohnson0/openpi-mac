"""Roofline of the Metal engine's π0.5 chunk on this Mac.

Measures the GPU's attainable bf16 matmul rate and memory bandwidth, then the engine program's GPU time per
stage (vision, prefill, denoise) and per kernel, and sets each against the stage's arithmetic (FLOPs counted
from the model shapes) and its weight traffic (every weight read once per use; denoise reads the expert
weights once per flow step). The `floor` fields divide those by the measured rates. Bandwidth is measured on
data larger than the caches, so a kernel that rereads a small weight, such as an expert projection
repeated alone, can run below its memory floor, probably because the weight stays in the system cache. Writes one record per run.

    python bench/roofline.py --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 --out results/x.jsonl
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

import numpy as np  # noqa: E402

from openpi_mac.config import DATA_HOME  # noqa: E402

BF16 = 2
WARMUP = 5


def model_work(cfg: dict, cams: int, text: int, horizon: int, steps: int) -> dict:
    """FLOPs (2 per multiply-add) and minimum bytes of each stage at batch 1."""
    v, g, e = cfg["vision"], cfg["vlm"], cfg["expert"]
    patches = (v["image_size"] // v["patch_size"]) ** 2
    img = cams * patches
    w, f = v["width"], v["mlp_dim"]
    vis_linear = 4 * w * w + 2 * w * f
    vis_params = v["depth"] * vis_linear + 3 * v["patch_size"] ** 2 * w + w * g["width"]
    vis_gemm = 2 * img * (v["depth"] * vis_linear + 3 * v["patch_size"] ** 2 * w + w * g["width"])
    vis_attn = 2 * 2 * cams * patches * patches * w * v["depth"]
    prefix = img + text
    gw, gf, ghd, gh = g["width"], g["mlp_dim"], g["head_dim"], g["num_heads"]
    kv = 2 * gw * ghd  # one KV head
    layer = gw * gh * ghd + kv + gh * ghd * gw + 3 * gw * gf
    # The last layer only needs its keys and values.
    pre_params = (g["depth"] - 1) * layer + kv
    pre_gemm = 2 * prefix * pre_params
    pre_attn = 2 * 2 * prefix * prefix * gh * ghd * (g["depth"] - 1)
    ew, ef, ehd, eh = e["width"], e["mlp_dim"], e["head_dim"], e["num_heads"]
    elayer = ew * eh * ehd + 2 * ew * ehd + eh * ehd * ew + 3 * ew * ef
    den_params = e["depth"] * elayer
    den_gemm = 2 * horizon * den_params * steps
    keys = prefix + horizon
    den_attn = 2 * 2 * horizon * keys * eh * ehd * e["depth"] * steps
    kv_bytes = e["depth"] * keys * 2 * ehd * BF16
    return {
        "vision": {"gemm_flops": vis_gemm, "attention_flops": vis_attn, "weight_bytes": vis_params * BF16,
                   "tokens": img},
        "prefill": {"gemm_flops": pre_gemm, "attention_flops": pre_attn, "weight_bytes": pre_params * BF16,
                    "tokens": prefix},
        "denoise": {"gemm_flops": den_gemm, "attention_flops": den_attn,
                    # Ten sequential steps each stream every expert weight and the prefix KV cache.
                    "weight_bytes": steps * (den_params * BF16 + kv_bytes), "tokens": horizon},
    }


def operation_work(cfg: dict, cams: int, text: int, horizon: int, steps: int) -> dict:
    """(FLOPs, weight bytes) of each projection and attention over the whole chunk, keyed like the
    engine's dispatch roles."""
    v, g, e = cfg["vision"], cfg["vlm"], cfg["expert"]
    img = cams * (v["image_size"] // v["patch_size"]) ** 2
    prefix = img + text
    w, f, gw, gf = v["width"], v["mlp_dim"], g["width"], g["mlp_dim"]
    q, kv = g["num_heads"] * g["head_dim"], g["head_dim"]
    ew, ef, eq = e["width"], e["mlp_dim"], e["num_heads"] * e["head_dim"]
    nv, ng, ne = v["depth"], g["depth"], e["depth"]

    def proj(rows, n, k, layers, uses=1):
        return 2 * rows * n * k * layers * uses, n * k * BF16 * layers * uses

    keys = prefix + horizon
    return {
        "vision.qkv": proj(img, 3 * w, w, nv), "vision.o": proj(img, w, w, nv),
        "vision.fc1": proj(img, f, w, nv), "vision.fc2": proj(img, w, f, nv),
        "vision.attention": (4 * img * (img // cams) * w * nv, 0),
        # The last layer projects only k and v.
        "prefill.qkv": proj(prefix, q + 2 * kv, gw, ng - 1), "prefill.kv": proj(prefix, 2 * kv, gw, 1),
        "prefill.o": proj(prefix, gw, q, ng - 1), "prefill.gate_up": proj(prefix, 2 * gf, gw, ng - 1),
        "prefill.down": proj(prefix, gw, gf, ng - 1),
        "prefill.attention": (4 * prefix * prefix * q * (ng - 1), 0),
        "denoise.qkv": proj(horizon, eq + 2 * e["head_dim"], ew, ne, steps), "denoise.o": proj(horizon, ew, eq, ne, steps),
        "denoise.gate_up": proj(horizon, 2 * ef, ew, ne, steps), "denoise.down": proj(horizon, ew, ef, ne, steps),
        "denoise.attention": (4 * horizon * keys * eq * ne * steps, 2 * keys * e["head_dim"] * BF16 * ne * steps),
    }


def gpu_ms(fn, reps: int = 20) -> float:
    for _ in range(WARMUP):
        fn()
    return statistics.median(fn() for _ in range(reps))


def measure_peaks(ctx) -> dict:
    """Best measured bf16 GEMM rate (the engine's kernel and MLX) and memory bandwidth (MLX read and
    copy, and the engine's few-row GEMM streaming a large weight)."""
    import mlx.core as mx

    from openpi_mac.metal_engine import ops

    from openpi_mac.metal_engine.dtypes import to_bf16

    rng = np.random.default_rng(0)

    def random_bf16(*shape):  # random data: a GEMM over zeros can run at a different clock
        return to_bf16((rng.standard_normal(shape) * 0.1).astype(np.float32))

    out = {}
    m = n = k = 4096
    a, b = ctx.array(random_bf16(m, k)), ops.weight(ctx, random_bf16(n, k), transpose_b=True)
    d = ctx.alloc(m * n * BF16)
    best = 0.0
    tiles = [None] if ctx.simd else [ops.GemmTile(64, 128, 256, 2, 4, 4), ops.GemmTile(128, 128, 512, 4, 4, 4),
                                     ops.GemmTile(128, 256, 256, 4, 4, 4), ops.GemmTile(64, 256, 256, 2, 4, 4)]
    for tile in tiles:
        prog = ctx.program()
        for _ in range(10):
            if ctx.simd:
                ops.matmul(ctx, prog, a, b, d, m, n, k, transpose_b=True)
            else:
                ops.gemm(ctx, prog, a, b, d, m, n, k, transpose_b=True, tile=tile)
        ms = gpu_ms(lambda: prog.run().gpu_ms) / 10
        best = max(best, 2 * m * n * k / ms / 1e9)
    out["engine_gemm_tflops"] = round(best, 1)

    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    y = mx.random.normal((n, k)).astype(mx.bfloat16)
    mx.eval(x, y)

    def mlx_time(f, reps=20):
        ts = []
        for i in range(reps + 3):
            t0 = time.perf_counter()
            mx.eval(f())
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts[3:])

    out["mlx_gemm_tflops"] = round(2 * m * n * k / mlx_time(lambda: x @ y.T) / 1e12, 1)
    big = mx.random.normal((1 << 28,))  # 1 GiB of float32
    mx.eval(big)
    out["mlx_read_gbps"] = round(big.nbytes / mlx_time(lambda: mx.sum(big)) / 1e9, 1)
    out["mlx_copy_gbps"] = round(2 * big.nbytes / mlx_time(lambda: big + 1) / 1e9, 1)
    big = x = y = None  # free them before the next measurement
    mx.clear_cache()

    # Few-row GEMM over a 256 MiB weight: the access pattern of the denoise projections.
    rows, n, k = 16, 16384, 8192
    w, xa = ops.weight(ctx, random_bf16(n, k), transpose_b=True), ctx.array(random_bf16(rows, k))
    yd = ctx.alloc(rows * n * BF16)
    prog = ctx.program()
    for _ in range(4):
        ops.gemm_thin(ctx, prog, xa, w, yd, rows, n, k, tile=ops.ThinTile(1, 2, 4))
    out["engine_thin_gemm_gbps"] = round(4 * n * k * BF16 / gpu_ms(lambda: prog.run().gpu_ms) / 1e6, 1)
    return out


def profile_engine(engine, cams: int, text: int, reps: int) -> dict:
    """GPU time of the whole program, of each stage run alone, and of every dispatch run alone."""
    from openpi_mac.preprocess import to_model_pixels
    from openpi_mac.sample import fixed_inputs

    images, _, noise = fixed_inputs(seed=0, cams=cams, action_horizon=engine.horizon)
    pixels = np.stack([to_model_pixels(i) for i in images.values()])
    tokens = np.arange(2, 2 + text)
    engine(pixels, tokens, noise.reshape(engine.horizon, -1))
    prog = engine.program(cams, text)
    roles = prog.roles
    stage_of = [role.split(".")[0] for role in roles]
    bounds = {}
    for i, stage in enumerate(stage_of):
        a, _ = bounds.get(stage, (i, i))
        bounds[stage] = (a, i + 1)
    if any(stage_of[a:b].count(stage) != b - a for stage, (a, b) in bounds.items()):
        raise ValueError("stages are not contiguous")
    whole = gpu_ms(lambda: prog.run().gpu_ms, reps)
    alone = np.array([gpu_ms(lambda i=i: prog.run(first=i, last=i + 1).gpu_ms, 5) for i in range(len(roles))])
    stages = {}
    for stage, (a, b) in bounds.items():
        parts = collections.defaultdict(lambda: [0, 0.0, set()])
        for i in range(a, b):
            part = parts[roles[i].split(".", 1)[1]]
            part[0] += 1
            part[1] += alone[i]
            part[2].add(prog.labels[i])
        stages[stage] = {
            "gpu_ms": round(gpu_ms(lambda a=a, b=b: prog.run(first=a, last=b).gpu_ms, reps), 3),
            "dispatches": b - a, "isolated_sum_ms": round(float(alone[a:b].sum()), 3),
            "operations": {name: {"dispatches": c, "isolated_ms": round(t, 3), "kernels": sorted(k)}
                           for name, (c, t, k) in sorted(parts.items(), key=lambda kv: -kv[1][1])},
        }
    return {"program_gpu_ms": round(whole, 3), "dispatches": len(roles), "stages": stages}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DATA_HOME / "pi05_libero_mlx_bf16")
    ap.add_argument("--cams", type=int, default=2)
    ap.add_argument("--text", type=int, default=12, help="prompt tokens")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--reps", type=int, default=30, help="timed runs of the program and of each stage")
    ap.add_argument("--idle-before", type=float, default=10, help="seconds between the setup and the system snapshot")
    ap.add_argument("--out", type=Path, default=harness.RESULTS / "metal_engine_roofline.jsonl")
    args = ap.parse_args()

    from openpi_mac.metal_engine.engine import Pi05Engine

    engine = Pi05Engine(args.checkpoint, cameras=args.cams, horizon=args.horizon, steps=args.steps)
    time.sleep(args.idle_before)
    before = harness.system_snapshot()
    peaks = measure_peaks(engine.ctx)
    prof = profile_engine(engine, args.cams, args.text, args.reps)
    work = model_work(engine.ck.config, args.cams, args.text, args.horizon, args.steps)
    flops_peak = peaks["engine_gemm_tflops"] * 1e12
    bw_peak = max(peaks["mlx_read_gbps"], peaks["engine_thin_gemm_gbps"]) * 1e9
    floor_total = 0.0
    for stage, w in work.items():
        s = prof["stages"][stage]
        flops = w["gemm_flops"] + w["attention_flops"]
        compute_ms = flops / flops_peak * 1e3
        memory_ms = w["weight_bytes"] / bw_peak * 1e3
        floor = max(compute_ms, memory_ms)
        floor_total += floor
        s.update(gflop=round(flops / 1e9, 1), weight_mb=round(w["weight_bytes"] / 1e6, 1),
                 intensity_flop_per_byte=round(flops / w["weight_bytes"], 1),
                 compute_floor_ms=round(compute_ms, 3), memory_floor_ms=round(memory_ms, 3),
                 bound="compute" if compute_ms >= memory_ms else "memory",
                 achieved_tflops=round(flops / s["gpu_ms"] / 1e9, 1),
                 achieved_gbps=round(w["weight_bytes"] / s["gpu_ms"] / 1e6, 1),
                 fraction_of_floor=round(floor / s["gpu_ms"], 3), tokens=w["tokens"])
        print(f"{stage:8s} {s['gpu_ms']:7.2f} ms  {s['gflop']:8.1f} GFLOP {s['weight_mb']:8.1f} MB  "
              f"floor {floor:6.2f} ms ({s['bound']})  achieved {s['achieved_tflops']:5.1f} TFLOPS "
              f"{s['achieved_gbps']:6.1f} GB/s  {100 * s['fraction_of_floor']:5.1f}% of floor")
    for name, (flops, nbytes) in operation_work(engine.ck.config, args.cams, args.text, args.horizon,
                                                 args.steps).items():
        stage, op = name.split(".", 1)
        entry = prof["stages"][stage]["operations"].get(op)
        if entry is None:
            continue
        ms = entry["isolated_ms"]
        entry.update(gflop=round(flops / 1e9, 2), weight_mb=round(nbytes / 1e6, 1),
                     tflops=round(flops / ms / 1e9, 1), gbps=round(nbytes / ms / 1e6, 1),
                     floor_ms=round(max(flops / flops_peak, nbytes / bw_peak) * 1e3, 3))
    for stage, s in prof["stages"].items():
        for op, entry in s["operations"].items():
            extra = (f"{entry['tflops']:6.1f} TFLOPS {entry['gbps']:7.1f} GB/s floor {entry['floor_ms']:6.2f}"
                     if "tflops" in entry else "")
            print(f"  {stage}.{op:12s} x{entry['dispatches']:5d} {entry['isolated_ms']:7.2f} ms  {extra}")
    print(f"program {prof['program_gpu_ms']:.2f} ms; sum of stage floors {floor_total:.2f} ms; peaks {peaks}")
    result = {"kind": "component profile", "framework": "metal-engine", "dtype": "bfloat16",
              "checkpoint": harness.checkpoint_id(args.checkpoint), "cams": args.cams, "prompt_tokens": args.text,
              "horizon": args.horizon, "steps": args.steps, "input_seed": 0, "noise_seed": 0,
              "warmup": WARMUP, "iters": args.reps,
              "boundary": "GPU time of the recorded engine program (no host work)", "peaks": peaks,
              "floor_ms": round(floor_total, 3), **prof,
              "kernels": engine.ctx.kernels, "metal_library": harness.checkpoint_id(engine.ctx.library_path)}
    harness.record("metal_engine_roofline", result, before, harness.system_snapshot(), args.out)


if __name__ == "__main__":
    main()
