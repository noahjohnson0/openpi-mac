"""Measure the host-side (non-GPU) cost of a policy call and of the serving path, and compare hosts.

Run under the GPU lock from the repository root on an idle machine, after native/metal_engine/build.sh.

  python bench/host_overhead.py dispatch --out .scratch/host.jsonl
  python bench/host_overhead.py policy --cams 2 --horizon 10 --no-discrete-state-input --tuned \
      --expert-attention split-kv --out .scratch/host.jsonl
  python bench/host_overhead.py server --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
      --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --tuned --expert-attention split-kv \
      --out .scratch/host.jsonl

dispatch: the same tiny kernel dispatched N times in dependent order from MLX (a compiled graph of
  mx.fast.metal_kernel calls), from the engine's Objective-C++ host through ctypes, and from a Swift host.
policy: the MLX policy call split into input preparation, lazy graph construction, evaluation (with the
  process CPU time spent inside it), output copy, and the per-call time when calls are pipelined, which
  bounds the GPU time; the difference to the single-call latency is host time the GPU waits for.
server: msgpack decoding and encoding of a LIBERO observation and reply, the served policy's transforms
  around the model call, and the round trip through the real WebSocket server on loopback.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RECORDS: list[dict] = []


def emit(section, probe, samples_ms=None, **fields):
    rec = {"section": section, "probe": probe, **fields}
    if samples_ms is not None:
        rec.update({"median_ms": round(statistics.median(samples_ms), 4), "p90_ms": round(harness.pct(samples_ms, 90), 4),
                    "min_ms": round(min(samples_ms), 4), "iters": len(samples_ms)})
    RECORDS.append(rec)
    print(json.dumps(rec), flush=True)
    return rec


def sample(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


# ----------------------------------------------------------------------------------------------- dispatch
SCALE_SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i < N) out[i] = bfloat(float(inp[i]) * scale[0]);
"""


def dispatch_section(args):
    import mlx.core as mx

    from openpi_mac.metal_engine.host import Context, f32, u32

    build = ROOT / "native" / "metal_engine" / "build"
    elements = args.elements
    for n in args.dispatches:
        # MLX: a compiled graph of n dependent custom-kernel calls.
        kernel = mx.fast.metal_kernel(name="pe_scale_mlx", input_names=["inp", "scale"], output_names=["out"],
                                      source=SCALE_SOURCE)
        scale = mx.array([1.0], dtype=mx.float32)

        def chain(x):
            for _ in range(n):
                x = kernel(inputs=[x, scale], template=[("N", elements)], grid=(elements, 1, 1),
                           threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
            return x

        graph = mx.compile(chain)
        x = mx.zeros((elements,), dtype=mx.bfloat16)
        mx.eval(x)
        cpu = []

        def mlx_call():
            c0 = time.process_time()
            mx.eval(graph(x))
            cpu.append((time.process_time() - c0) * 1e3)

        emit("dispatch", "mlx_compiled", sample(mlx_call), dispatches=n, elements=elements,
             process_cpu_ms=round(statistics.median(cpu[5:]), 4))

        # Engine host (Objective-C++), driven through ctypes.
        ctx = Context(build)
        a, b = ctx.alloc(2 * elements), ctx.alloc(2 * elements)
        pso = ctx.pipeline("pe_scale")
        prog = ctx.program()
        for i in range(n):
            src, dst = (a, b) if i % 2 == 0 else (b, a)
            prog.dispatch(pso, {0: src, 1: dst}, grid=(-(-elements // 256),), threadgroup=(256,),
                          constants={2: f32(1.0), 3: u32(elements)})
        stats = []

        def engine_call():
            stats.append(prog.run())

        wall = sample(engine_call)
        st = stats[5:]
        emit("dispatch", "objcxx_engine", wall, dispatches=n, elements=elements,
             encode_ms=round(statistics.median(s.encode_ms for s in st), 4),
             gpu_ms=round(statistics.median(s.gpu_ms for s in st), 4))
        ctx.close()

        # Swift host, same kernel archive.
        exe = build / "dispatch_swift"
        if not exe.exists():
            subprocess.run(["swiftc", "-O", str(ROOT / "native/metal_engine/bench/dispatch.swift"), "-o", str(exe)],
                           check=True)
        out = subprocess.run([str(exe), str(build / "pi05.metallib"), str(n), str(elements), "30"],
                             check=True, capture_output=True, text=True).stdout
        emit("dispatch", "swift", **json.loads(out))


# ----------------------------------------------------------------------------------------------- policy
def policy_section(args):
    import mlx.core as mx

    from openpi_mac.inference_options import policy_from_options
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.sample import PROMPT, fixed_inputs

    model = load_pretrained(args.checkpoint, dtype=args.dtype, action_horizon=args.horizon)
    pol = policy_from_options(model, args, args.discrete_state_input)
    images, state, noise = fixed_inputs(seed=0, cams=args.cams, action_horizon=args.horizon)
    common = {"cams": args.cams, "horizon": args.horizon, "steps": args.steps}

    emit("policy", "end_to_end", sample(lambda: pol(images, PROMPT, state, noise)), **common)
    emit("policy", "prepare_inputs", sample(lambda: pol.prepare(images, PROMPT, state)), **common)
    pix, tokens, key_mask, length, st = pol.prepare(images, PROMPT, state)
    nz = mx.array(noise)
    mx.eval(pix, tokens, st, nz)

    def build():
        kv = pol._prefill(pix, tokens, key_mask)
        return kv, pol._denoise(kv, key_mask, length, st, nz)

    emit("policy", "graph_build", sample(build), **common)
    phases = {"build": [], "eval": [], "eval_cpu": [], "copy": []}

    def split():
        t0 = time.perf_counter()
        kv, actions = build()
        t1 = time.perf_counter()
        c0 = time.process_time()
        mx.eval(actions)
        t2 = time.perf_counter()
        phases["eval_cpu"].append((time.process_time() - c0) * 1e3)
        np.array(actions[0])
        t3 = time.perf_counter()
        for key, a, b in (("build", t0, t1), ("eval", t1, t2), ("copy", t2, t3)):
            phases[key].append((b - a) * 1e3)

    sample(split)
    for key, values in phases.items():
        emit("policy", f"split_{key}", values[5:], **common)

    # Pipelined: queue k independent calls before waiting; the per-call time bounds the GPU time.
    for k in (4, 8):
        def pipelined(k=k):
            outs = []
            for _ in range(k):
                kv, actions = build()
                mx.async_eval(actions)
                outs.append(actions)
            mx.eval(outs)

        samples = [t / k for t in sample(pipelined, warmup=2, iters=10)]
        emit("policy", f"pipelined_per_call_k{k}", samples, **common)
    pol.close()


# ----------------------------------------------------------------------------------------------- server
def server_section(args):
    from openpi_mac.serving import wire
    from openpi_mac.serving.policy import load_served_policy
    from openpi_mac.serving.server import PolicyServer

    served = load_served_policy("pi05_libero", args.checkpoint, args.norm_stats, num_steps=args.steps, seed=0,
                                options=args)
    rng = np.random.default_rng(0)
    obs = {
        "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/state": rng.standard_normal(8).astype(np.float32),
        "prompt": "put both the alphabet soup and the tomato sauce in the basket",
    }
    packer = wire.Packer()
    payload = packer.pack(obs)
    emit("server", "msgpack_unpack_observation", sample(lambda: wire.unpackb(payload)), bytes=len(payload))
    emit("server", "msgpack_pack_observation_client", sample(lambda: wire.packb(obs)), bytes=len(payload))
    reply = served.infer(wire.unpackb(payload))
    reply["server_timing"] = {"infer_ms": 1.0, "prev_total_ms": 1.0}
    emit("server", "msgpack_pack_reply", sample(lambda: packer.pack(reply)), bytes=len(packer.pack(reply)))

    # Served-policy transforms around the model call: total infer minus the timed policy call.
    inner = []
    original = served.policy.infer_with_timing

    def timed_inner(*a, **k):
        t0 = time.perf_counter()
        out = original(*a, **k)
        inner.append((time.perf_counter() - t0) * 1e3)
        return out

    served.policy.infer_with_timing = timed_inner
    decoded = wire.unpackb(payload)
    total = sample(lambda: served.infer(decoded))
    emit("server", "served_infer", total)
    emit("server", "served_transforms", [t - i for t, i in zip(total, inner[5:])])
    served.policy.infer_with_timing = original

    # Real server on loopback; the client measures the round trip.
    server = PolicyServer(served, host="127.0.0.1", port=args.port)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: loop.run_until_complete(server.serve()), daemon=True)
    thread.start()
    from websockets.sync.client import connect

    for _ in range(100):
        try:
            ws = connect(f"ws://127.0.0.1:{args.port}", compression=None, max_size=wire.MAX_FRAME)
            break
        except OSError:
            time.sleep(0.1)
    wire.unpackb(ws.recv())
    timings = []

    def round_trip():
        ws.send(packer.pack(obs))
        out = wire.unpackb(ws.recv())
        timings.append(out)

    rtt = sample(round_trip)
    infer = [t["server_timing"]["infer_ms"] for t in timings[5:]]
    policy_ms = [t["policy_timing"]["infer_ms"] for t in timings[5:]]
    emit("server", "websocket_round_trip", rtt)
    emit("server", "server_infer_ms", infer)
    emit("server", "policy_infer_ms", policy_ms)
    emit("server", "round_trip_minus_server_infer", [r - i for r, i in zip(rtt, infer)])
    emit("server", "server_infer_minus_policy", [i - p for i, p in zip(infer, policy_ms)])
    ws.close()


def main():
    from openpi_mac.inference_options import add_mlx_args, parse_mlx_args
    from run import MLX_CKPT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=["dispatch", "policy", "server"])
    ap.add_argument("--checkpoint", type=Path, default=MLX_CKPT)
    ap.add_argument("--norm-stats", type=Path)
    ap.add_argument("--cams", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--dispatches", type=int, nargs="+", default=[256, 2580])
    ap.add_argument("--elements", type=int, default=10240)
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--out", type=Path, required=True)
    add_mlx_args(ap)
    args = parse_mlx_args(ap)
    before = harness.system_snapshot()
    env = harness.environment()
    {"dispatch": dispatch_section, "policy": policy_section, "server": server_section}[args.section](args)
    after = harness.system_snapshot()
    from openpi_mac.inference_options import inference_arguments

    rec = {"name": f"host_overhead_{args.section}",
           "label": "contended" if before["contended"] or after["contended"] else "measured",
           "result": {"kind": "host overhead", "section": args.section, "checkpoint": str(args.checkpoint.name),
                      "inference_arguments": inference_arguments(args), "probes": RECORDS},
           "env": env, "system_before": before, "system_after": after}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(harness.redact(json.dumps(rec, default=str)) + "\n")


if __name__ == "__main__":
    main()
