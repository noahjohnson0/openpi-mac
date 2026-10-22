"""Benchmark harness: system-state snapshot, contention gate, timing stats, JSON records.

Protocol:
  * snapshot top processes, GPU utilization (ioreg), memory pressure, thermal state, power
    source, Low Power Mode, and record them next to the numbers;
  * an "official" run needs: other processes < 10% CPU total, GPU idle, AC power,
    Low Power Mode off. Otherwise the record is labelled "contended";
  * >= 5 warmup iterations, >= 30 timed iterations, fixed inputs/seeds, median/p90/p99;
  * record git commit and library versions.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time
from typing import Callable

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        return f"<error {e}>"


def gpu_utilization() -> int | None:
    out = _sh("ioreg -r -d 1 -c IOAccelerator")
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else None


def system_snapshot() -> dict:
    me = os.getpid()
    ps = _sh("ps -Ao pid,ppid,pcpu,pmem,comm -r")
    rows = []
    for line in ps.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, ppid, cpu, mem, comm = int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), parts[4]
        rows.append({"pid": pid, "ppid": ppid, "cpu": cpu, "mem": mem, "comm": comm})
    others = [r for r in rows if r["pid"] != me and r["ppid"] != me and "ps -Ao" not in r["comm"]]
    other_cpu = sum(r["cpu"] for r in others)
    pmset = _sh("pmset -g")
    snap = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "top": others[:15],
        "other_cpu_pct": round(other_cpu, 1),
        "gpu_util_pct": gpu_utilization(),
        "memory_pressure": _sh("memory_pressure | tail -1").strip(),
        "thermal": _sh("pmset -g therm").strip(),
        "power": _sh("pmset -g batt | head -1").strip(),
        "low_power_mode": bool(re.search(r"lowpowermode\s+1", pmset)),
    }
    reasons = []
    if other_cpu >= 10:
        reasons.append(f"other processes use {other_cpu:.0f}% CPU")
    if (snap["gpu_util_pct"] or 0) > 5:
        reasons.append(f"GPU busy ({snap['gpu_util_pct']}%)")
    if "AC Power" not in snap["power"]:
        reasons.append("not on AC power")
    if snap["low_power_mode"]:
        reasons.append("Low Power Mode on")
    snap["contended"] = bool(reasons)
    snap["contention_reasons"] = reasons
    return snap


def environment() -> dict:
    env = {
        "git_commit": _sh(f"git -C {Path(__file__).resolve().parent} rev-parse --short HEAD").strip(),
        "git_dirty": bool(_sh(f"git -C {Path(__file__).resolve().parent} status --porcelain -uno").strip()),
        "machine": _sh("sysctl -n machdep.cpu.brand_string").strip(),
        "mem_gb": round(int(_sh("sysctl -n hw.memsize").strip() or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
    }
    for mod in ("mlx", "torch", "transformers"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", None) or __import__("importlib.metadata").metadata.version(mod)
        except Exception:  # noqa: BLE001
            pass
    try:
        import importlib.metadata as md

        env["mlx"] = md.version("mlx")
    except Exception:  # noqa: BLE001
        pass
    return env


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    i = min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))
    return s[i]


def time_it(fn: Callable[[], None], warmup: int = 5, iters: int = 30) -> dict:
    """fn must block until the device work is done (mx.eval / torch.mps.synchronize)."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return {
        "iters": iters,
        "warmup": warmup,
        "median_ms": round(statistics.median(ts), 2),
        "p90_ms": round(pct(ts, 90), 2),
        "p99_ms": round(pct(ts, 99), 2),
        "min_ms": round(min(ts), 2),
        "max_ms": round(max(ts), 2),
        "mean_ms": round(statistics.fmean(ts), 2),
    }


def record(name: str, result: dict, before: dict, after: dict | None = None, out: Path | None = None) -> dict:
    rec = {
        "name": name,
        "label": "contended" if (before["contended"] or (after or {}).get("contended")) else "official",
        "result": result,
        "env": environment(),
        "system_before": before,
        "system_after": after,
    }
    out = out or RESULTS / "bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"name": name, "label": rec["label"], **result}))
    if rec["label"] == "contended":
        print("  contended:", "; ".join(before["contention_reasons"]))
    return rec
