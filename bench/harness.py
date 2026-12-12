"""Benchmark harness: system-state snapshot, contention gate, timing stats, JSON records.

Protocol:
  * snapshot other processes' CPU load, GPU utilization (ioreg), memory pressure, thermal state, power
    source, Low Power Mode, and record them next to the numbers;
  * an "official" run needs, before it starts: other processes < 10% CPU total, GPU idle,
    AC power, Low Power Mode off; and after it ends: other processes still < 10% CPU.
    Otherwise the record is labelled "contended". The GPU is not checked after the run:
    the utilization counter then still shows the benchmark's own work;
  * >= 5 warmup iterations, >= 30 timed iterations, fixed inputs/seeds, median/p90/p99;
  * record git commit and library versions.
"""

from __future__ import annotations

import datetime as dt
import getpass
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


MAC = platform.system() == "Darwin"


def gpu_utilization() -> int | None:
    if not MAC:
        out = _sh("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits").strip()
        return int(out.splitlines()[0]) if out[:1].isdigit() else None
    out = _sh("ioreg -r -d 1 -c IOAccelerator")
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else None


def redact(text: str) -> str:
    """Strip the home directory and login name from a serialized record before it is written."""
    text = text.replace(str(Path.home()), "~")
    user = getpass.getuser()
    return re.sub(rf"\b{re.escape(user)}\b", "user", text) if user else text


def system_snapshot() -> dict:
    me = os.getpid()
    ps = _sh("ps -Ao pid,ppid,pcpu,pmem,comm -r" if MAC else "ps -eo pid,ppid,pcpu,pmem,comm --sort=-pcpu")
    rows = []
    for line in ps.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, ppid, cpu, mem, comm = int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), parts[4]
        # Executable name only: full paths would publish the machine's home layout and installed apps.
        rows.append({"pid": pid, "ppid": ppid, "cpu": cpu, "mem": mem, "comm": os.path.basename(comm)})
    others = [r for r in rows if r["pid"] != me and r["ppid"] != me and r["comm"] not in ("ps", "sh")]
    other_cpu = sum(r["cpu"] for r in others)
    snap = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        # CPU share of the busiest other processes, without names (names would publish what else runs on
        # the machine); the label decision below uses only the totals.
        "top_cpu_pct": [r["cpu"] for r in others[:10]],
        "other_cpu_pct": round(other_cpu, 1),
        "gpu_util_pct": gpu_utilization(),
    }
    if MAC:
        pmset = _sh("pmset -g")
        snap.update({
            "memory_pressure": _sh("memory_pressure | tail -1").strip(),
            "thermal": _sh("pmset -g therm").strip(),
            "power": _sh("pmset -g batt | head -1").strip(),
            "low_power_mode": bool(re.search(r"lowpowermode\s+1", pmset)),
        })
    else:
        # Linux/WSL: ps only sees this distro, so the GPU gate also covers Windows-side load.
        snap.update({
            "power": "AC Power",
            "low_power_mode": False,
            "gpu_state": _sh("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,pstate,memory.used "
                             "--format=csv,noheader").strip(),
        })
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
        # results/ is excluded: benchmark records are appended to tracked files there.
        "git_dirty": bool(_sh(f"git -C {Path(__file__).resolve().parent.parent} status --porcelain -uno -- . "
                              "':(exclude)results'").strip()),
        "machine": _sh("sysctl -n machdep.cpu.brand_string").strip() if MAC
        else _sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
        "gpu": None if MAC else _sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader").strip(),
        "mem_gb": round(int(_sh("sysctl -n hw.memsize").strip() or 0) / 2**30) if MAC
        else round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30),
        "os": platform.mac_ver()[0] if MAC else platform.platform(),
        "python": platform.python_version(),
        "mlx_env": {k: os.environ[k] for k in (
            "MLX_ENABLE_TF32", "MLX_METAL_GPU_ARCH", "MLX_SDPA_PAD_HEAD_DIM",
            "MLX_ENABLE_INT8_QMM", "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER",
        ) if k in os.environ},
    }
    if MAC:
        display = _sh("system_profiler SPDisplaysDataType -detailLevel mini")
        cores = re.search(r"Total Number of Cores:\s*(\d+)", display)
        env["gpu_cores"] = int(cores[1]) if cores else None
        services = _sh(f"launchctl print-disabled gui/{os.getuid()}")
        knowledge = re.search(r'"com\.apple\.spotlightknowledged"\s*=>\s*(enabled|disabled)', services)
        indexing = re.search(r"Indexing (enabled|disabled)", _sh("mdutil -s /"))
        env["spotlight"] = {
            "indexing": indexing[1] if indexing else None,
            "knowledge_service": knowledge[1] if knowledge else None,
        }
    if note := os.environ.get("OPENPI_MAC_BENCH_HOST_NOTE"):
        env["host_note"] = note
    from importlib.metadata import PackageNotFoundError, version

    for package in ("mlx", "torch", "transformers", "numpy", "pillow", "sentencepiece", "pyarrow"):
        try:
            env[package] = version(package)
        except PackageNotFoundError:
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
    return timing_stats(ts, warmup)


def timing_stats(ts: list[float], warmup: int) -> dict:
    """Summarize timed samples in milliseconds."""
    return {
        "iters": len(ts),
        "warmup": warmup,
        "median_ms": round(statistics.median(ts), 2),
        "p90_ms": round(pct(ts, 90), 2),
        "p99_ms": round(pct(ts, 99), 2),
        "min_ms": round(min(ts), 2),
        "max_ms": round(max(ts), 2),
        "mean_ms": round(statistics.fmean(ts), 2),
    }


def _contended_after(after: dict | None) -> bool:
    return bool(after) and after["other_cpu_pct"] >= 10


def record(name: str, result: dict, before: dict, after: dict | None = None, out: Path | None = None) -> dict:
    rec = {
        "name": name,
        "label": "contended" if (before["contended"] or _contended_after(after)) else "official",
        "result": result,
        "env": environment(),
        "system_before": before,
        "system_after": after,
    }
    out = out or RESULTS / "bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(redact(json.dumps(rec)) + "\n")
    print(json.dumps({"name": name, "label": rec["label"], **result}))
    if rec["label"] == "contended":
        why = before["contention_reasons"] + ([f"after: other processes use {after['other_cpu_pct']:.0f}% CPU"]
                                              if _contended_after(after) else [])
        print("  contended:", "; ".join(why))
    return rec
