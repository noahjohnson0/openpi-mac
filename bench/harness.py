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

import ctypes
import datetime as dt
import getpass
import hashlib
import importlib.metadata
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
    except Exception:  # noqa: BLE001
        return ""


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


def process_name(comm: str) -> str:
    """A process's executable name, without its path, arguments or login name."""
    return redact(os.path.basename(comm.split(": ", 1)[0]))


def system_snapshot(names: bool = False) -> dict:
    """With names, also record which executables use the CPU, to say what contended a run."""
    me = os.getpid()
    ps = _sh("ps -Ao pid,ppid,pcpu,pmem,comm -r" if MAC else "ps -eo pid,ppid,pcpu,pmem,comm --sort=-pcpu")
    rows = []
    for line in ps.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, ppid, cpu, mem, comm = int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), parts[4]
        # Executable name only: full paths would publish the machine's home layout and installed apps.
        rows.append({"pid": pid, "ppid": ppid, "cpu": cpu, "mem": mem, "comm": os.path.basename(comm),
                     "name": process_name(comm)})
    others = [r for r in rows if r["pid"] != me and r["ppid"] != me and r["comm"] not in ("ps", "sh")]
    other_cpu = sum(r["cpu"] for r in others)
    snap = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        # CPU share of the busiest other processes. Names are opt-in (they publish what else runs on the
        # machine); the label decision below uses only the totals.
        "top_cpu_pct": [r["cpu"] for r in others[:10]],
        "other_cpu_pct": round(other_cpu, 1) if rows else None,
        "gpu_util_pct": gpu_utilization(),
    }
    if names:
        snap["top_processes"] = [{"name": r["name"], "cpu": r["cpu"]} for r in others[:5] if r["cpu"] >= 1]
    if MAC:
        pmset = _sh("pmset -g")
        power_mode = re.search(r"^\s*(?:lowpowermode|powermode)\s+([012])\s*$", pmset, re.MULTILINE)
        snap.update({
            "memory_pressure": _sh("memory_pressure | tail -1").strip(),
            "thermal": _sh("pmset -g therm").strip(),
            "power": _sh("pmset -g batt | head -1").strip(),
            "low_power_mode": power_mode.group(1) == "1" if power_mode else None,
        })
    else:
        # Linux/WSL: ps only sees this distro, so the GPU gate also covers Windows-side load.
        snap.update({
            "power": "unknown",
            "low_power_mode": None,
            "gpu_state": _sh("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,pstate,memory.used "
                             "--format=csv,noheader").strip(),
        })
    snap.update(source_state())
    snap["contention_reasons"] = pre_run_reasons(snap)
    snap["contended"] = bool(snap["contention_reasons"])
    return snap


def pre_run_reasons(snapshot):
    reasons = []
    cpu, gpu = snapshot.get("other_cpu_pct"), snapshot.get("gpu_util_pct")
    if cpu is None or gpu is None or snapshot.get("low_power_mode") is None:
        reasons.append("missing utilization or power measurements")
    if cpu is not None and cpu >= 10:
        reasons.append(f"other processes use {cpu:.0f}% CPU")
    if gpu is not None and gpu > 5:
        reasons.append(f"GPU busy ({gpu}%)")
    if "AC Power" not in (snapshot.get("power") or ""):
        reasons.append("not on AC power")
    if snapshot.get("low_power_mode"):
        reasons.append("Low Power Mode on")
    return reasons


def checkpoint_id(path: Path) -> dict:
    file = path.expanduser()
    if file.is_dir():
        file = file / "model.safetensors"
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"file": "/".join(file.parts[-2:]), "sha256": digest}


def source_state() -> dict:
    root = RESULTS.parent

    def git(*args):
        try:
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(status) if status is not None else None}


def environment() -> dict:
    env = {
        **source_state(),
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
        displays = _sh("system_profiler SPDisplaysDataType -json")
        try:
            cards = json.loads(displays)["SPDisplaysDataType"]
            card = next(card for card in cards if card.get("sppci_cores"))
            env["gpu"] = card.get("sppci_model") or card.get("_name")
            env["gpu_cores"] = int(card["sppci_cores"])
        except (KeyError, ValueError, StopIteration, TypeError):
            env["gpu_cores"] = None
        services = _sh(f"launchctl print-disabled gui/{os.getuid()}")
        knowledge = re.search(r'"com\.apple\.spotlightknowledged"\s*=>\s*(enabled|disabled)', services)
        indexing = re.search(r"Indexing (enabled|disabled)", _sh("mdutil -s /"))
        env["spotlight"] = {
            "indexing": indexing[1] if indexing else None,
            "knowledge_service": knowledge[1] if knowledge else None,
        }
    if note := os.environ.get("OPENPI_MAC_BENCH_HOST_NOTE"):
        env["host_note"] = note
    if revision := os.environ.get("OPENPI_MAC_OMLX_REVISION"):
        env["omlx_commit"] = revision
    for package in ("mlx", "torch", "transformers", "coremltools", "numpy", "pillow", "sentencepiece", "pyarrow"):
        try:
            env[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return env


class _RusageInfoV4(ctypes.Structure):
    # struct rusage_info_v4 from <sys/resource.h>: a 16-byte uuid followed by uint64 counters.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
        "diskio_bytesread", "diskio_byteswritten", "cpu_time_qos_default", "cpu_time_qos_maintenance",
        "cpu_time_qos_background", "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated",
        "cpu_time_qos_user_interactive", "billed_system_time", "serviced_system_time", "logical_writes",
        "lifetime_max_phys_footprint", "instructions", "cycles", "billed_energy", "serviced_energy",
        "interval_max_phys_footprint", "runnable_time")]


def process_footprint() -> dict | None:
    """This process's physical footprint (the figure Activity Monitor shows as Memory, GPU buffers
    included on Apple silicon) and its lifetime peak, in GB. None off macOS."""
    if not MAC:
        return None
    info = _RusageInfoV4()
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return None
    return {"phys_footprint_gb": round(info.phys_footprint / 1e9, 3),
            "peak_phys_footprint_gb": round(info.lifetime_max_phys_footprint / 1e9, 3)}


MEMORY_KEYS = ("peak_mem_gb", "active_mem_gb")


def has_memory(result: dict) -> bool:
    """Every latency result must carry the peak and active device memory of the timed process (early
    CUDA records carry only JAX's allocator peak, `peak_gpu_gib`)."""
    return all(isinstance(result.get(k), (int, float)) for k in MEMORY_KEYS) or isinstance(
        result.get("peak_gpu_gib"), (int, float))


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
    return not after or after.get("other_cpu_pct") is None or after["other_cpu_pct"] >= 10


def record(name: str, result: dict, before: dict, after: dict | None = None, out: Path | None = None) -> dict:
    env = environment()
    reasons = pre_run_reasons(before)
    if _contended_after(after):
        reasons.append("post-run CPU measurement missing or busy")
    if not re.fullmatch(r"[0-9a-f]{7,40}", env["git_commit"] or "") or env["git_dirty"] is not False:
        reasons.append("unknown or dirty source revision")
    if not all(env.get(k) for k in ("machine", "gpu", "mem_gb", "os", "python")) or (MAC and not env.get("gpu_cores")):
        reasons.append("incomplete hardware or software identification")
    if any(not snap or snap.get("git_commit") != env["git_commit"] or snap.get("git_dirty") is not False
           for snap in (before, after)):
        reasons.append("source revision unavailable or changed during measurement")
    controls = ("checkpoint", "input_seed", "boundary", "cams", "prompt_tokens")
    if result.get("kind") != "component profile":
        controls += ("horizon", "steps", "dtype", "noise_seed")
    if any(result.get(k) is None for k in controls):
        reasons.append("missing workload, precision, seed or measurement boundary")
    if result.get("warmup", 0) < 5 or result.get("iters", 0) < 30:
        reasons.append("requires five warmups and thirty timed calls")
    if "median_ms" in result and not has_memory(result):
        reasons.append("missing peak and active memory")
    rec = {
        "name": name,
        "label": "contended" if reasons else "official",
        "label_reasons": reasons,
        "result": result,
        "env": env,
        "system_before": before,
        "system_after": after,
    }
    out = out or RESULTS / "bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(redact(json.dumps(rec, default=str)) + "\n")
    print(json.dumps({"name": name, "label": rec["label"], **result}, default=str))
    if rec["label"] == "contended":
        print("  contended:", "; ".join(reasons))
    return rec
