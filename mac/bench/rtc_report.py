"""Aggregate RTC benchmark JSONL into plot-ready success rates and Wilson intervals."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from harness import pct
from rtc_eval import SUITES

STRATEGIES = ("sync", "naive", "rtc")
DELAYS = (0, 2, 4, 6, 8)


def wilson(successes: int, episodes: int) -> tuple[float | None, float | None]:
    if episodes == 0:
        return None, None
    z = 1.959963984540054
    p = successes / episodes
    denominator = 1 + z * z / episodes
    center = (p + z * z / (2 * episodes)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * episodes)) / episodes) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def read_episodes(path):
    if not path.exists():
        return []
    # The last line may still be in flight when taking a snapshot.
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def summarize(directory, *, machine, suite, strategy, delay, expected):
    wall = delay is None
    name = f"{suite}-{strategy}-{'wall' if wall else delay}"
    run_dir = directory / ("real" if wall else "fixed") / name
    episodes = read_episodes(run_dir / "episodes.jsonl")
    manifest = run_dir / "run.json"
    run = json.loads(manifest.read_text()) if manifest.exists() else {}
    n = len(episodes)
    successes = sum(e["success"] for e in episodes)
    errors = sum(e["error"] is not None for e in episodes)
    low, high = wilson(successes, n)
    rpc = [ms for e in episodes for ms in e["rpc_ms"]]
    delay_samples = [d for e in episodes for d in e["delays"]]
    holds = sum(e["hold_steps"] for e in episodes)
    stale = sum(e["stale_chunks"] for e in episodes)
    status = "pending"
    if run:
        status = "complete" if run.get("returncode") == 0 and n == expected else "failed"
    elif run_dir.exists():
        status = "running"
    return {
        "machine": machine, "suite": suite, "strategy": strategy, "delay_mode": "wall" if wall else "fixed",
        "delay_steps": delay, "status": status, "planned_episodes": expected, "episodes": n,
        "successes": successes, "episode_errors": errors, "success_rate": successes / n if n else None,
        "wilson95_low": low, "wilson95_high": high, "rpc_calls": len(rpc),
        "rpc_p50_ms": statistics.median(rpc) if rpc else None, "rpc_p90_ms": pct(rpc, 90) if rpc else None,
        "delay_p50_steps": statistics.median(delay_samples) if delay_samples else None,
        "delay_p90_steps": pct(delay_samples, 90) if delay_samples else None,
        "hold_steps": holds, "stale_chunks": stale,
    }


def planned_runs(m4-pro, m5-max):
    for suite in SUITES:
        yield m4-pro, "m4-pro", suite, "sync", 0
        for delay in DELAYS:
            for strategy in STRATEGIES[1:]:
                yield m4-pro, "m4-pro", suite, strategy, delay
        for directory, machine in ((m4-pro, "m4-pro"), (m5-max, "m5-max")):
            for strategy in STRATEGIES:
                yield directory, machine, suite, strategy, None


def summarize_timing(path):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    calls = record["calls"]
    result = {}
    for strategy, rows in calls.items():
        result[strategy] = {part: statistics.median([r[part] for r in rows])
                            for part in ("infer_ms", "prefill_ms", "denoise_ms")}
        result[strategy]["p90_ms"] = pct([r["infer_ms"] for r in rows], 90)
    extra = sorted(b["infer_ms"] - a["infer_ms"] for a, b in zip(calls["plain"], calls["rtc"], strict=True))
    result["paired_extra_ms"] = statistics.median(extra)
    n = len(extra)
    tail = 0
    for k in range(n // 2):
        tail += math.comb(n, k)
        if 2 * tail / 2**n > 0.05:
            if k:
                result["paired_extra_ms_central95"] = [extra[k - 1], extra[n - k]]
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4-pro", type=Path, required=True)
    parser.add_argument("--m5-max", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="success-rate CSV")
    args = parser.parse_args()
    rows = [summarize(directory, machine=machine, suite=suite, strategy=strategy, delay=delay, expected=20)
            for directory, machine, suite, strategy, delay in planned_runs(args.m4-pro, args.m5-max)]
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for machine, directory in (("m4-pro", args.m4-pro), ("m5-max", args.m5-max)):
        print(json.dumps({"machine": machine, "timing": summarize_timing(directory / "timing/timing.json")}))


if __name__ == "__main__":
    main()
