"""Aggregate RTC benchmark JSONL into plot-ready success rates and Wilson intervals."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from harness import pct
from rtc_eval import PAPER_PROTOCOLS
from rtc_eval import PAPER_SUITES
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


def read_cell(directory, records, key):
    if records is not None:
        record = records.get(key, {})
        return record.get("episodes", []), record.get("run", {}), bool(record)
    manifest = directory / "run.json"
    run = json.loads(manifest.read_text()) if manifest.exists() else {}
    return read_episodes(directory / "episodes.jsonl"), run, directory.exists()


def summarize(directory, *, machine, suite, strategy, delay, expected, records=None):
    wall = delay is None
    name = f"{suite}-{strategy}-{'wall' if wall else delay}"
    phase = "real" if wall else "fixed"
    episodes, run, started = read_cell(directory / phase / name, records, (machine, phase, name))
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
    elif started:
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


def literature_rows(root, protocol, machine, trials, records=None):
    """Yield per-suite results and a four-suite pooled row for the fixed-handoff sweep."""
    def collect(delay, suites):
        episodes = []
        statuses = []
        for suite in suites:
            name = f"{suite}-rtc-{delay}"
            directory = root / f"d{delay}" / name
            rows, run, started = read_cell(directory, records, (machine, "literature", name))
            episodes.extend(rows)
            if run:
                complete = run.get("returncode") == 0 and len(rows) == 10 * trials
                statuses.append("complete" if complete else "failed")
            else:
                statuses.append("running" if started else "pending")
        success = sum(row["success"] for row in episodes)
        n = len(episodes)
        lo, hi = wilson(success, n)
        status = statuses[0] if len(set(statuses)) == 1 else "partial"
        if "failed" in statuses:
            status = "failed"
        settings = PAPER_PROTOCOLS[protocol]
        return {
            "machine": machine, "protocol": protocol, "suite": suites[0] if len(suites) == 1 else "all",
            "strategy": "rtc", "action_horizon": settings.action_horizon, "execution_horizon": settings.stride,
            "delay_steps": delay, "status": status, "planned_episodes": len(suites) * 10 * trials,
            "episodes": n, "successes": success, "episode_errors": sum(r["error"] is not None for r in episodes),
            "success_rate": success / n if n else None, "wilson95_low": lo, "wilson95_high": hi,
            "mean_execution_steps": statistics.mean(r["steps"] - 10 for r in episodes) if n else None,
            "hold_steps": sum(r["hold_steps"] for r in episodes),
            "stale_chunks": sum(r["stale_chunks"] for r in episodes),
        }

    for delay in PAPER_PROTOCOLS[protocol].delays:
        for suite in PAPER_SUITES:
            yield collect(delay, (suite,))
        yield collect(delay, PAPER_SUITES)


def planned_runs(m4_pro, m5_max, current=False):
    if current:  # one machine ran the whole fixed-delay and measured-latency protocol
        for suite in SUITES:
            yield m5_max, "m5-max", suite, "sync", 0
            for delay in DELAYS:
                for strategy in STRATEGIES[1:]:
                    yield m5_max, "m5-max", suite, strategy, delay
            for strategy in STRATEGIES:
                yield m5_max, "m5-max", suite, strategy, None
        return
    for suite in SUITES:
        yield m4_pro, "m4-pro", suite, "sync", 0
        for delay in DELAYS:
            for strategy in STRATEGIES[1:]:
                yield m4_pro, "m4-pro", suite, strategy, delay
        for directory, machine in ((m4_pro, "m4-pro"), (m5_max, "m5-max")):
            for strategy in STRATEGIES:
                yield directory, machine, suite, strategy, None


def summarize_timing(record):
    if record is None:
        return None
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
    parser.add_argument("--m4-pro", type=Path)
    parser.add_argument("--m5-max", type=Path)
    parser.add_argument("--records", type=Path, help="committed rollout JSONL instead of machine output trees")
    parser.add_argument("--timing-records", type=Path, help="committed paired timing JSONL")
    parser.add_argument("--literature", action="store_true", help="aggregate fixed-handoff probes from dN subdirs")
    parser.add_argument("--trials", type=int, default=2, help="expected trials per task in the literature phases")
    parser.add_argument("--current", action="store_true",
                        help="the current protocol: fixed and measured phases both on the m5-max tree or records")
    parser.add_argument("--out", type=Path, required=True, help="success-rate CSV")
    args = parser.parse_args()
    if args.current and (args.literature or args.m4_pro):
        parser.error("--current aggregates one m5-max tree; drop --literature and --m4-pro")
    if not args.records and not args.current and (not args.m4_pro or not args.m5_max):
        parser.error("supply --records or both --m4-pro and --m5-max")
    if args.current and not args.records and not args.m5_max:
        parser.error("--current needs --m5-max or --records")
    records = None
    if args.records:
        records = {}
        for line in args.records.read_text().splitlines():
            row = json.loads(line)
            if row["phase"] in ("fixed", "real", "literature"):
                key = (row["machine"], row["phase"], row["run_id"])
                if key in records:
                    raise ValueError(f"duplicate archived run {key}")
                records[key] = row
    m4_pro, m5_max = args.m4_pro or Path("."), args.m5_max or Path(".")
    if args.literature:
        rows = [
            *literature_rows(m4_pro, "eapn-low", "m4-pro", args.trials, records),
            *literature_rows(m5_max, "futurertc", "m5-max", args.trials, records),
        ]
    else:
        rows = [summarize(directory, machine=machine, suite=suite, strategy=strategy, delay=delay, expected=20,
                          records=records)
                for directory, machine, suite, strategy, delay in planned_runs(m4_pro, m5_max, args.current)]
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if not args.literature:
        if args.timing_records:
            timing = {row["host"]: row for line in args.timing_records.read_text().splitlines()
                      if (row := json.loads(line))}
        else:
            timing = {machine: json.loads(path.read_text()) for machine, directory in (("m4-pro", m4_pro), ("m5-max", m5_max))
                      if (path := directory / "timing/timing.json").exists()}
        for machine in ("m5-max",) if args.current else ("m4-pro", "m5-max"):
            print(json.dumps({"machine": machine, "timing": summarize_timing(timing.get(machine))}))


if __name__ == "__main__":
    main()
