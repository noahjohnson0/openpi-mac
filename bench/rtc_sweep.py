"""Summarize rtc_eval sweep records: success, motion and paired comparisons between strategies.

    python bench/rtc_sweep.py results/rtc-diagnosis/sweep_confirm.jsonl --out results/rtc-diagnosis/confirm.csv

Episodes are paired by suite, task and initial state. The success comparison is the exact McNemar test on the
discordant pairs. Motion differences are per-episode means with a paired bootstrap interval. Motion is averaged over
control steps, so episodes that run to the step limit count as they ran. `steps_both_succeed` compares episode length,
holds included, on the pairs where both strategies succeed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
from rtc_report import wilson

SETTLE = 10  # control steps before the policy starts
PAIRS = (("naive", "rtc"), ("stop", "naive"), ("stop", "rtc"))


def settings(row):
    """Everything a run varies except the strategy."""
    episode = row["episodes"][0]
    steps = row["env"]["input_shape"]
    return (row["stage"], row["run"]["suite"], steps["action_horizon"], row["run"]["delay"], episode["replan_steps"],
            episode["guidance_weight"] if row["run"]["strategy"] == "rtc" else None, steps["flow_steps"],
            episode["action_noise"])


def motion(episode):
    m = episode["motion"]
    per = lambda key: m[key]["position_l2_sum"] / m[key]["count"] if m[key]["count"] else None
    return {"boundary_jump": per("boundary"), "inside_change": per("inside"),
            "eef_accel_rms": m["eef_accel_rms"], "eef_jerk_rms": m["eef_jerk_rms"],
            "task_steps": episode["steps"] - SETTLE, "gripper_flips": m["gripper_flips"]}


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def summarize(row):
    episodes = row["episodes"]
    n, k = len(episodes), sum(e["success"] for e in episodes)
    low, high = wilson(k, n)
    motions = [motion(e) for e in episodes]
    stage, suite, horizon, delay, replan, beta, flow, noise = settings(row)
    steps = sum(m["task_steps"] for m in motions)
    return {"stage": stage, "run_id": row["run_id"], "suite": suite, "horizon": horizon, "strategy": row["run"]["strategy"],
            "delay": "wall" if delay is None else delay, "replan_steps": replan, "guidance_weight": beta,
            "flow_steps": flow, "action_noise": noise, "measurement_status": row["run"]["measurement_status"],
            "episodes": n, "successes": k, "success_rate": k / n, "wilson95_low": low, "wilson95_high": high,
            "hold_fraction": sum(e["hold_steps"] for e in episodes) / steps,
            "requests_per_episode": sum(len(e["rpc_ms"]) for e in episodes) / n,
            "rpc_p50_ms": statistics.median(ms for e in episodes for ms in e["rpc_ms"]),
            **{key: mean([m[key] for m in motions]) for key in motions[0]},
            "task_steps_when_successful": mean([m["task_steps"] for m, e in zip(motions, episodes) if e["success"]])}


def mcnemar(b, c):
    """Exact two-sided p for b against c discordant pairs."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n) if n else 1.0


def compare(a, b, seed=0):
    """Paired difference b - a: success in points with its discordant pairs, motion with bootstrap intervals."""
    index = lambda row: {(e["suite"], e["task"], e["episode"]): e for e in row["episodes"]}
    left, right = index(a), index(b)
    keys = sorted(left.keys() & right.keys())
    if len(keys) != len(left) or len(keys) != len(right):
        raise ValueError(f"{a['run_id']} and {b['run_id']} cover different episodes")
    gained = sum(right[k]["success"] and not left[k]["success"] for k in keys)
    lost = sum(left[k]["success"] and not right[k]["success"] for k in keys)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(keys), (10000, len(keys)))
    diff = np.array([right[k]["success"] - left[k]["success"] for k in keys], dtype=float)
    interval = lambda x: [float(v) for v in np.percentile(x[picks].mean(axis=1), [2.5, 97.5])]
    out = {"stage": a["stage"], "git_commit": b["env"]["git_commit"], "machine": b["machine"], "a": a["run_id"], "b": b["run_id"], "pairs": len(keys), "gained": gained, "lost": lost,
           "difference": float(diff.mean()), "difference_ci95": interval(diff), "mcnemar_p": mcnemar(gained, lost)}
    for key in ("boundary_jump", "eef_accel_rms", "eef_jerk_rms", "task_steps"):
        pairs = [(motion(left[k])[key], motion(right[k])[key]) for k in keys]
        x = np.array([q - p if p is not None and q is not None else np.nan for p, q in pairs])
        if not np.isnan(x).any():
            out[key] = {"a": float(np.mean([p for p, _ in pairs])), "b": float(np.mean([q for _, q in pairs])),
                        "difference_ci95": interval(x)}
    both = np.array([(left[k]["steps"], right[k]["steps"]) for k in keys if left[k]["success"] and right[k]["success"]])
    if len(both):
        picks = rng.integers(0, len(both), (10000, len(both)))
        out["steps_both_succeed"] = {"pairs": len(both), "a": float(both[:, 0].mean() - SETTLE),
                                     "b": float(both[:, 1].mean() - SETTLE),
                                     "difference_ci95": interval((both[:, 1] - both[:, 0]).astype(float))}
    return out


def pairs(rows, a="naive", b="rtc"):
    """(a, b) runs that differ only in strategy and, for RTC, its guidance clip."""
    for right in rows:
        if right["run"]["strategy"] != b:
            continue
        key = settings(right)
        for left in rows:
            other = settings(left)
            if left["run"]["strategy"] == a and key[:5] + key[6:] == other[:5] + other[6:]:
                yield left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="per-run summary CSV")
    parser.add_argument("--pairs-out", type=Path, help="paired comparisons as JSONL")
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.records for line in path.read_text().splitlines()]
    table = [summarize(row) for row in rows]
    if args.out:
        with args.out.open("w", newline="") as out:
            writer = csv.DictWriter(out, table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    for row in table:
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        print(f"{row['run_id']:44s} {row['successes']:3d}/{row['episodes']:<3d} [{row['wilson95_low']:.2f},{row['wilson95_high']:.2f}]"
              f" hold {row['hold_fraction']:.2f} jump {fmt(row['boundary_jump'])} inside {fmt(row['inside_change'])}"
              f" acc {row['eef_accel_rms']:.2f} jerk {row['eef_jerk_rms']:.1f} steps {row['task_steps']:.0f}"
              f" ok-steps {row['task_steps_when_successful'] or 0:.0f} rpc {row['rpc_p50_ms']:.0f}")
    results = [compare(a, b) for left, right in PAIRS for a, b in pairs(rows, left, right)]
    for r in results:
        print(f"{r['b']:44s} vs {r['a'].split('-')[2]}: {100 * r['difference']:+.0f} pp [{100 * r['difference_ci95'][0]:+.0f},"
              f"{100 * r['difference_ci95'][1]:+.0f}] +{r['gained']}/-{r['lost']} p={r['mcnemar_p']:.3f}"
              + (f"  jump {r['boundary_jump']['a']:.3f}->{r['boundary_jump']['b']:.3f}" if "boundary_jump" in r else "")
              + (f"  jerk {r['eef_jerk_rms']['a']:.1f}->{r['eef_jerk_rms']['b']:.1f}" if "eef_jerk_rms" in r else "")
              + (f"  ok-steps {r['steps_both_succeed']['a']:.0f}->{r['steps_both_succeed']['b']:.0f}"
                 if "steps_both_succeed" in r else ""))
    if args.pairs_out:
        args.pairs_out.write_text("".join(json.dumps(r) + "\n" for r in results))


if __name__ == "__main__":
    main()
