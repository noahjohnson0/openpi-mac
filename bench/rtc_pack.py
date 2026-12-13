"""Pack one machine's bench/rtc_eval.py output tree into committed JSONL records.

    .venv/bin/python bench/rtc_pack.py --tree .scratch/realtime-current --machine m5-max \
        --out results/rtc-current

Writes realtime_runs.jsonl (one row per evaluated condition, with its run manifest, system snapshots
and every episode row), realtime_inference.jsonl (the paired timing phase) and
realtime_environment.jsonl (one row per phase). Each row carries the phase environment as `env`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

PHASES = ("parity", "smoke", "fixed", "real")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def upstream_trace(log):
    """The upstream client's action digest, step count and success, as check_parity reads them."""
    found = {key: re.search(pattern, log) for key, pattern in
             (("action_sha256", r"action_sha256=(\w+)"), ("env_steps", r"env_steps=(\d+)"),
              ("success", r"Success: (True|False)"))}
    return {key: match[0] if match else None for key, match in found.items()}


def pack(tree, machine):
    environments, runs, inference = [], [], []
    timing = tree / "timing/timing.json"
    if timing.exists():
        record = json.loads(timing.read_text())
        inference.append({"env": record["environment"], "machine": machine, "host": machine, **record})
        environments.append({"env": record["environment"], "machine": machine, "phase": "timing"})
    for phase in PHASES:
        root = tree / phase
        if not (root / "environment.json").exists():
            continue
        env = json.loads((root / "environment.json").read_text())
        environments.append({"env": env, "machine": machine, "phase": phase})
        checks = {path.name.removesuffix("-parity.json"): json.loads(path.read_text())
                  for path in root.glob("*-parity.json")}
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            manifest = directory / "run.json"
            if not manifest.exists():
                raise ValueError(f"{directory} has no run.json; pack only finished phases")
            row = {"env": env, "machine": machine, "phase": phase, "run_id": directory.name,
                   "run": json.loads(manifest.read_text()),
                   "episodes": read_jsonl(directory / "episodes.jsonl")}
            if phase == "parity":
                suite = directory.name.split("-", 1)[0]
                row["parity"] = checks.get(suite)
                if directory.name.endswith("-upstream"):
                    row["upstream_trace"] = upstream_trace((directory / "client.log").read_text())
            runs.append(row)
    return environments, runs, inference


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    environments, runs, inference = pack(args.tree, args.machine)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("realtime_environment", environments), ("realtime_runs", runs),
                       ("realtime_inference", inference)):
        with (args.out / f"{name}.jsonl").open("w") as out:
            out.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    print(f"packed {len(runs)} runs, {sum(len(r['episodes']) for r in runs)} episodes, "
          f"{len(inference)} timing record(s) into {args.out}")


if __name__ == "__main__":
    main()
