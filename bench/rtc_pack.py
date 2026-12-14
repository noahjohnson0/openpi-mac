"""Pack one machine's bench/rtc_eval.py output tree into committed JSONL records.

    .venv/bin/python bench/rtc_pack.py --tree .scratch/realtime-current --machine m5-max \
        --out results/rtc-current

Writes realtime_runs.jsonl (one row per evaluated condition, with its run manifest, system snapshots
and every episode row), realtime_inference.jsonl (the paired timing phase) and
realtime_environment.jsonl (one row per phase attempt). Each row carries the phase environment as `env`.
Process names, the home directory and the login name are stripped from every row, so pack on a machine that shares them
with the one that ran.

A run repeated with `bench/rtc_eval.py <phase> --runs RUN_ID ...` goes in the tree as `<phase>-rerun<N>/`.
The highest N holding a run id is its record; every earlier attempt of that run id is kept in
realtime_runs_superseded.jsonl with `superseded_by` naming the attempt that replaced it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import harness

PHASES = ("parity", "smoke", "fixed", "real")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def upstream_trace(log):
    """The upstream client's action digest, step count and success, as check_parity reads them."""
    found = {key: re.search(pattern, log) for key, pattern in
             (("action_sha256", r"action_sha256=(\w+)"), ("env_steps", r"env_steps=(\d+)"),
              ("success", r"Success: (True|False)"))}
    return {key: match[0] if match else None for key, match in found.items()}


def read_run(manifest):
    """A run manifest without process names, which say what else runs on the machine."""
    run = json.loads(manifest.read_text())
    for when in ("system_before", "system_after"):
        run.get(when, {}).pop("top_processes", None)
    return run


def attempts(tree, phase):
    """The phase directory, then its rerun directories in rerun order."""
    reruns = [(int(m[1]), p) for p in tree.glob(f"{phase}-rerun*") if (m := re.fullmatch(rf"{phase}-rerun(\d+)", p.name))]
    return [tree / phase, *(p for _, p in sorted(reruns))]


def pack(tree, machine):
    environments, runs, inference, superseded = [], [], [], []
    latest = {}
    timing = tree / "timing/timing.json"
    if timing.exists():
        record = json.loads(timing.read_text())
        inference.append({"env": record["environment"], "machine": machine, "host": machine, **record})
        environments.append({"env": record["environment"], "machine": machine, "phase": "timing"})
    for phase, root in ((phase, root) for phase in PHASES for root in attempts(tree, phase)):
        if not (root / "environment.json").exists():
            continue
        env = json.loads((root / "environment.json").read_text())
        environments.append({"env": env, "machine": machine, "phase": phase, "attempt": root.name})
        checks = {path.name.removesuffix("-parity.json"): json.loads(path.read_text())
                  for path in root.glob("*-parity.json")}
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            manifest = directory / "run.json"
            if not manifest.exists():
                raise ValueError(f"{directory} has no run.json; pack only finished phases")
            row = {"env": env, "machine": machine, "phase": phase, "attempt": root.name, "run_id": directory.name,
                   "run": read_run(manifest),
                   "episodes": read_jsonl(directory / "episodes.jsonl")}
            if phase == "parity":
                suite = directory.name.split("-", 1)[0]
                row["parity"] = checks.get(suite)
                if directory.name.endswith("-upstream"):
                    row["upstream_trace"] = upstream_trace((directory / "client.log").read_text())
            if (phase, directory.name) in latest:
                superseded.append({**latest[phase, directory.name], "superseded_by": root.name})
            latest[phase, directory.name] = row
    runs = list(latest.values())
    return environments, runs, inference, superseded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    environments, runs, inference, superseded = pack(args.tree, args.machine)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("realtime_environment", environments), ("realtime_runs", runs),
                       ("realtime_inference", inference), ("realtime_runs_superseded", superseded)):
        with (args.out / f"{name}.jsonl").open("w") as out:
            out.writelines(harness.redact(json.dumps(row, separators=(",", ":"))) + "\n" for row in rows)
    print(f"packed {len(runs)} runs, {sum(len(r['episodes']) for r in runs)} episodes, "
          f"{len(inference)} timing record(s), {len(superseded)} superseded attempt(s) into {args.out}")


if __name__ == "__main__":
    main()
