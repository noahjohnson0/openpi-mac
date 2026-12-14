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

    .venv/bin/python bench/rtc_pack.py --sweeps .scratch/sweep/screen .scratch/sweep/confirm \
        --machine m5-max --out results/rtc-diagnosis

packs `bench/rtc_eval.py sweep` output instead: each directory is a stage holding one output directory per
rtc_eval call. It writes sweep_<stage>.jsonl with one row per run, and no run is left out. A stage of
`bench/rtc_eval.py guidance` output is written to <stage>.jsonl, one row per call.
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


def pack_sweep(stage, machine):
    """One row per run of every rtc_eval sweep call under a stage directory."""
    rows = []
    for root in sorted(p for p in stage.iterdir() if (p / "environment.json").exists()):
        env = json.loads((root / "environment.json").read_text())
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            if not (directory / "run.json").exists():
                raise ValueError(f"{directory} has no run.json; pack only finished stages")
            episodes = read_jsonl(directory / "episodes.jsonl")
            for episode in episodes:
                episode["rpc_ms"] = [round(ms, 2) for ms in episode["rpc_ms"]]
            rows.append({"env": env, "machine": machine, "phase": "sweep", "stage": stage.name, "attempt": root.name,
                         "run_id": directory.name, "run": read_run(directory / "run.json"), "episodes": episodes})
    ids = [row["run_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{stage} holds a run id twice: {sorted({i for i in ids if ids.count(i) > 1})}")
    return rows


def pack_guidance(stage, machine):
    """One row per rtc_eval guidance call under a stage directory."""
    rows = []
    for path in sorted(stage.glob("*/guidance.json")):
        record = json.loads(path.read_text())
        rows.append({"env": record.pop("environment"), "machine": machine, "phase": "guidance", "stage": stage.name,
                     "attempt": path.parent.name, **record})
    return rows


def write(path, rows):
    with path.open("w") as out:
        out.writelines(harness.redact(json.dumps(row, separators=(",", ":"))) + "\n" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tree", type=Path)
    source.add_argument("--sweeps", type=Path, nargs="+")
    parser.add_argument("--machine", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sweeps:
        for stage in args.sweeps:
            if guidance := pack_guidance(stage, args.machine):
                write(args.out / f"{stage.name}.jsonl", guidance)
                print(f"packed {len(guidance)} timing record(s) of {stage.name}")
                continue
            rows = pack_sweep(stage, args.machine)
            write(args.out / f"sweep_{stage.name}.jsonl", rows)
            print(f"packed {len(rows)} runs, {sum(len(r['episodes']) for r in rows)} episodes of {stage.name}")
        return
    environments, runs, inference, superseded = pack(args.tree, args.machine)
    for name, rows in (("realtime_environment", environments), ("realtime_runs", runs),
                       ("realtime_inference", inference), ("realtime_runs_superseded", superseded)):
        write(args.out / f"{name}.jsonl", rows)
    print(f"packed {len(runs)} runs, {sum(len(r['episodes']) for r in runs)} episodes, "
          f"{len(inference)} timing record(s), {len(superseded)} superseded attempt(s) into {args.out}")


if __name__ == "__main__":
    main()
