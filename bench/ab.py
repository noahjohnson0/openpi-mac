"""A/B driver: run several MLX configs (benchmark + fidelity), interleaved over rounds, under the GPU lock.

  python bench/ab.py --rounds=3 --official --no-fidelity --out=.scratch/bench.jsonl \
      base="" fuse-expert="--fuse expert" kn="--kn expert"

Interleaving rounds spreads background drift across configs. Prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness

from openpi_mac.config import DATA_HOME

LOCK = DATA_HOME / "gpu.lock"


def run(cmd: list[str], *, lock_held: bool, python: str, env: dict[str, str]) -> str:
    full = [python, *cmd]
    if not lock_held:
        full = ["flock", str(LOCK), *full]
    p = subprocess.run(full, check=False, capture_output=True, text=True, env=os.environ | env)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stderr[-2000:]}")
    return p.stdout


def wait_quiet(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and harness.system_snapshot()["contended"]:
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--no-fidelity", action="store_true")
    ap.add_argument("--official", action="store_true", help="retry contended runs until each round is official")
    ap.add_argument("--lock-held", action="store_true", help="use only when the driver itself is running under flock")
    ap.add_argument("--idle-before", type=float, default=3, help="seconds before each official run's system snapshot")
    ap.add_argument("--wait-quiet", type=float, default=0, metavar="SECONDS",
                    help="before each run, outside the lock, wait up to this long for an idle CPU and GPU")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--case-python", action="append", default=[], metavar="NAME=PYTHON")
    ap.add_argument("--case-env", action="append", default=[], metavar="NAME=KEY=VALUE")
    ap.add_argument("configs", nargs="+", metavar="NAME=FLAGS")
    args = ap.parse_args()
    configs = []
    for config in args.configs:
        name, sep, flags = config.partition("=")
        if not sep or not name or any(name == n for n, _ in configs):
            ap.error(f"expected a unique NAME=FLAGS, got {config!r}")
        configs.append((name, shlex.split(flags)))
    cases = dict(configs)
    pythons = dict.fromkeys(cases, sys.executable)
    environments: dict[str, dict[str, str]] = {name: {} for name in cases}
    for entry in args.case_python:
        name, sep, value = entry.partition("=")
        if not sep or not value or name not in cases:
            ap.error(f"expected NAME=PYTHON for a configured case, got {entry!r}")
        pythons[name] = value
    for entry in args.case_env:
        name, sep, assignment = entry.partition("=")
        key, eq, value = assignment.partition("=")
        if not sep or not eq or not key or name not in cases:
            ap.error(f"expected NAME=KEY=VALUE for a configured case, got {entry!r}")
        environments[name][key] = value
    if args.rounds < 1:
        ap.error("--rounds must be positive")
    common = ["--out", str(args.out)] if args.out else []
    if args.official:
        common.extend(["--idle-before", str(args.idle_before)])
    bench: dict[str, list[dict]] = {n: [] for n, _ in configs}
    for r in range(args.rounds):
        offset = r % len(configs)
        pending = configs[offset:] + configs[:offset]
        retries = 0
        attempts = {name: 0 for name, _ in configs}
        while pending:
            name, flags = pending.pop(0)
            attempts[name] += 1
            wait_quiet(args.wait_quiet)
            out = run([str(HERE / "run.py"), "mlx", *flags, *common, "--tag", f"ab-{name}",
                       "--round", str(r + 1), "--attempt", str(attempts[name])],
                      lock_held=args.lock_held, python=pythons[name], env=environments[name])
            rec = next(json.loads(line) for line in out.splitlines() if line.startswith("{"))
            print(f"[round {r + 1}] {name:22s} {rec['median_ms']:6.2f} ms  ({rec['label']})", flush=True)
            if args.official and rec["label"] != "official":
                print(out.splitlines()[-1], flush=True)
                if retries >= args.max_retries:
                    raise SystemExit("official-run retry budget exhausted")
                retries += 1
                pending.append((name, flags))
            else:
                bench[name].append(rec)
    fidelity = {}
    if not args.no_fidelity:
        for name, flags in configs:
            out = run([str(HERE / "fidelity.py"), "check", "--name", name, *flags],
                      lock_held=args.lock_held, python=pythons[name], env=environments[name])
            fidelity[name] = json.loads(out[out.index("{"):])
    print(f"\n{'config':22s} {'median':>7s} {'range':>17s} {'p90':>7s} {'prefill':>8s} {'denoise':>8s}  "
          f"{'cos_min/base':>12s} {'maxabs/base':>11s} {'cos_min/fp32':>12s} {'maxabs/fp32':>11s}")
    for name, _ in configs:
        rs = bench[name]
        medians = [r["median_ms"] for r in rs]
        med = statistics.median(medians)
        spread = f"{min(medians):.2f}-{max(medians):.2f}"
        p90 = statistics.median(r["p90_ms"] for r in rs)
        pre = statistics.median(r.get("prefill_median_ms", float("nan")) for r in rs)
        den = statistics.median(r.get("denoise_median_ms", float("nan")) for r in rs)
        f = fidelity.get(name, {})
        b, t = f.get("vs_baseline", {}), f.get("vs_torch_fp32", {})
        print(f"{name:22s} {med:7.2f} {spread:>17s} {p90:7.2f} {pre:8.2f} {den:8.2f}  {b.get('cos_min', float('nan')):12.6f} "
              f"{b.get('max_abs', float('nan')):11.4f} {t.get('cos_min', float('nan')):12.6f} {t.get('max_abs', float('nan')):11.4f}")


if __name__ == "__main__":
    main()
