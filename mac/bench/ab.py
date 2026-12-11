"""A/B driver: run several MLX configs (benchmark + fidelity), interleaved over rounds, under the GPU lock.

  python bench/ab.py --rounds 2 base="" fuse-expert="--fuse expert" q8="--fuse expert --quant expert:8"

Interleaving rounds spreads background drift across configs. Prints a summary table.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LOCK = Path("~/.cache/openpi-mac/gpu.lock").expanduser()


def run(cmd: list[str]) -> str:
    full = ["flock", str(LOCK), sys.executable, *cmd]
    p = subprocess.run(full, capture_output=True, text=True, env=os.environ)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stderr[-2000:]}")
    return p.stdout


def main():
    rounds, fid, configs = 1, True, []
    for a in sys.argv[1:]:
        if a.startswith("--rounds"):
            rounds = int(a.split("=")[1])
        elif a == "--no-fidelity":
            fid = False
        else:
            name, _, flags = a.partition("=")
            configs.append((name, shlex.split(flags)))
    bench: dict[str, list[dict]] = {n: [] for n, _ in configs}
    for r in range(rounds):
        for name, flags in configs:
            out = run([str(HERE / "run.py"), "mlx", *flags, "--tag", f"ab-{name}"])
            rec = next(json.loads(l) for l in out.splitlines() if l.startswith("{"))
            bench[name].append(rec)
            print(f"[round {r}] {name:22s} {rec['median_ms']:6.1f} ms  ({rec['label']})", flush=True)
    fidelity = {}
    if fid:
        for name, flags in configs:
            out = run([str(HERE / "fidelity.py"), "check", "--name", name, *flags])
            fidelity[name] = json.loads(out[out.index("{"):])
    print(f"\n{'config':22s} {'median':>7s} {'p90':>7s} {'prefill':>8s} {'denoise':>8s}  {'cos_min/base':>12s} {'maxabs/base':>11s} {'cos_min/fp32':>12s} {'maxabs/fp32':>11s}")
    for name, _ in configs:
        rs = bench[name]
        med = statistics.median(r["median_ms"] for r in rs)
        p90 = statistics.median(r["p90_ms"] for r in rs)
        pre = statistics.median(r["prefill_median_ms"] for r in rs)
        den = statistics.median(r["denoise_median_ms"] for r in rs)
        f = fidelity.get(name, {})
        b, t = f.get("vs_baseline", {}), f.get("vs_torch_fp32", {})
        print(f"{name:22s} {med:7.1f} {p90:7.1f} {pre:8.1f} {den:8.1f}  {b.get('cos_min', float('nan')):12.6f} "
              f"{b.get('max_abs', float('nan')):11.4f} {t.get('cos_min', float('nan')):12.6f} {t.get('max_abs', float('nan')):11.4f}")


if __name__ == "__main__":
    main()
