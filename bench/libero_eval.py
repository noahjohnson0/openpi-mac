"""Closed-loop LIBERO evaluation of pi0.5 served from this Mac.

For each suite it starts `openpi_mac.serving.server` (MLX) and runs openpi's own, unmodified
LIBERO client (examples/libero/main.py, through scripts/libero_main_mac.py for headless
rendering on macOS), then parses the client's log into one JSON record per suite in
results/libero.jsonl with per-task success, latency, versions and the exact commands.

The protocol is openpi's (examples/libero/README.md): 10 tasks per suite, 50 trials per task,
replan every 5 steps, seed 7. Setup: bash scripts/libero_env.sh

  uv run python bench/libero_eval.py --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
      --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --suites libero_spatial libero_object \
      libero_goal libero_10 --parallel 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
from openpi_mac.config import DATA_HOME, TOKENIZER_PATH
from openpi_mac.serving.policy import find_norm_stats
from openpi_mac.tokenizer import PaligemmaTokenizer
from openpi_mac.inference_options import add_mlx_args, inference_arguments, parse_mlx_args

MAC = Path(__file__).resolve().parents[1]  # this repository
OPENPI = MAC / "third_party/openpi"  # upstream openpi, pinned as a git submodule
CLIENT_PY = MAC / ".venv-libero/bin/python"  # made by scripts/libero_env.sh
WRAPPER = MAC / "scripts/libero_main_mac.py"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _wait_server(port: int, proc: subprocess.Popen, logfile: Path, timeout: float = 600) -> None:
    deadline = time.monotonic() + timeout
    with logfile.open() as reader:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}; see {logfile}")
            if any(f"serving on 127.0.0.1:{port}" in line for line in reader):
                return
            time.sleep(1)
    raise TimeoutError(f"server on {port} not up after {timeout}s")


def parse_client_log(text: str) -> dict:
    tasks, cur = [], None
    completed = successes = previous_completed = previous_successes = 0
    for line in text.splitlines():
        if m := re.search(r"Task: (.+)$", line):
            cur = m.group(1).strip()
        elif m := re.search(r"# episodes completed so far: (\d+)", line):
            completed = int(m.group(1))
        elif m := re.search(r"# successes: (\d+)", line):
            successes = int(m.group(1))
        elif (m := re.search(r"Current task success rate: ([\d.]+)", line)) and cur:
            tasks.append({"task": cur, "success_rate": float(m.group(1)),
                          "episodes": completed - previous_completed, "successes": successes - previous_successes})
            previous_completed, previous_successes = completed, successes
    total = re.findall(r"Total success rate: ([\d.]+)", text)
    episodes = re.findall(r"Total episodes: (\d+)", text)
    return {"success_rate": float(total[-1]) if total else None,
            "episodes": int(episodes[-1]) if episodes else None, "tasks": tasks}


def wilson95(successes: int, episodes: int) -> list[float]:
    """Two-sided Wilson score interval for the episode success fraction."""
    if episodes < 1 or not 0 <= successes <= episodes:
        raise ValueError("invalid success counts")
    z = statistics.NormalDist().inv_cdf(0.975)
    p = successes / episodes
    den = 1 + z**2 / episodes
    center = (p + z**2 / (2 * episodes)) / den
    half = z * math.sqrt(p * (1 - p) / episodes + z**2 / (4 * episodes**2)) / den
    return [max(0., center - half), min(1., center + half)]


def parse_server_log(text: str) -> dict:
    ms = [float(x) for x in re.findall(r"infer_ms=([\d.]+)", text)]
    if not ms:
        return {}
    return {"calls": len(ms), "infer_median_ms": round(statistics.median(ms), 2),
            "infer_p90_ms": round(harness.pct(ms, 90), 2)}


def run_suite(suite: str, port: int, args, out_dir: Path) -> dict:
    log_dir = out_dir / suite
    log_dir.mkdir(parents=True, exist_ok=True)
    server_cmd = [sys.executable, "-m", "openpi_mac.serving.server", "--config", args.config,
                  "--checkpoint", args.checkpoint, *inference_arguments(args), "--port", str(port),
                  "--host", "127.0.0.1", "--seed", str(args.seed), "--log-timing"]
    if args.norm_stats:
        server_cmd += ["--norm-stats", args.norm_stats]
    client_cmd = [str(CLIENT_PY), str(WRAPPER), "--args.host", "127.0.0.1", "--args.port", str(port),
                  "--args.task-suite-name", suite, "--args.num-trials-per-task", str(args.trials),
                  "--args.video-out-path", str(log_dir / "videos")]
    env = dict(os.environ)
    env.pop("LIBERO_MAX_TASKS", None)
    env["LIBERO_TASK_IDS"] = ",".join(map(str, args.task_ids))
    t0 = time.time()
    with open(log_dir / "server.log", "w") as slog:
        server = subprocess.Popen(server_cmd, stdout=slog, stderr=subprocess.STDOUT, cwd=MAC)
        try:
            _wait_server(port, server, log_dir / "server.log")
            with open(log_dir / "client.log", "w") as clog:
                rc = subprocess.run(client_cmd, stdout=clog, stderr=subprocess.STDOUT, cwd=OPENPI, env=env).returncode
        finally:
            server.terminate()
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    log_text = (log_dir / "client.log").read_text()
    res = parse_client_log(log_text)
    if (rc or "Caught exception:" in log_text or res["episodes"] != len(args.task_ids) * args.trials
            or len(res["tasks"]) != len(args.task_ids) or res["success_rate"] is None):
        raise RuntimeError(f"incomplete {suite} evaluation (exit={rc}, episodes={res['episodes']}); see {log_dir}")
    successes = re.findall(r"# successes: (\d+)", log_text)
    if not successes or int(successes[-1]) != round(res["success_rate"] * res["episodes"]):
        raise ValueError(f"inconsistent success counts in {log_dir}")
    res["successes"] = int(successes[-1])
    res["wilson95"] = wilson95(res["successes"], res["episodes"])
    tokenizer = PaligemmaTokenizer(200)
    for task_id, task in zip(args.task_ids, res["tasks"], strict=True):
        if task["episodes"] != args.trials or not math.isclose(task["success_rate"], task["successes"] / args.trials):
            raise ValueError(f"inconsistent task counts for {suite}/{task_id}")
        task["task_id"] = task_id
        task["prompt_tokens"] = int(tokenizer.tokenize(task["task"])[1].sum())
    res.update({"suite": suite, "client_rc": rc, "wall_s": round(time.time() - t0, 1),
                "latency": parse_server_log((log_dir / "server.log").read_text()),
                "server_cmd": shlex.join(server_cmd), "client_cmd": shlex.join(client_cmd), "logs": str(log_dir)})
    print(json.dumps({k: res[k] for k in ("suite", "success_rate", "episodes", "wall_s", "client_rc")}), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=["pi05_libero"], default="pi05_libero")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--norm-stats", default=None)
    ap.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--max-tasks", type=int, default=0, help="first N tasks per suite only (smoke test)")
    ap.add_argument("--task-ids", nargs="+", type=int)
    add_mlx_args(ap)
    ap.add_argument("--seed", type=int, default=0, help="server noise seed")
    ap.add_argument("--parallel", type=int, default=1, help="suites run at once, one server each")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--out", default=str(MAC / "runs/libero"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--records", type=Path, default=harness.RESULTS / "libero.jsonl")
    args = parse_mlx_args(ap)

    if args.trials < 1 or args.parallel < 1 or not 0 <= args.max_tasks <= 10:
        ap.error("invalid trial, parallel or task count")
    if args.max_tasks and args.task_ids:
        ap.error("choose --task-ids or --max-tasks")
    args.task_ids = args.task_ids or list(range(args.max_tasks or 10))
    if len(set(args.task_ids)) != len(args.task_ids) or any(i not in range(10) for i in args.task_ids):
        ap.error("task IDs must be distinct and in [0, 9]")
    if len(set(args.suites)) != len(args.suites):
        ap.error("duplicate suite")
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root))
    norm = find_norm_stats(Path(args.norm_stats or args.checkpoint).expanduser(), "physical-intelligence/libero")
    assets = {"checkpoint": harness.checkpoint_id(Path(args.checkpoint)), "norm_stats": harness.checkpoint_id(norm),
              "tokenizer": harness.checkpoint_id(TOKENIZER_PATH)}
    if args.prefill_calibration:
        assets["prefill_calibration"] = harness.checkpoint_id(Path(args.prefill_calibration))
    openpi_commit = subprocess.check_output(["git", "-C", str(OPENPI), "rev-parse", "HEAD"], text=True).strip()
    libero_commit = subprocess.check_output(
        ["git", "-C", str(OPENPI / "third_party/libero"), "rev-parse", "HEAD"], text=True,
    ).strip()
    before = harness.system_snapshot()
    env = harness.environment()  # before the run: the commit the servers actually load
    with cf.ThreadPoolExecutor(args.parallel) as ex:
        futs = [ex.submit(run_suite, s, args.port + i, args, out_dir) for i, s in enumerate(args.suites)]
        results = [f.result() for f in futs]
    rec_path = args.records
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rec_path, "a") as f:
        for r in results:
            rec = {"name": f"libero_{r['suite']}" + (f"_{args.tag}" if args.tag else ""),
                   "result": r, "openpi_commit": openpi_commit,
                   "protocol": {"trials_per_task": args.trials, "max_tasks": args.max_tasks or None,
                                "cams": 2, "image_shape": [224, 224, 3], "horizon": 10, "dtype": args.dtype,
                                "boundary": "closed-loop simulator episodes", **assets,
                                "libero_commit": libero_commit, "discrete_state_input": False,
                                "siglip_gelu_fp32": args.siglip_gelu_fp32 and not args.tuned,
                                "compile": not args.no_compile, "token_bucket": 0 if args.tuned else args.bucket,
                                "num_steps": args.steps, "quant": args.quant, "inference_argv": inference_arguments(args),
                                "task_ids": args.task_ids, "parallel": args.parallel,
                                "server_seed": args.seed, "client_seed": 7, "replan_steps": 5},
                   "env": env, "system_before": before}
            line = json.dumps(rec)
            for root, variable in ((sys.executable, "$PYTHON"), (CLIENT_PY, "$LIBERO_PY"),
                                   (DATA_HOME, "$OPENPI_MAC_HOME"), (MAC, "$REPO")):
                line = line.replace(str(root), variable)
            f.write(harness.redact(line) + "\n")
    rates = [r["success_rate"] for r in results if r["success_rate"] is not None]
    if rates:
        print(f"mean success over {len(rates)} suites: {100 * statistics.fmean(rates):.2f}%")


if __name__ == "__main__":
    main()
