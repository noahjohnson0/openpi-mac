"""Run the preregistered RTC benchmark phases under the machine's GPU lock."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import harness
from libero_eval import CLIENT_PY
from libero_eval import MAC
from libero_eval import REPO
from libero_eval import WRAPPER
from libero_eval import _wait_port
import numpy as np
from openpi_mac.sample import fixed_inputs
from openpi_mac.serving.policy import load_served_policy

SUITES = ("libero_10", "libero_spatial")
PAPER_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

sys.path.insert(0, str(MAC / "scripts"))
from libero_realtime import PAPER_PROTOCOLS  # noqa: E402


def time_policy(args):
    policy = load_served_policy("pi05_libero", args.checkpoint, args.norm_stats, seed=0)
    images, state, noise = fixed_inputs(cams=2, action_horizon=10)
    obs = {"observation/image": images["base_0_rgb"], "observation/wrist_image": images["left_wrist_0_rgb"],
           "observation/state": state, "prompt": "pick up the black bowl and place it on the plate"}
    prior = policy.infer(obs, noise=noise)["actions"][5:]
    guided = {**obs, "rtc": {"previous_actions": prior, "delay": 2}}
    calls = {"plain": [], "rtc": []}
    for i in range(35):
        order = ("plain", "rtc") if i % 2 == 0 else ("rtc", "plain")
        for name in order:
            out = policy.infer(obs if name == "plain" else guided, noise=noise)
            if name == "rtc":
                np.testing.assert_array_equal(out["actions"][:2], prior[:2])
                if not np.isfinite(out["actions"]).all():
                    raise ValueError("nonfinite guided action")
            if i >= 5:
                calls[name].append(out["policy_timing"])
    return {"calls": calls, "warmup_pairs": 5, "environment": harness.environment()}


def evaluate(args, suite, strategy, delay, *, upstream=False, parity=False):
    tag = f"{suite}-{strategy}-{'wall' if delay is None else delay}"
    if parity:
        tag += "-upstream" if upstream else "-parity"
    directory = args.out / tag
    directory.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server_cmd = [sys.executable, "-m", "openpi_mac.serving.server", "--config", args.config,
                  "--checkpoint", args.checkpoint, "--port", str(port),
                  "--host", "127.0.0.1", "--seed", "0"]
    if args.norm_stats:
        server_cmd += ["--norm-stats", args.norm_stats]
    client_env = dict(os.environ)
    if upstream:
        cmd = [str(CLIENT_PY), str(WRAPPER), "--args.port", str(port), "--args.task-suite-name", suite,
               "--args.num-trials-per-task", "1", "--args.video-out-path", str(directory / "videos")]
        client_env.update(LIBERO_ACTION_TRACE="1", LIBERO_MAX_TASKS="1")
    else:
        cmd = [str(CLIENT_PY), str(MAC / "scripts/libero_realtime.py"), "--port", str(port), "--suite", suite,
               "--strategy", strategy, "--trials", str(1 if parity else args.trials),
               "--output", str(directory / "episodes.jsonl")]
        if args.phase == "literature":
            cmd += ["--protocol", args.protocol]
        if delay is not None:
            cmd += ["--delay", str(delay)]
        if parity or args.max_tasks:
            cmd += ["--max-tasks", str(1 if parity else args.max_tasks)]

    print(f"starting {tag}", flush=True)
    result = {"suite": suite, "strategy": strategy, "delay": delay, "server_cmd": server_cmd, "client_cmd": cmd}
    started = time.monotonic()
    with (directory / "server.log").open("w") as slog:
        server = subprocess.Popen(server_cmd, stdout=slog, stderr=subprocess.STDOUT, cwd=MAC)
        try:
            _wait_port(port, server)
            with (directory / "client.log").open("w") as clog:
                result["returncode"] = subprocess.run(
                    cmd, check=False, stdout=clog, stderr=subprocess.STDOUT, cwd=REPO, env=client_env,
                    timeout=max(3600, args.trials * (args.max_tasks or 10) * 90),
                ).returncode
        except (RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
            result["error"] = str(exc)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    result["wall_s"] = time.monotonic() - started
    (directory / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"finished {tag}: {result.get('returncode')} in {result['wall_s']:.1f}s", flush=True)
    return directory


def check_parity(args, suite):
    old = evaluate(args, suite, "sync", 0, upstream=True, parity=True)
    new = evaluate(args, suite, "sync", 0, parity=True)
    log = (old / "client.log").read_text()
    old_digest = re.search(r"action_sha256=(\w+)", log)
    old_steps = re.search(r"env_steps=(\d+)", log)
    old_success = re.search(r"Success: (True|False)", log)
    row = json.loads((new / "episodes.jsonl").read_text())
    check = {"suite": suite,
             "upstream_digest": old_digest[1] if old_digest else None, "new_digest": row["action_sha256"],
             "upstream_steps": int(old_steps[1]) if old_steps else None, "new_steps": row["steps"],
             "upstream_success": old_success[1] == "True" if old_success else None, "new_success": row["success"]}
    check["match"] = (check["upstream_digest"], check["upstream_steps"], check["upstream_success"]) == (
        check["new_digest"], check["new_steps"], check["new_success"]
    )
    (args.out / f"{suite}-parity.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check), flush=True)
    return check["match"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "parity", "fixed", "real", "smoke", "literature"))
    parser.add_argument("--out", type=Path, required=True)
    cache = Path.home() / ".cache/openpi-mac"
    parser.add_argument("--checkpoint")
    parser.add_argument("--norm-stats")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--suites", choices=PAPER_SUITES, nargs="+")
    parser.add_argument("--protocol", choices=PAPER_PROTOCOLS, default="futurertc")
    parser.add_argument("--delays", type=int, nargs="+", help="subset of the literature sweep")
    args = parser.parse_args()
    paper = PAPER_PROTOCOLS[args.protocol] if args.phase == "literature" else None
    args.config = paper.config if paper else "pi05_libero"
    if args.config == "pi05_libero_lerobot":
        args.checkpoint = args.checkpoint or str(cache / "pi05_libero_lerobot_v044")
    else:
        args.checkpoint = args.checkpoint or str(cache / "pi05_libero_mlx_bf16")
        args.norm_stats = args.norm_stats or str(cache / "pi05_libero_jax/assets")
    args.suites = args.suites or (PAPER_SUITES if paper else SUITES)
    if args.trials is None:
        args.trials = 50 if paper else 2
    if args.delays and (not paper or not set(args.delays).issubset(paper.delays)):
        parser.error("--delays must be a subset of the selected literature protocol's delays")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    if args.phase == "timing":
        (args.out / "timing.json").write_text(json.dumps(time_policy(args), indent=2) + "\n")
        return
    (args.out / "environment.json").write_text(json.dumps(harness.environment(), indent=2) + "\n")
    if args.phase == "parity":
        matches = [check_parity(args, suite) for suite in args.suites]
        raise SystemExit(0 if all(matches) else 1)
    if args.phase == "smoke":
        args.max_tasks, args.trials = 1, 1
        conditions = [("rtc", 2)]
    elif args.phase == "fixed":
        conditions = [("sync", 0)] + [(s, d) for d in (0, 2, 4, 6, 8) for s in ("naive", "rtc")]
    elif paper:
        conditions = [("rtc", d) for d in args.delays or paper.delays]
    else:
        conditions = [(s, None) for s in ("sync", "naive", "rtc")]
    for strategy, delay in conditions:
        for suite in args.suites:
            evaluate(args, suite, strategy, delay)


if __name__ == "__main__":
    main()
