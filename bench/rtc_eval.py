"""Run the preregistered RTC benchmark phases under the machine's GPU lock."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time

import harness
from libero_eval import CLIENT_PY
from libero_eval import MAC
from libero_eval import OPENPI
from libero_eval import WRAPPER
from libero_eval import _wait_server
import mlx.core as mx
import numpy as np
from openpi_mac.config import DATA_HOME
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.inference_options import add_mlx_args, inference_arguments, parse_mlx_args
from openpi_mac.sample import fixed_inputs
from openpi_mac.serving.policy import CONFIGS
from openpi_mac.serving.policy import find_norm_stats
from openpi_mac.serving.policy import load_served_policy

SUITES = ("libero_10", "libero_spatial")
PAPER_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

sys.path.insert(0, str(MAC / "scripts"))
from libero_realtime import PAPER_PROTOCOLS  # noqa: E402


def run_environment(args):
    cfg = CONFIGS[args.config]
    env = harness.environment()
    env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=MAC, text=True).strip()
    env["git_dirty"] = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
        cwd=MAC, text=True,
    ).strip())
    env["libero_submodule"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD:third_party/libero"], cwd=OPENPI, text=True
    ).strip()
    if platform.system() == "Darwin":
        displays = subprocess.check_output(["system_profiler", "SPDisplaysDataType", "-json"], text=True, timeout=30)
        gpu = json.loads(displays)["SPDisplaysDataType"][0]
        env["gpu"] = {"model": gpu["sppci_model"], "cores": int(gpu["sppci_cores"])}
    env["server_packages"] = {d.metadata["Name"]: d.version for d in distributions()}
    if args.phase != "timing":
        env["client"] = json.loads(subprocess.check_output([
            str(CLIENT_PY), "-c", ("from importlib.metadata import distributions; import json, platform; "
                                   "print(json.dumps({'python': platform.python_version(), "
                                   "'packages': {d.metadata['Name']: d.version for d in distributions()}}))"),
        ], text=True))
    checkpoint = Path(args.checkpoint).expanduser()
    norm = Path(args.norm_stats or checkpoint).expanduser()
    if cfg.lerobot_preprocessing:
        stats = [norm / f"policy_{stage}processor.json" for stage in ("pre", "post")]
        files = [norm / s["state_file"] for p in stats for s in json.loads(p.read_text())["steps"] if "state_file" in s]
        stats.extend(files)
    else:
        stats = [find_norm_stats(norm, cfg.asset_id)]
    weights = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    env["input_assets"] = {}
    for path in (weights, *stats, TOKENIZER_PATH, *[p for p in (args.adapter, args.prefill_calibration) if p]):
        path = Path(path).expanduser()
        with path.open("rb") as source:
            env["input_assets"][str(path)] = hashlib.file_digest(source, "sha256").hexdigest()
    env["inference_arguments"] = inference_arguments(args)
    env["input_shape"] = {"cameras": 2, "model_image_hw": [224, 224], "action_horizon": cfg.action_horizon,
                          "max_prompt_tokens": 200, "token_bucket": 0 if args.tuned else args.bucket, "state_tokens": cfg.discrete_state_input,
                          "flow_steps": args.steps, "dtype": args.dtype}
    return env


def measurement_status(before, after, environment):
    if before["contended"] or after["other_cpu_pct"] >= 10:
        return "contended"
    return "official" if before["gpu_util_pct"] is not None and not environment["git_dirty"] else "unverified"


def time_policy(args):
    from run import mlx_memory

    env = run_environment(args)
    before = harness.system_snapshot()
    policy = load_served_policy("pi05_libero", args.checkpoint, args.norm_stats, seed=0, options=args)
    images, state, noise = fixed_inputs(cams=2, action_horizon=10)
    obs = {"observation/image": images["base_0_rgb"], "observation/wrist_image": images["left_wrist_0_rgb"],
           "observation/state": state, "prompt": "pick up the black bowl and place it on the plate"}
    prior = policy.infer(obs, noise=noise)["actions"][5:]
    env["input_shape"]["prompt_tokens"] = int(policy.policy.tok.tokenize(obs["prompt"])[1].sum())
    guided = {**obs, "rtc": {"previous_actions": prior, "delay": 2}}
    calls = {"plain": [], "rtc": []}
    mx.reset_peak_memory()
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
    memory = {"peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
              "active_mem_gb": round(mx.get_active_memory() / 1e9, 2), "memory": mlx_memory(policy.policy)}
    after = harness.system_snapshot()
    return {**memory, "calls": calls, "warmup_pairs": 5, "environment": env, "system_before": before,
            "system_after": after, "measurement_status": measurement_status(before, after, env),
            "timing_boundary": "ServedPolicy.infer policy_timing.infer_ms, through action materialization",
            "fixture_seed": 0, "server_seed": 0, "guidance_weight": 5, "delay": 2, "overlap": 5}


def time_guidance(args):
    """Plain, autodiff-guided and transpose-guided sampling on one model, interleaved, with action error.

    Both guided samplers share the weights, observation, prefix and noise. Action error is against the same
    sampler at float32, through MLX's autodiff, over eight noise samples.
    """
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.serving.policy import ServedPolicy
    from run import mlx_memory

    env = run_environment(args)
    horizon, stride = CONFIGS[args.config].action_horizon, int(args.replan_steps[0])
    delay = int(args.sweep_delays[0])
    before = harness.system_snapshot()
    load = lambda checkpoint, options: load_served_policy(args.config, checkpoint, args.norm_stats, seed=0, options=options)
    policy = load(args.checkpoint, args)
    autodiff = ServedPolicy(policy.cfg, Policy(policy.policy.model, policy.policy.tok, dataclasses.replace(
        policy.policy.cfg, guided_transposes=False)), policy.norm)
    images, state, noise = fixed_inputs(cams=2, action_horizon=horizon)
    obs = {"observation/image": images["base_0_rgb"], "observation/wrist_image": images["left_wrist_0_rgb"],
           "observation/state": state, "prompt": "pick up the black bowl and place it on the plate"}
    prior = policy.infer(obs, noise=noise)["actions"][stride:]
    guided = {**obs, "rtc": {"previous_actions": prior, "delay": delay, "guidance_weight": args.guidance_weight}}
    variants = {"plain": (policy, obs), "rtc_autodiff": (autodiff, guided), "rtc": (policy, guided)}
    calls = {name: [] for name in variants}
    mx.reset_peak_memory()
    for i in range(35):
        names = list(variants)
        for name in names[i % 3:] + names[:i % 3]:
            timing = variants[name][0].infer(variants[name][1], noise=noise)["policy_timing"]
            if i >= 5:
                calls[name].append(timing)
    memory = {"peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2),
              "active_mem_gb": round(mx.get_active_memory() / 1e9, 2), "memory": mlx_memory(policy.policy)}
    after = harness.system_snapshot()
    noises = [np.random.default_rng(seed).standard_normal(noise.shape).astype(np.float32) for seed in range(8)]
    chunks = {name: np.stack([p.infer(o, noise=z)["actions"] for z in noises]) for name, (p, o) in variants.items()}
    options = argparse.Namespace(**{**vars(args), "dtype": "float32", "siglip_gelu_fp32": True})
    reference = load(args.reference_checkpoint, options)
    reference.policy.cfg = dataclasses.replace(reference.policy.cfg, guided_transposes=False)
    exact = {name: np.stack([reference.infer(o, noise=z)["actions"] for z in noises]) for name, (_, o) in variants.items()}
    error = {name: {"mean_abs": float(np.abs(chunks[name] - exact[name]).mean()),
                    "max_abs": float(np.abs(chunks[name] - exact[name]).max())} for name in variants}
    error["rtc_vs_rtc_autodiff"] = {"mean_abs": float(np.abs(chunks["rtc"] - chunks["rtc_autodiff"]).mean()),
                                    "max_abs": float(np.abs(chunks["rtc"] - chunks["rtc_autodiff"]).max())}
    env["input_shape"]["prompt_tokens"] = None if CONFIGS[args.config].discrete_state_input else int(
        policy.policy.tok.tokenize(obs["prompt"])[1].sum())
    return {**memory, "calls": calls, "warmup_rounds": 5, "environment": env, "system_before": before,
            "system_after": after, "measurement_status": measurement_status(before, after, env),
            "guided_copy_gb": round(sum(a.nbytes for a in policy.policy.guided_copies) / 1e9, 3),
            "action_error_robot_units": error, "action_error_noise_seeds": len(noises),
            "timing_boundary": "ServedPolicy.infer policy_timing.infer_ms, through action materialization",
            "fixture_seed": 0, "server_seed": 0, "guidance_weight": args.guidance_weight, "delay": delay,
            "overlap": len(prior)}


def run_id(suite, strategy, delay):
    return f"{suite}-{strategy}-{'wall' if delay is None else delay}"


def sweep_runs(args):
    """Every (suite, strategy, delay, replan) cell of a sweep, strategies adjacent within a condition."""
    return [(suite, strategy, None if delay == "wall" else int(delay), max(1, int(delay)) if replan == "d" else int(replan))
            for suite in args.suites for delay in args.sweep_delays for replan in args.replan_steps
            for strategy in args.strategies]


def sweep_id(args, suite, strategy, delay, replan):
    tag = f"{suite}-h{CONFIGS[args.config].action_horizon}-{strategy}-d{'wall' if delay is None else delay}-s{replan}"
    if strategy == "rtc" and args.guidance_weight != 5:
        tag += f"-b{args.guidance_weight:g}"
    if args.steps != 10:
        tag += f"-n{args.steps}"
    return tag + (f"-noise{args.action_noise:g}" if args.action_noise else "")


def phase_runs(args):
    """The (suite, strategy, delay) runs a smoke, fixed, real or literature phase evaluates, in order."""
    paper = PAPER_PROTOCOLS[args.protocol] if args.phase == "literature" else None
    if args.phase == "smoke":
        conditions = [("rtc", 2)]
    elif args.phase == "fixed":
        conditions = [("sync", 0)] + [(s, d) for d in (0, 2, 4, 6, 8) for s in ("naive", "rtc")]
    elif paper:
        conditions = [("rtc", d) for d in args.delays or paper.delays]
    else:
        conditions = [(s, None) for s in ("sync", "naive", "rtc")]
    runs = [(suite, strategy, delay) for strategy, delay in conditions for suite in args.suites]
    return [r for r in runs if not args.runs or run_id(*r) in args.runs]


def evaluate(args, suite, strategy, delay, *, replan=None, upstream=False, parity=False):
    tag = run_id(suite, strategy, delay) if replan is None else sweep_id(args, suite, strategy, delay, replan)
    if parity:
        tag += "-upstream" if upstream else "-parity"
    directory = args.out / tag
    directory.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server_cmd = [sys.executable, "-m", "openpi_mac.serving.server", "--config", args.config,
                  "--checkpoint", args.checkpoint, "--port", str(port),
                  "--host", "127.0.0.1", "--seed", "0", *inference_arguments(args)]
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
        if replan is not None:
            cmd += ["--replan-steps", str(replan), "--first-trial", str(args.first_trial),
                    "--guidance-weight", str(args.guidance_weight), "--action-noise", str(args.action_noise)]
        if delay is not None:
            cmd += ["--delay", str(delay)]
        if parity or args.max_tasks:
            cmd += ["--max-tasks", str(1 if parity else args.max_tasks)]

    print(f"starting {tag}", flush=True)
    before = harness.system_snapshot(names=True)
    result = {"suite": suite, "strategy": strategy, "delay": delay, "server_cmd": server_cmd, "client_cmd": cmd,
              "system_before": before, "client_seed": 7, "server_seed": 0,
              "timing_boundary": "client monotonic clock, request dispatch through fully decoded reply"}
    started = time.monotonic()
    with (directory / "server.log").open("w") as slog:
        server = subprocess.Popen(server_cmd, stdout=slog, stderr=subprocess.STDOUT, cwd=MAC)
        try:
            _wait_server(port, server, directory / "server.log")
            with (directory / "client.log").open("w") as clog:
                result["returncode"] = subprocess.run(
                    cmd, check=False, stdout=clog, stderr=subprocess.STDOUT, cwd=MAC, env=client_env,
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
    after = harness.system_snapshot(names=True)
    result.update(system_after=after, measurement_status=measurement_status(before, after, args.environment))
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "parity", "fixed", "real", "smoke", "literature", "sweep", "guidance"))
    parser.add_argument("--out", type=Path, required=True)
    cache = DATA_HOME
    add_mlx_args(parser)
    parser.add_argument("--checkpoint")
    parser.add_argument("--norm-stats")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--suites", choices=PAPER_SUITES, nargs="+")
    parser.add_argument("--protocol", choices=PAPER_PROTOCOLS, default="futurertc")
    parser.add_argument("--delays", type=int, nargs="+", help="subset of the literature sweep")
    sweep = parser.add_argument_group("sweep phase", "every combination of these settings, one run each")
    sweep.add_argument("--config", choices=("pi05_libero", "pi05_libero_lerobot"), default="pi05_libero",
                       help="horizon 10 (OpenPI) or horizon 50 (LeRobot) checkpoint")
    sweep.add_argument("--strategies", nargs="+", choices=("sync", "stop", "naive", "rtc"), default=["naive", "rtc"])
    sweep.add_argument("--sweep-delays", nargs="+", default=["2"], metavar="D", help="delay steps, or wall for measured delay")
    sweep.add_argument("--replan-steps", nargs="+", default=["5"], metavar="S",
                       help="minimum execution horizon; d means max(delay, 1), as in the paper's delay sweep")
    sweep.add_argument("--reference-checkpoint", help="float32 weights for the guidance phase's action error")
    sweep.add_argument("--first-trial", type=int, default=0)
    sweep.add_argument("--guidance-weight", type=float, default=5.0)
    sweep.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--runs", nargs="+", metavar="RUN_ID",
                        help="evaluate only these runs of a fixed or real phase, e.g. libero_10-rtc-4 (to repeat contended runs)")
    args = parse_mlx_args(parser, argv)
    paper = PAPER_PROTOCOLS[args.protocol] if args.phase == "literature" else None
    if args.phase not in ("sweep", "guidance"):
        args.config = paper.config if paper else "pi05_libero"
    elif "d" in args.replan_steps and "wall" in args.sweep_delays:
        parser.error("--replan-steps d needs fixed delays")
    if args.config == "pi05_libero_lerobot":
        args.checkpoint = args.checkpoint or str(cache / "pi05_libero_lerobot_v044")
    else:
        args.checkpoint = args.checkpoint or str(cache / "pi05_libero_mlx_bf16")
        args.norm_stats = args.norm_stats or str(cache / "pi05_libero_jax/assets")
    args.reference_checkpoint = args.reference_checkpoint or (
        args.checkpoint if args.config == "pi05_libero_lerobot" else str(cache / "pi05_libero"))
    args.suites = args.suites or (PAPER_SUITES if paper else SUITES)
    if args.trials is None:
        args.trials = 50 if paper else 2
    if args.delays and (not paper or not set(args.delays).issubset(paper.delays)):
        parser.error("--delays must be a subset of the selected literature protocol's delays")
    if args.runs:
        if args.phase not in ("fixed", "real"):
            parser.error("--runs applies to the fixed and real phases")
        planned = {run_id(*r) for r in phase_runs(argparse.Namespace(**{**vars(args), "runs": None}))}
        if unknown := sorted(set(args.runs) - planned):
            parser.error(f"--runs names runs the {args.phase} phase does not plan: {', '.join(unknown)}")
    args.out = args.out.resolve()
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True)
    if args.phase == "timing":
        (args.out / "timing.json").write_text(json.dumps(time_policy(args), indent=2) + "\n")
        return
    if args.phase == "guidance":
        (args.out / "guidance.json").write_text(json.dumps(time_guidance(args), indent=2) + "\n")
        return
    args.environment = run_environment(args)
    (args.out / "environment.json").write_text(json.dumps(args.environment, indent=2) + "\n")
    if args.phase == "parity":
        matches = [check_parity(args, suite) for suite in args.suites]
        raise SystemExit(0 if all(matches) else 1)
    if args.phase == "smoke":
        args.max_tasks, args.trials = 1, 1
    if args.phase == "sweep":
        for suite, strategy, delay, replan in sweep_runs(args):
            evaluate(args, suite, strategy, delay, replan=replan)
        return
    for suite, strategy, delay in phase_runs(args):
        evaluate(args, suite, strategy, delay)


if __name__ == "__main__":
    main()
