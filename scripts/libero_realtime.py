"""Run synchronous, delayed asynchronous, or RTC LIBERO over openpi WebSockets."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import runpy
import time

from libero_support import MAIN
from libero_support import action_bytes
from libero_support import configure_headless
import numpy as np

CONTROL_PERIOD = 0.05
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


@dataclass(frozen=True)
class PaperProtocol:
    action_horizon: int
    stride: int
    delays: tuple
    config: str


PAPER_PROTOCOLS = {
    "futurertc": PaperProtocol(50, 25, (5, 10, 15, 20), "pi05_libero_lerobot"),
    "eapn-low": PaperProtocol(10, 5, (1, 2, 3, 4), "pi05_libero"),
    "eapn-high": PaperProtocol(50, 25, (5, 10, 15), "pi05_libero_lerobot"),
}


def _hold_action(gripper):
    """Hold position in a relative action space while keeping the last gripper command."""
    return [0.0] * 6 + [gripper]


def rollout(infer, observe, step, executor, *, strategy, delay, replan_steps, stats, guidance_weight=5.0,
            fixed_handoffs=False):
    """Run one settled episode. Step returns true at success or the step limit.

    A fixed delay advances simulation time while a background request runs. For
    real delay, the reply timestamp sets the number of elapsed 50 ms control
    periods even if rendering runs slower than the logical controller clock.
    For measured latency, seed the delay queue in RTC Algorithm 1 with the
    available overlap (H - s). Prefix padding tracks the actual hold action
    if the predicted delay outlasts that overlap. The prefix_held counter tracks
    forecast hold rows sent in RTC requests. With fixed handoffs, the first
    request is pulled forward to K-d, so swaps are at K, 2K, ...
    including startup, as in FutureRTC's stale-input baseline timeline.
    """
    def request(obs, started):
        response = infer(obs)
        elapsed = time.perf_counter() - started
        actions = np.asarray(response["actions"])
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < replan_steps:
            raise ValueError("LIBERO policy must return at least replan_steps rows of 7 actions")
        if not np.isfinite(actions).all():
            raise ValueError("nonfinite action in policy response")
        return actions, elapsed

    def record(elapsed):
        steps = int(elapsed / CONTROL_PERIOD) if delay is None else delay
        stats["rpc_ms"].append(1000 * elapsed)
        stats["delays"].append(steps)
        return steps

    stats.setdefault("prefix_held", 0)
    actions, elapsed = request(observe(), time.perf_counter())
    record(elapsed)
    forecast = deque([len(actions) - replan_steps], maxlen=10)
    cursor = 0
    launch_at = replan_steps
    if fixed_handoffs and strategy != "sync":
        if delay is None or not 0 <= delay <= min(replan_steps, len(actions) - replan_steps):
            raise ValueError("fixed handoffs require a fixed d with 0 <= d <= K and K + d <= H")
        launch_at -= delay
    last_gripper = -1.0

    def advance():
        nonlocal cursor, last_gripper
        if cursor < len(actions):
            action = actions[cursor].tolist()
            last_gripper = action[-1]
        else:
            stats["hold_steps"] += 1
            action = _hold_action(last_gripper)
        cursor += 1
        return step(action)

    while True:
        while cursor < launch_at:
            if advance():
                return

        obs = observe()
        if strategy == "sync":
            actions, elapsed = request(obs, time.perf_counter())
            record(elapsed)
            cursor = 0
            continue

        if strategy == "rtc":
            predicted_delay = min(max(forecast) if delay is None else delay, len(actions) - 1)
            prior = actions[cursor:]
            prefix_held = max(0, predicted_delay - len(prior))
            if prefix_held:
                # The final buffered action sets the gripper for the upcoming hold.
                gripper = prior[-1, -1] if len(prior) else last_gripper
                held = np.asarray(_hold_action(gripper), dtype=actions.dtype)
                padding = np.broadcast_to(held, (prefix_held, len(held)))
                prior = np.concatenate((prior, padding), axis=0)
                stats["prefix_held"] += prefix_held
            if len(prior):
                obs["rtc"] = {
                    "previous_actions": prior,
                    "delay": predicted_delay,
                    "guidance_weight": guidance_weight,
                }

        started = time.perf_counter()
        future = executor.submit(request, obs, started)
        spent = 0
        reply = None
        terminal = False
        try:
            while True:
                if delay is None and reply is None:
                    deadline = started + (spent + 1) * CONTROL_PERIOD
                    try:
                        reply = future.result(timeout=max(0.0, deadline - time.perf_counter()))
                    except TimeoutError:
                        if future.done():
                            reply = future.result()
                target = delay if delay is not None else (None if reply is None else int(reply[1] / CONTROL_PERIOD))
                if target is not None and spent >= target:
                    break
                terminal = advance()
                spent += 1
                if terminal:
                    break
        finally:
            # Drain before the next episode so requests never share a socket in flight.
            incoming, elapsed = future.result()
            d = record(elapsed)
        if terminal:
            return
        launch_at = replan_steps
        forecast.append(d)
        cursor = d
        actions = incoming
        if d >= len(incoming):
            stats["stale_chunks"] += 1


def evaluate_episode(env, initial_state, description, infer, executor, args, upstream, image_tools):
    defaults = upstream["Args"]()
    protocol = PAPER_PROTOCOLS.get(args.protocol)
    lerobot = protocol is not None and protocol.config == "pi05_libero_lerobot"
    if protocol is not None:
        env.seed(args.seed)
    env.reset()
    obs = env.set_init_state(initial_state)
    stats = {"rpc_ms": [], "delays": [], "hold_steps": 0, "stale_chunks": 0, "prefix_held": 0}
    digest = hashlib.sha256()
    steps = 0
    done = False

    def observe():
        images = {}
        for key, camera in (("image", "agentview_image"), ("wrist_image", "robot0_eye_in_hand_image")):
            image = np.ascontiguousarray(obs[camera][::-1, ::-1])
            if not lerobot:
                image = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(image, defaults.resize_size, defaults.resize_size)
                )
            images["observation/" + key] = image
        quat = obs["robot0_eef_quat"]
        if lerobot:
            # LeRobot converts the quaternion to float32 before computing axis-angle.
            quat = quat.astype(np.float32)
            one = np.float32(1.0)
            w = np.clip(quat[3], -one, one)
            den = np.sqrt(one - w * w)
            rotation = quat[:3] / den * (np.float32(2.0) * np.arccos(w)) if den > 1e-10 else np.zeros(3, np.float32)
        else:
            rotation = upstream["_quat2axisangle"](quat)
        state = np.concatenate((
            obs["robot0_eef_pos"],
            rotation,
            obs["robot0_gripper_qpos"],
        ))
        return {**images, "observation/state": state, "prompt": str(description)}

    def step(action):
        nonlocal obs, steps, done
        digest.update(action_bytes(action))
        obs, _, done, _ = env.step(action)
        steps += 1
        return done or steps >= defaults.num_steps_wait + MAX_STEPS[args.suite]

    error = None
    try:
        for _ in range(defaults.num_steps_wait):
            step(upstream["LIBERO_DUMMY_ACTION"])
        rollout(infer, observe, step, executor, strategy=args.strategy, delay=args.delay,
                replan_steps=args.replan_steps, stats=stats, guidance_weight=args.guidance_weight,
                fixed_handoffs=protocol is not None)
    except Exception as exc:
        logging.exception("LIBERO episode failed")
        error = f"{type(exc).__name__}: {exc}"

    return {"success": bool(done and error is None), "steps": steps, "error": error,
            "action_sha256": digest.hexdigest(), **stats}


def evaluate(args):
    configure_headless()
    from libero.libero import benchmark  # noqa: PLC0415
    from openpi_client import image_tools  # noqa: PLC0415
    from openpi_client import websocket_client_policy  # noqa: PLC0415

    upstream = runpy.run_path(str(MAIN))
    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    if args.strategy == "rtc" and not metadata.get("rtc"):
        raise RuntimeError("server does not advertise RTC support")
    protocol = PAPER_PROTOCOLS.get(args.protocol)
    if protocol and (metadata.get("action_horizon"), metadata.get("config")) != (
        protocol.action_horizon, protocol.config
    ):
        raise RuntimeError(f"{args.protocol} requires server config {protocol.config} with horizon {protocol.action_horizon}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as output, ThreadPoolExecutor(max_workers=1) as executor:
        for task_id in range(min(suite.n_tasks, args.max_tasks or suite.n_tasks)):
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            env, description = upstream["_get_libero_env"](task, upstream["LIBERO_ENV_RESOLUTION"], args.seed)
            try:
                for idx in range(args.trials):
                    row = {"suite": args.suite, "strategy": args.strategy, "delay": args.delay, "protocol": args.protocol,
                           "task": task_id, "episode": idx}
                    row.update(evaluate_episode(env, states[idx], description, client.infer, executor,
                                                args, upstream, image_tools))
                    print(json.dumps(row), file=output)
                    logging.info("task=%d episode=%d success=%s steps=%d hold=%d stale=%d prefix_held=%d",
                                 task_id, idx, row["success"], row["steps"], row["hold_steps"], row["stale_chunks"],
                                 row["prefix_held"])
                    if row["error"] is not None:
                        raise RuntimeError(row["error"])
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--suite", choices=MAX_STEPS, default="libero_spatial")
    parser.add_argument("--strategy", choices=("sync", "naive", "rtc"))
    parser.add_argument("--protocol", choices=("mac", *PAPER_PROTOCOLS), default="mac")
    parser.add_argument("--delay", type=int, metavar="STEPS", help="fixed delay, omit for measured 20 Hz delay")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials", type=int, default=50, help="episodes per task")
    parser.add_argument("--max-tasks", type=int, help="evaluate only the first N tasks")
    parser.add_argument("--replan-steps", type=int)
    parser.add_argument("--guidance-weight", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True, help="new per-episode JSONL file")
    args = parser.parse_args()
    protocol = PAPER_PROTOCOLS.get(args.protocol)
    args.strategy = args.strategy or ("rtc" if protocol else "sync")
    if protocol and args.delay not in protocol.delays:
        parser.error(f"--protocol {args.protocol} requires --delay in {protocol.delays}")
    if protocol and args.replan_steps not in (None, protocol.stride):
        parser.error(f"--protocol {args.protocol} fixes --replan-steps at {protocol.stride}")
    if args.replan_steps is None:
        args.replan_steps = protocol.stride if protocol else 5
    if args.delay is not None and args.delay < 0:
        parser.error("--delay must be nonnegative")
    if min(args.trials, args.replan_steps, args.max_tasks if args.max_tasks is not None else 1) < 1:
        parser.error("--trials, --replan-steps and --max-tasks must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evaluate(args)


if __name__ == "__main__":
    main()
