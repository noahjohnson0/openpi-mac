"""Run synchronous, delayed asynchronous, or RTC LIBERO over openpi WebSockets."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib
import json
import logging
from pathlib import Path
import runpy
import time

import numpy as np

from libero_main_mac import MAIN, action_bytes, configure_headless

CONTROL_PERIOD = 0.05
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def rollout(infer, observe, step, executor, *, strategy, delay, replan_steps, stats, guidance_weight=5.0):
    """Run one settled episode. Step returns true at success or the step limit.

    A fixed delay advances simulation time while a background request runs. For
    real delay, the reply timestamp sets the number of elapsed 50 ms control
    periods even if rendering runs slower than the logical controller clock.
    Chunk indexing and the ten-delay forecast follow RTC Algorithm 1.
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

    actions, elapsed = request(observe(), time.perf_counter())
    forecast = deque([record(elapsed)], maxlen=10)
    cursor = 0
    hold = [0.0] * 6 + [-1.0]

    def advance():
        nonlocal cursor
        if cursor < len(actions):
            action = actions[cursor].tolist()
            hold[-1] = action[-1]
        else:
            stats["hold_steps"] += 1
            action = hold
        cursor += 1
        return step(action)

    while True:
        while cursor < replan_steps:
            if advance():
                return

        obs = observe()
        if strategy == "sync":
            actions, elapsed = request(obs, time.perf_counter())
            record(elapsed)
            cursor = 0
            continue

        if strategy == "rtc" and cursor < len(actions):
            obs["rtc"] = {
                "previous_actions": actions[cursor:],
                "delay": max(forecast),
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
        forecast.append(d)
        cursor = d
        actions = incoming
        if d >= len(incoming):
            stats["stale_chunks"] += 1


def evaluate(args):
    configure_headless()
    from libero.libero import benchmark
    from openpi_client import image_tools, websocket_client_policy

    upstream = runpy.run_path(str(MAIN))
    defaults = upstream["Args"]()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    np.random.seed(args.seed)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    if args.strategy == "rtc" and not client.get_server_metadata().get("rtc"):
        raise RuntimeError("server does not advertise RTC support")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as output, ThreadPoolExecutor(max_workers=1) as executor:
        for task_id in range(min(suite.n_tasks, args.max_tasks or suite.n_tasks)):
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            env, description = upstream["_get_libero_env"](task, upstream["LIBERO_ENV_RESOLUTION"], args.seed)
            try:
                for idx in range(args.trials):
                    env.reset()
                    obs = env.set_init_state(states[idx])
                    stats = {"rpc_ms": [], "delays": [], "hold_steps": 0, "stale_chunks": 0}
                    digest = hashlib.sha256()
                    steps = 0
                    done = False

                    def observe():
                        images = {}
                        for key, camera in (("image", "agentview_image"), ("wrist_image", "robot0_eye_in_hand_image")):
                            image = np.ascontiguousarray(obs[camera][::-1, ::-1])
                            images["observation/" + key] = image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(image, defaults.resize_size, defaults.resize_size)
                            )
                        state = np.concatenate((
                            obs["robot0_eef_pos"],
                            upstream["_quat2axisangle"](obs["robot0_eef_quat"]),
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
                        rollout(client.infer, observe, step, executor, strategy=args.strategy, delay=args.delay,
                                replan_steps=args.replan_steps, stats=stats, guidance_weight=args.guidance_weight)
                    except Exception as exc:
                        logging.exception("task %d episode %d failed", task_id, idx)
                        error = f"{type(exc).__name__}: {exc}"

                    row = {"suite": args.suite, "strategy": args.strategy, "delay": args.delay,
                           "task": task_id, "episode": idx, "success": bool(done and error is None),
                           "steps": steps, "error": error, "action_sha256": digest.hexdigest(), **stats}
                    print(json.dumps(row), file=output)
                    logging.info("task=%d episode=%d success=%s steps=%d hold=%d stale=%d",
                                 task_id, idx, row["success"], steps, stats["hold_steps"], stats["stale_chunks"])
                    if error is not None:
                        raise RuntimeError(error)
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--suite", choices=MAX_STEPS, default="libero_spatial")
    parser.add_argument("--strategy", choices=("sync", "naive", "rtc"), default="sync")
    parser.add_argument("--delay", type=int, metavar="STEPS", help="fixed delay, omit for measured 20 Hz delay")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials", type=int, default=50, help="episodes per task")
    parser.add_argument("--max-tasks", type=int, help="evaluate only the first N tasks")
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--guidance-weight", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True, help="new per-episode JSONL file")
    args = parser.parse_args()
    if args.delay is not None and args.delay < 0:
        parser.error("--delay must be nonnegative")
    if min(args.trials, args.replan_steps, args.max_tasks if args.max_tasks is not None else 1) < 1:
        parser.error("--trials, --replan-steps and --max-tasks must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evaluate(args)


if __name__ == "__main__":
    main()
