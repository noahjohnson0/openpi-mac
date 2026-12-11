"""Model-free policy server speaking the openpi websocket protocol, for testing LIBERO clients.

Protocol (same as src/openpi/serving/websocket_policy_server.py): on connect the server sends a
msgpack-numpy metadata dict; then for every observation dict it receives it replies with
{"actions": float array of shape (chunk, 7)}. LIBERO actions are
[dx, dy, dz, droll, dpitch, dyaw, gripper] with gripper -1 = open, +1 = close.

Modes:
  zeros    all-zero actions (arm holds still).
  gripper  small circular end-effector motion; the gripper toggles open/closed every chunk,
           so a rendered video shows visible motion.

It checks the observation keys and shapes examples/libero/main.py sends and logs them once.

Usage: python mac/scripts/libero_stub_server.py --port 8000 --mode gripper
Needs only numpy, websockets>=13 and openpi_client (packages/openpi-client).
"""

import argparse
import asyncio
import logging
import time

import numpy as np
from openpi_client import msgpack_numpy
import websockets
import websockets.asyncio.server as ws_server

EXPECTED = {
    "observation/image": (224, 224, 3),
    "observation/wrist_image": (224, 224, 3),
    "observation/state": (8,),
}


def make_policy(mode, chunk):
    calls = 0

    def infer(obs):
        nonlocal calls
        for key, shape in EXPECTED.items():
            if key not in obs:
                raise KeyError(f"missing observation key {key}")
            if tuple(obs[key].shape) != shape:
                raise ValueError(f"{key} has shape {obs[key].shape}, expected {shape}")
        if calls == 0:
            logging.info(
                "first observation: %s prompt=%r",
                {k: (v.dtype.name, v.shape) for k, v in obs.items() if hasattr(v, "shape")},
                obs.get("prompt"),
            )
        actions = np.zeros((chunk, 7), dtype=np.float64)
        if mode == "gripper":
            phase = calls * chunk + np.arange(chunk)
            actions[:, 0] = 0.3 * np.cos(phase / 8.0)
            actions[:, 1] = 0.3 * np.sin(phase / 8.0)
            actions[:, 6] = 1.0 if calls % 2 else -1.0
        calls += 1
        return {"actions": actions}

    return infer


async def serve(host, port, mode, chunk):
    infer = make_policy(mode, chunk)
    metadata = {"policy": "stub", "mode": mode, "action_horizon": chunk}

    async def handler(websocket):
        logging.info("connection from %s", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
            except websockets.ConnectionClosed:
                logging.info("connection from %s closed", websocket.remote_address)
                return
            t = time.monotonic()
            out = infer(obs)
            out["server_timing"] = {"infer_ms": (time.monotonic() - t) * 1000}
            await websocket.send(packer.pack(out))

    async with ws_server.serve(handler, host, port, compression=None, max_size=None):
        logging.info("stub policy (%s, chunk=%d) listening on %s:%d", mode, chunk, host, port)
        await asyncio.Future()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mode", choices=["zeros", "gripper"], default="gripper")
    p.add_argument("--chunk", type=int, default=10, help="actions per reply (main.py uses the first replan_steps)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(a.host, a.port, a.mode, a.chunk))
