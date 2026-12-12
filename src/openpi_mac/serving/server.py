"""Serve a pi0.5 policy from a Mac over openpi's websocket protocol.

Same protocol as openpi's scripts/serve_policy.py (src/openpi/serving/websocket_policy_server.py):
the server sends a metadata dict on connect, then answers each msgpack-numpy observation with
an action dict carrying `policy_timing` and `server_timing`. Supported observation schemas are pi05_libero and pi05_droid.

  uv run python -m openpi_mac.serving.server --config pi05_libero \
      --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
      --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import http
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from openpi_mac.inference_options import add_mlx_args
from openpi_mac.serving import wire

log = logging.getLogger("openpi_mac.serve")


class PolicyServer:
    def __init__(self, policy=None, host: str = "127.0.0.1", port: int = 8000, log_timing: bool = False,
                 *, policy_factory=None):
        import mlx.core as mx

        self.host, self.port, self.log_timing = host, port, log_timing
        device = mx.default_device()

        def initialize():
            mx.set_default_device(device)
            mx.set_default_stream(mx.new_stream(device))

        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy", initializer=initialize)
        try:
            if policy_factory is not None:
                self.policy = self._worker.submit(policy_factory).result()
            else:
                self.policy = policy
                from openpi_mac.serving.policy import ServedPolicy

                if isinstance(policy, ServedPolicy):
                    mx.eval(policy.policy.model.parameters())
            self.metadata = self.policy.metadata
        except BaseException:
            self._worker.shutdown()
            raise
        self._inflight = 0

    def close(self):
        try:
            close = getattr(self.policy, "close", None)
            if close is not None:
                self._worker.submit(close).result()
        finally:
            self._worker.shutdown(wait=True, cancel_futures=True)

    async def _handler(self, ws):
        import websockets

        log.info("connection from %s", ws.remote_address)
        packer = wire.Packer()
        await ws.send(packer.pack(self.metadata))
        prev_total = None
        while True:
            try:
                start = time.monotonic()
                obs = wire.unpackb(await ws.recv())
                t = time.monotonic()
                if self._inflight >= 8:
                    await ws.send("Inference queue is full")
                    continue
                self._inflight += 1
                future = asyncio.get_running_loop().run_in_executor(self._worker, self.policy.infer, obs)
                future.add_done_callback(self._finished)
                action = await asyncio.shield(future)
                action["server_timing"] = {"infer_ms": (time.monotonic() - t) * 1000}
                if prev_total is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total * 1000
                await ws.send(packer.pack(action))
                if self.log_timing:
                    log.info(" ".join(f"{k}={v:.2f}" for k, v in action["policy_timing"].items()))
                prev_total = time.monotonic() - start
            except websockets.ConnectionClosed:
                log.info("connection from %s closed", ws.remote_address)
                break
            except Exception:
                log.exception("Inference request failed")
                await ws.send("Inference request failed")
                await ws.close(code=1011, reason="Inference request failed")
                break

    def _finished(self, future):
        self._inflight -= 1

    @staticmethod
    def _health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async def serve(self) -> None:
        from websockets.asyncio.server import serve

        async with serve(self._handler, self.host, self.port, compression=None, max_size=wire.MAX_FRAME,
                         process_request=self._health) as server:
            log.info("serving on %s:%d", self.host, self.port)
            await server.serve_forever()


def main() -> None:
    from openpi_mac.serving.policy import load_served_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="pi05_libero, pi05_droid, towel_fold, or module:ServeConfig")
    ap.add_argument("--checkpoint", required=True, help="MLX-converted or openpi PyTorch-format checkpoint")
    ap.add_argument("--adapter", help="unmerged LoRA checkpoint file or directory")
    ap.add_argument("--norm-stats", default=None, help="norm_stats.json, or a dir with <asset_id>/norm_stats.json")
    add_mlx_args(ap)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-timing", action="store_true", help="log policy timing for every request")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    factory = partial(load_served_policy, args.config, args.checkpoint, args.norm_stats, seed=args.seed,
                      options=args, adapter=args.adapter)
    server = PolicyServer(host=args.host, port=args.port, log_timing=args.log_timing, policy_factory=factory)
    try:
        asyncio.run(server.serve())
    finally:
        server.close()


if __name__ == "__main__":
    main()
