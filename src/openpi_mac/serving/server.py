"""Serve a pi0.5 policy from a Mac over openpi's websocket protocol.

Same protocol as openpi's scripts/serve_policy.py (src/openpi/serving/websocket_policy_server.py):
the server sends a metadata dict on connect, then answers each msgpack-numpy observation with
an action dict carrying `policy_timing` and `server_timing`. Any openpi client works unchanged,
e.g. examples/libero/main.py or a DROID / ALOHA robot runner.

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
import traceback

from openpi_mac.serving import wire

log = logging.getLogger("openpi_mac.serve")


class PolicyServer:
    def __init__(self, policy, host: str = "0.0.0.0", port: int = 8000, log_timing: bool = False):
        self.policy, self.host, self.port, self.log_timing = policy, host, port, log_timing

    async def _handler(self, ws):
        import websockets

        log.info("connection from %s", ws.remote_address)
        packer = wire.Packer()
        await ws.send(packer.pack(self.policy.metadata))
        prev_total = None
        while True:
            try:
                start = time.monotonic()
                obs = wire.unpackb(await ws.recv())
                t = time.monotonic()
                action = self.policy.infer(obs)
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
                await ws.send(traceback.format_exc())
                await ws.close(code=1011, reason="Internal server error. Traceback included in previous frame.")
                raise

    @staticmethod
    def _health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async def serve(self) -> None:
        from websockets.asyncio.server import serve

        async with serve(self._handler, self.host, self.port, compression=None, max_size=None,
                         process_request=self._health) as server:
            log.info("serving on %s:%d", self.host, self.port)
            await server.serve_forever()


def main() -> None:
    from openpi_mac.serving.policy import CONFIGS
    from openpi_mac.serving.policy import load_served_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--checkpoint", required=True, help="MLX-converted dir (openpi_mac.mlx_pi.convert output)")
    ap.add_argument("--norm-stats", default=None, help="norm_stats.json, or a dir with <asset_id>/norm_stats.json")
    ap.add_argument("--steps", type=int, default=10, help="flow-matching steps (openpi default 10)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quant", default=None, help="scope:bits, e.g. expert:8")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-timing", action="store_true", help="log policy timing for every request")
    from openpi_mac.mlx_pi.prefill_quant import add_prefill_quant_args

    add_prefill_quant_args(ap)
    ap.add_argument("--tuned", action="store_true", help="use the tuned MLX benchmark settings")
    ap.add_argument("--expert-attention", choices=["plain", "packed", "split-kv"])
    ap.add_argument("--expert-tensor-matmul", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    policy = load_served_policy(args.config, args.checkpoint, args.norm_stats, num_steps=args.steps,
                                dtype=args.dtype, seed=args.seed, quant=args.quant, prefill_quant=args.prefill_quant,
                                prefill_calibration=args.prefill_calibration, smooth_alpha=args.smooth_alpha,
                                tuned=args.tuned, expert_attention=args.expert_attention,
                                expert_tensor_matmul=args.expert_tensor_matmul)
    asyncio.run(PolicyServer(policy, args.host, args.port, args.log_timing).serve())


if __name__ == "__main__":
    main()
