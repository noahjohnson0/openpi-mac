"""Verify the towel RTC wire path with a generated adapter and synthetic observation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

import harness
from libero_eval import MAC
from libero_eval import _wait_server
import mlx.core as mx
import numpy as np
from openpi_mac.config import DATA_HOME
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.mlx_pi.config import GEMMA_300M
from openpi_mac.sample import fixed_inputs
from openpi_mac.serving import wire
from openpi_mac.serving.norm import load_norm_stats
from openpi_mac.serving.norm import normalize
from websockets.sync.client import connect

TARGET = "expert.layers.0.self_attn.q_proj"


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def synthesize(directory):
    rng = np.random.default_rng(0)
    adapter = directory / "adapter.safetensors"
    cfg = GEMMA_300M
    rank = 32
    tensors = {}
    for i in range(cfg.depth):
        for group, proj, ashape, bshape in (
            ("self_attn", "q_proj", (cfg.num_heads, cfg.width, rank), (cfg.num_heads, rank, cfg.head_dim)),
            ("self_attn", "k_proj", (cfg.num_kv_heads, cfg.width, rank), (cfg.num_kv_heads, rank, cfg.head_dim)),
            ("self_attn", "v_proj", (cfg.num_kv_heads, cfg.width, rank), (cfg.num_kv_heads, rank, cfg.head_dim)),
            ("self_attn", "o_proj", (cfg.num_heads, cfg.head_dim, rank), (cfg.num_heads, rank, cfg.width)),
            ("mlp", "gate_proj", (cfg.width, rank), (rank, cfg.mlp_dim)),
            ("mlp", "up_proj", (cfg.width, rank), (rank, cfg.mlp_dim)),
            ("mlp", "down_proj", (cfg.mlp_dim, rank), (rank, cfg.width)),
        ):
            name = f"expert.layers.{i}.{group}.{proj}"
            for side, shape in (("a", ashape), ("b", bshape)):
                tensor = rng.uniform(-0.06, 0.06, size=shape).astype(np.float32) if name == TARGET else np.zeros(
                    shape, dtype=np.float32)
                tensors[f"{name}.lora_{side}"] = mx.array(tensor)
    mx.save_safetensors(str(adapter), tensors, metadata={
        "format": "openpi_mac.lora.v1", "training_config": "towel_fold",
        "action_horizon": "20", "max_token_len": "200", "discrete_state_input": "true",
        "variants": json.dumps({"vlm": None, "expert": "gemma_300m_lora"}),
    })
    stats = directory / "norm_stats.json"
    norm = {"mean": [0] * 14, "std": [1] * 14, "q01": [-1] * 14, "q99": [1] * 14}
    stats.write_text(json.dumps({"norm_stats": {"state": norm, "actions": norm}}))
    images, _, _ = fixed_inputs(seed=0, cams=3)
    observation = {
        "high": images["base_0_rgb"], "left_wrist": images["left_wrist_0_rgb"],
        "right_wrist": images["right_wrist_0_rgb"],
        "state": np.linspace(-0.1, 0.1, 14, dtype=np.float32),
    }
    return adapter, stats, observation


def verify(checkpoint, options):
    with TemporaryDirectory(prefix="towel-rtc-") as work, socket.socket() as listener:
        directory = Path(work)
        adapter, norm, obs = synthesize(directory)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.close()
        log = directory / "server.log"
        args = [sys.executable, "-m", "openpi_mac.serving.server", "--config", "towel_fold", "--checkpoint",
                str(checkpoint), "--adapter", str(adapter),
                "--seed", "0", "--port", str(port), *options]
        with log.open("w") as out:
            server = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, cwd=MAC)
            try:
                _wait_server(port, server, log, timeout=120)
                with connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None) as ws:
                    metadata = wire.unpackb(ws.recv(timeout=10))
                    ws.send(wire.packb(obs))
                    plain = wire.unpackb(ws.recv(timeout=120))["actions"]
                    prior = plain[5:]
                    updated = {**obs, "state": obs["state"] + np.float32(0.05),
                               "rtc": {"previous_actions": prior, "delay": 3}}
                    ws.send(wire.packb(updated))
                    guided = wire.unpackb(ws.recv(timeout=120))["actions"]
            except Exception:
                print(log.read_text(), file=sys.stderr)
                raise
            finally:
                server.terminate()
                server.wait(timeout=30)
        np.testing.assert_array_equal(guided[:3], prior[:3])
        assert metadata["config"] == "towel_fold" and metadata["rtc"] and metadata["control_hz"] == 10
        assert plain.shape == guided.shape == (20, 14) and np.isfinite([plain, guided]).all()
        return {"server_metadata": metadata, "options": options,
                "adapter": {"format": "openpi_mac.lora.v1", "nonzero_target": TARGET, "rank": 32, "seed": 0,
                            "sha256": file_hash(adapter)}, "norm_sha256": file_hash(norm),
                "prompt_tokens": prompt_tokens(obs["state"], updated["state"], norm),
                "state": obs["state"].tolist(), "updated_state": updated["state"].tolist(),
                "delay_steps": 3, "slice_start": 5, "plain": plain.tolist(), "guided": guided.tolist(),
                "committed_prefix_exact": True}


def prompt_tokens(state, updated_state, norm_path):
    from openpi_mac.tokenizer import PaligemmaTokenizer

    tokenizer = PaligemmaTokenizer(200)
    stats = load_norm_stats(norm_path)["state"]
    return {
        "plain": int(tokenizer.tokenize("fold the towel in four", normalize(state, stats, True))[1].sum()),
        "guided": int(tokenizer.tokenize("fold the towel in four", normalize(updated_state, stats, True))[1].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DATA_HOME / "pi05_base_mlx_bf16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metal-int8", action="store_true", help="verify the native Metal INT8 Gemma prefill path")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser()
    weights = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    env = harness.environment()
    env.pop("host_note", None)
    env["checkpoint_sha256"] = file_hash(weights)
    env["tokenizer_sha256"] = file_hash(TOKENIZER_PATH)
    env["mlx_enable_tf32"] = os.environ.get("MLX_ENABLE_TF32")
    if args.metal_int8:
        from openpi_mac.mlx_pi.prefill_quant import has_tensor_units

        if not has_tensor_units():
            parser.error("--metal-int8 requires an active Metal GPU with tensor units")
    settings = ((["--tuned", "--prefill-quant", "metal-int8"],) if args.metal_int8
                else (["--tuned"], ["--tuned", "--quant", "expert:8"]))
    with args.out.open("x") as output:
        for options in settings:
            before = {k: v for k, v in harness.system_snapshot().items() if k != "top"}
            result = verify(checkpoint, options)
            after = {k: v for k, v in harness.system_snapshot().items() if k != "top"}
            print(json.dumps({"kind": "towel_wire", "env": env, "measurement_status": "functional_validation",
                              "input_shape": {"cameras": 3, "image_hw": [224, 224], "state_dim": 14},
                              "system_before": before, "system_after": after, **result}, separators=(",", ":")),
                  file=output, flush=True)


if __name__ == "__main__":
    main()
