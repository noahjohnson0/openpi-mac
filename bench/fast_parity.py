"""Compare the fast preset with the timed revision at raw and websocket boundaries."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from websockets.sync.client import connect

import harness
from openpi_mac.config import DATA_HOME, TOKENIZER_PATH
from openpi_mac.sample import PROMPT, fixed_inputs
from openpi_mac.serving import wire

ROOT = Path(__file__).resolve().parents[1]
EXPLICIT = ("--tuned", "--expert-attention", "split-kv", "--prefill-quant", "metal-int8",
            "--steps", "1", "--image-keep-ratio", "0.75", "--expert-linear", "omlx-affine8")
CAMERAS, HORIZON, FIXTURES, SERVER_SEED = 2, 10, 16, 0


def inputs():
    for seed in range(FIXTURES):
        yield fixed_inputs(seed=seed, cams=CAMERAS, action_horizon=HORIZON)


def save_raw():
    # Each worker imports the policy implementation from its own source tree.
    from openpi_mac import inference_options as inference
    from openpi_mac.mlx_pi.convert import load_pretrained

    parser = argparse.ArgumentParser()
    inference.add_mlx_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    args = inference.parse_mlx_args(parser) if "--fast" in sys.argv else parser.parse_args()
    model = load_pretrained(args.checkpoint, dtype=args.dtype, action_horizon=HORIZON)
    with closing(inference.policy_from_options(model, args, discrete_state_input=False)) as policy:
        actions = [policy(images, PROMPT, state, noise) for images, state, noise in inputs()]
    np.save(args.actions, np.stack(actions))


def raw_actions(common, env, directory, name):
    output = directory / f"{name}.npy"
    subprocess.run([sys.executable, "-c", "from fast_parity import save_raw; save_raw()",
                    *common, "--actions", str(output)], check=True, env=env)
    return np.load(output)


def websocket_actions(common, env, directory, name, norm_stats):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "openpi_mac.serving.server", "--config", "pi05_libero", *common,
               "--norm-stats", str(norm_stats), "--port", str(port), "--seed", str(SERVER_SEED)]
    log_path = directory / f"{name}.log"
    with log_path.open("wb") as log, subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as server:
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    client = connect(f"ws://127.0.0.1:{port}", compression=None, open_timeout=2)
                except ConnectionRefusedError:
                    time.sleep(0.25)
                else:
                    break
            else:
                raise RuntimeError(log_path.read_text())
            with client:
                if wire.unpackb(client.recv(timeout=10))["num_steps"] != 1:
                    raise RuntimeError("expected a one-step policy")
                actions = []
                for images, state, _ in inputs():
                    obs = {"observation/image": images["base_0_rgb"], "observation/wrist_image": images["left_wrist_0_rgb"],
                           "observation/state": state, "prompt": PROMPT}
                    client.send(wire.packb(obs))
                    response = client.recv(timeout=120)
                    if isinstance(response, str):
                        raise RuntimeError(log_path.read_text())
                    actions.append(wire.unpackb(response)["actions"])
                return np.stack(actions)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()


def compare(reference, candidate, channels):
    if reference.shape != (FIXTURES, HORIZON, channels) or candidate.shape != reference.shape:
        raise ValueError("unexpected action shape")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("nonfinite actions")
    delta = candidate.astype(np.float64) - reference
    return {
        "shape": list(candidate.shape), "reference_dtype": str(reference.dtype), "candidate_dtype": str(candidate.dtype),
        "bitwise_equal": reference.dtype == candidate.dtype and reference.tobytes() == candidate.tobytes(),
        "reference_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate.tobytes()).hexdigest(),
        "max_abs": float(np.max(np.abs(delta))),
        "relative_rms": float(np.linalg.norm(delta) / np.linalg.norm(reference.astype(np.float64))),
        "fixture_max_abs": np.max(np.abs(delta), axis=(1, 2)).tolist(),
    }


def main():
    from openpi_mac.serving.policy import find_norm_stats
    from openpi_mac.tokenizer import PaligemmaTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="f6f1ae8")
    parser.add_argument("--checkpoint", type=Path, default=DATA_HOME / "pi05_libero_mlx_bf16")
    parser.add_argument("--norm-stats", type=Path, default=DATA_HOME / "pi05_libero_jax/assets")
    parser.add_argument("--prefill-calibration", type=Path, required=True)
    parser.add_argument("--omlx-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def revision(root, ref):
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", f"{ref}^{{commit}}"], text=True).strip()

    reference = revision(ROOT, args.reference)
    om_source = args.omlx_source.resolve()
    os.environ["OPENPI_MAC_OMLX_REVISION"] = revision(om_source, "HEAD")
    stats = find_norm_stats(args.norm_stats, "physical-intelligence/libero")
    before = harness.system_snapshot()
    env = harness.environment()
    if env["git_dirty"] is not False:
        parser.error("record parity from a clean source checkout")
    metadata = {
        "name": "fast_preset_parity", "env": env, "reference_commit": reference, "system_before": before,
        "config": "pi05_libero", "checkpoint": harness.checkpoint_id(args.checkpoint),
        "norm_stats": harness.checkpoint_id(stats), "prefill_calibration": harness.checkpoint_id(args.prefill_calibration),
        "tokenizer": harness.checkpoint_id(TOKENIZER_PATH),
        "candidate_flags": ["--fast"], "reference_flags": EXPLICIT,
        "cams": CAMERAS, "horizon": HORIZON, "image_shape": [224, 224, 3], "dtype": "bfloat16",
        "discrete_state_input": False, "steps": 1, "input_seeds": list(range(FIXTURES)),
        "prompt_tokens": int(PaligemmaTokenizer(200).tokenize(PROMPT)[1].sum()),
    }

    scratch = ROOT / ".scratch"
    scratch.mkdir(exist_ok=True)
    common = ["--checkpoint", str(args.checkpoint), "--prefill-calibration", str(args.prefill_calibration)]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        directory = Path(tmp)
        archive = subprocess.check_output(["git", "archive", reference, "src"], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-"], cwd=directory, input=archive, check=True)
        raw, ws = {}, {}
        for name, source, flags in (("reference", directory / "src", EXPLICIT), ("candidate", ROOT / "src", ("--fast",))):
            child_env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (source, om_source, ROOT / "bench")))}
            raw[name] = raw_actions([*common, *flags], child_env, directory, name)
            ws[name] = websocket_actions([*common, *flags], child_env, directory, name, stats)
    after = harness.system_snapshot()
    rows = (
        {**metadata, "system_after": after, "boundary": "CPU observation and explicit noise to raw CPU actions",
         "noise_seed": "input seed", "actions": compare(raw["reference"], raw["candidate"], 32)},
        {**metadata, "system_after": after, "boundary": "WebSocket observation to denormalized action response",
         "server_seed": SERVER_SEED, "actions": compare(ws["reference"], ws["candidate"], 7)},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(harness.redact(json.dumps(row, allow_nan=False)) + "\n" for row in rows))
    for row in rows:
        print(row["boundary"], json.dumps(row["actions"]))


if __name__ == "__main__":
    main()
