"""Measure the shipped fit command on a local LeRobot dataset. Run under the GPU lock."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

import harness
from openpi_mac.config import TOKENIZER_PATH
from openpi_mac.mlx_pi.train.data import LeRobotDataset, resolve_data_config


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("fit", nargs=argparse.REMAINDER, help="-- followed by scripts/train_mlx.py fit arguments")
    args = parser.parse_args()
    fit = args.fit[1:] if args.fit[:1] == ["--"] else args.fit
    if args.iters < 1 or args.warmup < 0:
        parser.error("require positive iterations and nonnegative warmup")
    count = args.warmup + args.iters
    cmd = [sys.executable, "-u", str(harness.RESULTS.parent / "scripts/train_mlx.py"), "fit", *fit,
           "--steps", str(count), "--log-shapes"]
    before = harness.system_snapshot()
    events = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("{"):
                events.append(json.loads(line))
        if status := proc.wait():
            raise SystemExit(status)
    after = harness.system_snapshot()
    header, = [r for r in events if "fit_args" in r]
    opts = header["fit_args"]
    updates = [r for r in events if "seconds" in r]
    if [r["step"] for r in updates] != list(range(1, count + 1)):
        raise ValueError("incomplete optimizer update records")
    root = Path(opts["dataset"]).expanduser()
    cfg = resolve_data_config(opts["config"])
    excluded = set(opts["validation_episode"])
    selected = set(opts["episode"]) - excluded if opts["episode"] is not None else None
    dataset = LeRobotDataset(root, cfg, tasks=opts["task"], episodes=selected, exclude=excluded)
    inputs = {ep.path for ep in dataset.episodes} | {p for p in (root / "meta").rglob("*") if p.is_file()}
    # Include external video files when this dataset stores its frames outside parquet.
    for ep in dataset.episodes:
        for key in dataset.image_columns:
            if dataset.info["features"][key]["dtype"] == "video":
                inputs.add(root / dataset.info["video_path"].format(video_key=key, **dataset._indices(ep.meta, f"videos/{key}")))
    timed = updates[args.warmup:]
    shapes = [s for r in timed for s in r["microbatches"]]
    elapsed = sum(r["seconds"] for r in timed)
    config_module = opts["config"].partition(":")[0] if ":" in opts["config"] else cfg.serve.inputs.__module__
    result = {
        "boundary": "batch preparation through synchronized AdamW update; excludes validation and checkpoint I/O",
        "dtype": header["dtype"], "steps": 1, "flow": "one sampled flow time per training example",
        "horizon": header["horizon"], "cams": sorted({s["cameras"] for s in shapes}),
        "prompt_tokens": sorted({n for s in shapes for n in s["prompt_tokens"]}),
        "input_seed": opts["seed"], "noise_seed": opts["seed"], "warmup": args.warmup, "iters": args.iters,
        "checkpoint": harness.checkpoint_id(Path(opts["base"])),
        "data_files_sha256": {str(p.relative_to(root)): digest(p) for p in sorted(inputs)},
        "norm_stats_sha256": digest(Path(header["norm_stats_file"])), "tokenizer_sha256": digest(TOKENIZER_PATH),
        "config_module_sha256": digest(Path(import_module(config_module).__file__)),
        "mean_seconds_per_update": elapsed / len(timed),
        "samples_per_second": sum(r["samples"] for r in timed) / elapsed,
        "peak_active_gib": max(r["mlx_peak_gib"] for r in updates),
        "events": events,
    }
    harness.record("mlx_lora_training", result, before, after, args.records)


if __name__ == "__main__":
    main()
