"""Copy the first N episodes of a towel export into a LeRobot v2.1 dataset openpi can load.

The openpi-mac exporter writes info, tasks and episodes metadata and plain Arrow columns. The
LeRobot revision pinned by openpi also requires per-episode statistics and Hugging Face feature
metadata in each parquet file (otherwise image cells load as raw dicts). This script rewrites
each parquet file with the same rows and columns plus that metadata, and computes the
statistics. Episode indices must start at 0. It prints source and rewritten file hashes.
Run with openpi's interpreter:

    .venv/bin/python prepare_towel.py --src SRC --dst "$HF_LEROBOT_HOME/local/towel" --episodes 2
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil

import datasets
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def stats(x: np.ndarray) -> dict:
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [len(x)]}


def image_stats(cells) -> dict:
    # LeRobot stores per-channel image stats in [0, 1] with shape (3, 1, 1).
    pixels = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")) for c in cells])
    flat = pixels.reshape(-1, 3).astype(np.float64) / 255.0
    shape = lambda v: [[[float(a)]] for a in v]  # noqa: E731
    return {"min": shape(flat.min(0)), "max": shape(flat.max(0)), "mean": shape(flat.mean(0)),
            "std": shape(flat.std(0)), "count": [len(pixels)]}


def hf_features(info: dict) -> datasets.Features:
    out = {}
    for key, feat in info["features"].items():
        if feat["dtype"] == "image":
            out[key] = datasets.Image()
        elif feat["shape"] == [1]:
            out[key] = datasets.Value(feat["dtype"])
        else:
            out[key] = datasets.Sequence(datasets.Value(feat["dtype"]), length=feat["shape"][0])
    return datasets.Features(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2, help="copy episodes 0..N-1")
    args = parser.parse_args()
    info = json.loads((args.src / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (args.src / "meta/episodes.jsonl").read_text().splitlines()][:args.episodes]
    if [e["episode_index"] for e in episodes] != list(range(args.episodes)):
        raise ValueError("expected contiguous episode indices starting at 0")
    if args.dst.exists():
        shutil.rmtree(args.dst)
    (args.dst / "meta").mkdir(parents=True)
    episode_stats, digests = [], {"source": {}, "rewritten": {}}
    features = hf_features(info)
    for ep in episodes:
        rel = info["data_path"].format(episode_chunk=ep["episode_index"] // info["chunks_size"],
                                       episode_index=ep["episode_index"])
        (args.dst / rel).parent.mkdir(parents=True, exist_ok=True)
        digests["source"][rel] = hashlib.sha256((args.src / rel).read_bytes()).hexdigest()
        table = pq.read_table(args.src / rel)
        datasets.Dataset(table).cast(features).to_parquet(str(args.dst / rel))
        digests["rewritten"][rel] = hashlib.sha256((args.dst / rel).read_bytes()).hexdigest()
        rewritten = pq.read_table(args.dst / rel).select(table.column_names).cast(table.schema)
        if not rewritten.equals(table):
            raise ValueError(f"{rel}: rewritten rows differ from the source")
        df = table.to_pandas()
        if len(df) != ep["length"]:
            raise ValueError(f"{rel}: {len(df)} rows, metadata says {ep['length']}")
        feats = {}
        for key, feat in info["features"].items():
            if feat["dtype"] == "image":
                feats[key] = image_stats(df[key])
            else:
                feats[key] = stats(np.stack(df[key].map(np.atleast_1d).to_numpy()).astype(np.float64))
        episode_stats.append({"episode_index": ep["episode_index"], "stats": feats})
    frames = sum(e["length"] for e in episodes)
    info.update(total_episodes=len(episodes), total_frames=frames, splits={"train": f"0:{len(episodes)}"})
    (args.dst / "meta/info.json").write_text(json.dumps(info, indent=1))
    (args.dst / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (args.dst / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episode_stats))
    shutil.copy2(args.src / "meta/tasks.jsonl", args.dst / "meta/tasks.jsonl")
    summary = {"episodes": len(episodes), "frames": frames, "data_files_sha256": digests}
    (args.dst / "meta/prepared_from.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
