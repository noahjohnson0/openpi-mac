"""Write a LeRobot v2.1 towel dataset from frame-aligned, 10 Hz episode NPZ files."""

import argparse
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from openpi_mac.serving.towel import CAMERAS, TASK


def png(frame):
    with io.BytesIO() as buf:
        Image.fromarray(frame).save(buf, format="PNG")
        return {"bytes": buf.getvalue(), "path": None}


def export(episodes, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if not episodes:
        raise ValueError("at least one episode is required")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "dataset"
        meta = root / "meta"
        meta.mkdir(parents=True)
        path = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        total = 0
        with (meta / "episodes.jsonl").open("w") as index:
            for ep, file in enumerate(episodes):
                with np.load(file, allow_pickle=False) as data:
                    state, action = (np.asarray(data[k], dtype=np.float32) for k in ("state", "action"))
                    n = len(state)
                    if not n or state.shape != (n, 14) or action.shape != state.shape:
                        raise ValueError(f"{file}: expected state and action with shape (frames, 14)")
                    if not np.isfinite(state).all() or not np.isfinite(action).all():
                        raise ValueError(f"{file}: nonfinite state or action")
                    columns = {"observation.state": pa.array(list(state)), "action": pa.array(list(action)),
                               "timestamp": np.arange(n, dtype=np.float32) / 10, "frame_index": np.arange(n),
                               "episode_index": np.full(n, ep), "index": np.arange(total, total + n),
                               "task_index": np.zeros(n, dtype=np.int64)}
                    for key in CAMERAS:
                        images = data[key]
                        if images.dtype != np.uint8 or images.shape != (n, 224, 224, 3):
                            raise ValueError(f"{file}: expected {key} as uint8 (frames, 224, 224, 3)")
                        columns[f"observation.images.{key}"] = pa.array(
                            [png(frame) for frame in images], type=pa.struct({"bytes": pa.binary(), "path": pa.string()}))
                    destination = root / path.format(episode_chunk=ep // 1000, episode_index=ep)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.table(columns), destination)
                print(json.dumps({"episode_index": ep, "tasks": [TASK], "length": n}), file=index)
                total += n
        features = {f"observation.images.{k}": {"dtype": "image", "shape": [224, 224, 3],
                                                "names": ["height", "width", "channel"]} for k in CAMERAS}
        for k in ("observation.state", "action"):
            features[k] = {"dtype": "float32", "shape": [14], "names": None}
        for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            features[k] = {"dtype": "float32" if k == "timestamp" else "int64", "shape": [1], "names": None}
        info = {"codebase_version": "v2.1", "robot_type": "bimanual", "fps": 10, "chunks_size": 1000,
                "data_path": path, "features": features, "total_episodes": len(episodes), "total_frames": total,
                "total_chunks": (len(episodes) + 999) // 1000, "total_tasks": 1, "total_videos": 0,
                "splits": {"train": f"0:{len(episodes)}"}}
        (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": TASK}) + "\n")
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("episodes", type=Path, nargs="+", help="one NPZ per episode, in episode-index order")
    args = parser.parse_args()
    export(args.episodes, args.out)
