"""Local LeRobot parquet, image and video loading for pi0.5."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
import io
import json
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from PIL import Image, ImageEnhance

from openpi_mac.mlx_pi.model import Prefix
from openpi_mac.mlx_pi.runtime import resize_with_pad
from openpi_mac.serving import towel
from openpi_mac.serving.norm import normalize
from openpi_mac.serving.policy import CONFIGS, ServeConfig, _prompt, droid_state, libero_state
from openpi_mac.tokenizer import PaligemmaTokenizer


@dataclass(frozen=True)
class DataConfig:
    serve: ServeConfig
    repack: dict[str, str]  # observation key -> LeRobot feature name
    action_key: str = "actions"
    vector_state: Callable | None = None  # same state extraction as serve.inputs, without loading images
    action_transform: Callable | None = None  # (state, action_chunk) -> training actions


DATA_CONFIGS = {
    "towel_fold": DataConfig(CONFIGS["towel_fold"], {
        **{k: f"observation.images.{k}" for k in towel.CAMERAS}, "state": "observation.state",
    }, action_key="action", vector_state=towel.state, action_transform=towel.to_delta),
    "pi05_libero": DataConfig(CONFIGS["pi05_libero"], {
        "observation/image": "image", "observation/wrist_image": "wrist_image", "observation/state": "state",
    }, vector_state=libero_state),
    "pi05_droid": DataConfig(CONFIGS["pi05_droid"], {
        "observation/exterior_image_1_left": "exterior_image_1_left",
        "observation/wrist_image_left": "wrist_image_left",
        "observation/joint_position": "joint_position",
        "observation/gripper_position": "gripper_position",
    }, vector_state=droid_state),
}


def resolve_data_config(name: str) -> DataConfig:
    if ":" not in name:
        return DATA_CONFIGS[name]
    module, attr = name.split(":", 1)
    cfg = getattr(import_module(module), attr)
    if not isinstance(cfg, DataConfig):
        raise TypeError(f"{name} must identify a DataConfig")
    return cfg


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class Episode:
    path: Path
    offset: int
    length: int
    meta: dict


class LeRobotDataset:
    """LeRobot 2.x episode files and 3.x shared shards. Action chunks clamp to the episode end."""

    def __init__(self, root, cfg, *, tasks=(), episodes=None, exclude=(), cache_gib=1.0):
        import pyarrow.parquet as pq

        self.root, self.cfg = Path(root).expanduser(), cfg
        meta = self.root / "meta"
        self.info = json.loads((meta / "info.json").read_text())
        version = self.info["codebase_version"]
        self.v3 = version.startswith("v3.")
        if not self.v3 and not version.startswith("v2."):
            raise ValueError(f"unsupported LeRobot version {version}")
        if self.v3:
            files = sorted((meta / "episodes").rglob("*.parquet"))
            metadata = [ep for path in files for ep in pq.read_table(path).to_pylist()]
            task_rows = pq.read_table(meta / "tasks.parquet").to_pylist()
        else:
            metadata = read_jsonl(meta / "episodes.jsonl")
            task_rows = read_jsonl(meta / "tasks.jsonl")
        self.tasks = {row["task_index"]: row["task"] for row in task_rows}
        self.episodes = []
        for ep in sorted(metadata, key=lambda row: row["episode_index"]):
            index = ep["episode_index"]
            if index in exclude or (episodes is not None and index not in episodes):
                continue
            if tasks and not set(ep["tasks"]).intersection(tasks):
                continue
            path = self.root / self.info["data_path"].format(**self._indices(ep, "data"))
            if path.is_file():
                offset = ep["dataset_from_index"] if self.v3 else 0
                self.episodes.append(Episode(path, offset, ep["length"], ep))
        if not self.episodes:
            raise FileNotFoundError(f"no matching episode parquet files under {self.root}")
        if episodes is not None:
            missing = set(episodes) - {ep.meta["episode_index"] for ep in self.episodes}
            if missing:
                raise FileNotFoundError(f"requested episodes are absent or filtered out: {sorted(missing)}")
        self.ends = np.cumsum([ep.length for ep in self.episodes])
        features = self.info["features"]
        self.image_keys = {k for k, f in features.items() if f["dtype"] in ("image", "video")}
        self.vector_columns = sorted({cfg.action_key, "task_index"} | (set(cfg.repack.values()) - self.image_keys))
        self.image_columns = sorted(set(cfg.repack.values()) & self.image_keys)
        self.cache = OrderedDict()
        self.cache_size = 0
        self.cache_limit = int(cache_gib * 1024**3)

    def _indices(self, ep, prefix):
        if self.v3:
            return {name: ep[f"{prefix}/{name}"] for name in ("chunk_index", "file_index")}
        index = ep["episode_index"]
        return {"episode_index": index, "episode_chunk": index // self.info["chunks_size"]}

    def __len__(self):
        return int(self.ends[-1])

    def _table(self, path, columns):
        import pyarrow.parquet as pq

        key = (path, tuple(columns))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        table = pq.read_table(path, columns=columns)
        if table.nbytes <= self.cache_limit:
            while self.cache_size + table.nbytes > self.cache_limit:
                _, old = self.cache.popitem(last=False)
                self.cache_size -= old.nbytes
            self.cache[key] = table
            self.cache_size += table.nbytes
        return table

    def _video_frame(self, key, ep, timestamp):
        import av

        prefix = f"videos/{key}"
        path = self.root / self.info["video_path"].format(video_key=key, **self._indices(ep.meta, prefix))
        if self.v3:
            timestamp += ep.meta[f"{prefix}/from_timestamp"]
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            container.seek(max(0, int(timestamp / stream.time_base)), stream=stream)
            previous = None
            for frame in container.decode(stream):
                if frame.time >= timestamp:
                    if previous is not None and timestamp - previous.time < frame.time - timestamp:
                        frame = previous
                    previous = frame
                    break
                previous = frame
            fps = self.info["features"][key].get("fps", self.info["fps"])
            if previous is not None and abs(previous.time - timestamp) <= 0.5 / fps + 1e-5:
                return previous.to_ndarray(format="rgb24")
        raise ValueError(f"could not decode {path} at {timestamp:.3f}s")

    def _image(self, key, ep, index):
        if self.info["features"][key]["dtype"] == "video":
            timestamp = self._table(ep.path, ["timestamp"])[0][index].as_py()
            return self._video_frame(key, ep, timestamp)
        cell = self._table(ep.path, self.parquet_images)[key][index].as_py()
        if not isinstance(cell, dict):
            array = np.asarray(cell)
            return array.astype(np.uint8) if np.issubdtype(array.dtype, np.integer) else array
        if cell.get("bytes") is not None:
            source = io.BytesIO(cell["bytes"])
        else:
            source = self.root / cell["path"]
            if not source.is_file():
                source = ep.path.parent / cell["path"]
        with Image.open(source) as image:
            return np.asarray(image.convert("RGB"))

    @property
    def parquet_images(self):
        return [k for k in self.image_columns if self.info["features"][k]["dtype"] == "image"]

    def __getitem__(self, index):
        return self.sample(index)

    def sample(self, index, *, images=True):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[i]
        frame = index - (int(self.ends[i - 1]) if i else 0)
        table = self._table(ep.path, self.vector_columns)
        if self.v3:
            # Each data shard's row order is indexed globally. A shard can start mid-dataset.
            base_index = self._table(ep.path, ["index"])[0][0].as_py()
            offset = ep.offset - base_index
        else:
            offset = 0
        row = offset + frame
        data = {}
        for dst, src in self.cfg.repack.items():
            if src not in self.image_keys:
                data[dst] = table[src][row].as_py()
            elif images or self.cfg.vector_state is None:
                data[dst] = self._image(src, ep, row)
        action = table[self.cfg.action_key]
        count = min(self.cfg.serve.action_horizon, ep.length - frame)
        actions = np.asarray(action.slice(row, count).to_pylist(), dtype=np.float32)
        actions = np.pad(actions, ((0, self.cfg.serve.action_horizon - count), (0, 0)), mode="edge")
        if images or self.cfg.vector_state is None:
            cameras, state = self.cfg.serve.inputs(data)
        else:
            cameras, state = {}, self.cfg.vector_state(data)
        state = np.asarray(state, dtype=np.float32)
        if self.cfg.action_transform is not None:
            actions = np.asarray(self.cfg.action_transform(state, actions), dtype=np.float32)
        prompt = _prompt(data, self.tasks[table["task_index"][row].as_py()])
        return cameras, state, actions, prompt


def sample_batches(length, batch_size, rng, *, shuffle=True):
    """Yield full batches for each epoch; drop partial batches as openpi does."""
    if batch_size < 1 or length < batch_size:
        raise ValueError(f"batch size {batch_size} must be between 1 and dataset size {length}")
    indices = rng.permutation(length) if shuffle else np.arange(length)
    for start in range(0, length - batch_size + 1, batch_size):
        yield indices[start:start + batch_size]


def _augment(image, key, rng):
    image = Image.fromarray(image)
    w, h = image.size
    if "wrist" not in key:
        cw, ch = int(w * 0.95), int(h * 0.95)
        x, y = rng.integers(w - cw + 1), rng.integers(h - ch + 1)
        image = image.crop((x, y, x + cw, y + ch)).resize((w, h), Image.Resampling.BILINEAR)
        image = image.rotate(rng.uniform(-5, 5), resample=Image.Resampling.BILINEAR)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.7, 1.3))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.6, 1.4))
    return np.asarray(ImageEnhance.Color(image).enhance(rng.uniform(0.5, 1.5)))


def prefetch(iterable):
    """Prepare at most one CPU microbatch ahead, with one owner for the dataset and RNG."""
    source = iter(iterable)
    end = object()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, source, end)
        while (batch := pending.result()) is not end:
            pending = pool.submit(next, source, end)
            yield batch


class BatchTransform:
    def __init__(self, cfg, model_cfg, stats, *, augment=True, tokenizer=None, token_bucket=1):
        self.cfg, self.model_cfg, self.stats, self.augment = cfg, model_cfg, stats, augment
        if token_bucket < 1:
            raise ValueError("token_bucket must be positive")
        self.token_bucket = token_bucket
        self.tokenizer = tokenizer or PaligemmaTokenizer(model_cfg.max_token_len)

    def _pad(self, array):
        pad = self.model_cfg.action_dim - array.shape[-1]
        if pad < 0:
            raise ValueError(f"dimension {array.shape[-1]} exceeds model action dimension {self.model_cfg.action_dim}")
        return np.pad(array.astype(np.float32, copy=False), [(0, 0)] * (array.ndim - 1) + [(0, pad)])

    def __call__(self, samples, rng):
        return self.to_mlx(self.prepare(samples, rng))

    @staticmethod
    def to_mlx(batch):
        pixels, valid, tokens, masks, states, actions = batch
        prefix = Prefix(list(map(mx.array, pixels)), list(map(mx.array, valid)),
                        mx.array(tokens, dtype=mx.int32), mx.array(masks))
        return prefix, mx.array(states), mx.array(actions)

    def prepare(self, samples, rng):
        images, states, actions, prompts = zip(*samples, strict=True)
        quantile = self.cfg.use_quantile_norm
        states = normalize(np.stack(states), self.stats["state"], quantile)
        actions = normalize(np.stack(actions), self.stats["actions"], quantile)
        tokens, masks = zip(*(self.tokenizer.tokenize(p, s if self.cfg.discrete_state_input else None)
                              for p, s in zip(prompts, states, strict=True)), strict=True)
        token_count = max(int(m.sum()) for m in masks)
        token_count = min(len(tokens[0]), -(-token_count // self.token_bucket) * self.token_bucket)
        keys = set().union(*(im.keys() for im in images))
        if keys - set(self.model_cfg.image_keys):
            raise ValueError(f"unknown camera slots {keys - set(self.model_cfg.image_keys)}")
        pixels, valid = [], []
        size = self.model_cfg.vision.image_size
        for key in self.model_cfg.image_keys:
            if not any(im.get(key) is not None for im in images):
                continue
            camera, present = [], []
            for row in images:
                image = row.get(key)
                present.append(image is not None)
                if image is None:
                    image = np.zeros((size, size, 3), dtype=np.uint8)
                else:
                    image = resize_with_pad(image, size)
                    if self.augment:
                        image = _augment(image, key, rng)
                camera.append(image)
            pixels.append(np.stack(camera).astype(np.float32) / 127.5 - 1)
            valid.append(np.array(present))
        return (pixels, valid, np.stack(tokens)[:, :token_count], np.stack(masks)[:, :token_count],
                self._pad(states), self._pad(actions))
