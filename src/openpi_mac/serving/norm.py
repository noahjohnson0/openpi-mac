"""openpi normalization stats (assets/<asset_id>/norm_stats.json) and the two normalizers.

Formulas match openpi src/openpi/transforms.py Normalize / Unnormalize, including the 1e-6
terms and how dimensions beyond the stats are passed through. pi0.5 uses quantile
normalization (openpi: use_quantile_norm = model_type != PI0).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np


@dataclasses.dataclass(frozen=True)
class NormStats:
    mean: np.ndarray
    std: np.ndarray
    q01: np.ndarray | None = None
    q99: np.ndarray | None = None


def load_norm_stats(path: str | Path) -> dict[str, NormStats]:
    """Read openpi's norm_stats.json (a file, or a directory holding one)."""
    p = Path(path).expanduser()
    if p.is_dir():
        p = p / "norm_stats.json"
    raw = json.loads(p.read_text())["norm_stats"]
    out = {}
    for key, s in raw.items():
        arr = {k: (np.asarray(v, dtype=np.float32) if v is not None else None) for k, v in s.items()}
        out[key] = NormStats(arr["mean"], arr["std"], arr.get("q01"), arr.get("q99"))
    return out


def normalize(x: np.ndarray, s: NormStats, quantile: bool, *, eps: float = 1e-6) -> np.ndarray:  # noqa: FBT001
    d = x.shape[-1]
    if quantile:
        q01, q99 = s.q01[..., :d], s.q99[..., :d]
        return (x - q01) / (q99 - q01 + eps) * 2.0 - 1.0
    return (x - s.mean[..., :d]) / (s.std[..., :d] + eps)


def unnormalize(x: np.ndarray, s: NormStats, quantile: bool, *, eps: float = 1e-6) -> np.ndarray:  # noqa: FBT001
    if quantile:
        dim = s.q01.shape[-1]
        if dim < x.shape[-1]:
            head = (x[..., :dim] + 1.0) / 2.0 * (s.q99 - s.q01 + eps) + s.q01
            return np.concatenate([head, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (s.q99 - s.q01 + eps) + s.q01
    d = x.shape[-1]
    mean = np.pad(s.mean, (0, max(0, d - s.mean.shape[-1])), constant_values=0.0)[..., :d]
    std = np.pad(s.std, (0, max(0, d - s.std.shape[-1])), constant_values=1.0)[..., :d]
    return x * (std + eps) + mean


def load_lerobot_norm_stats(path: Path) -> dict[str, NormStats]:
    """Read the LeRobot π0.5 checkpoint's state and action processor statistics."""
    import mlx.core as mx  # noqa: PLC0415

    def read_processor(stage, registry_name):
        config = json.loads((path / f"policy_{stage}processor.json").read_text())
        step = next(s for s in config["steps"] if s["registry_name"] == registry_name)
        if step["config"]["norm_map"] != {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}:
            raise ValueError(f"unsupported normalization in LeRobot {stage}processor")
        return mx.load(str(path / step["state_file"]))

    def stats(tensors, key):
        return NormStats(mean=np.asarray(tensors[f"{key}.mean"]), std=np.asarray(tensors[f"{key}.std"]))

    pre = read_processor("pre", "normalizer_processor")
    post = read_processor("post", "unnormalizer_processor")
    return {"state": stats(pre, "observation.state"), "actions": stats(post, "action")}
