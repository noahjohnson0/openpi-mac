"""Online mean, variance and quantiles as in openpi's compute_norm_stats.py."""

import dataclasses
import json
from pathlib import Path

import numpy as np

from openpi_mac.mlx_pi.train.data import sample_batches
from openpi_mac.serving.norm import NormStats


class RunningStats:
    """Port of openpi/src/openpi/shared/normalize.py (Apache-2.0)."""

    bins = 5_000

    def __init__(self):
        self.count = 0

    def update(self, values):
        a = values.reshape(-1, values.shape[-1])
        lo, hi = a.min(axis=0), a.max(axis=0)
        mean, square = a.mean(axis=0), (a**2).mean(axis=0)
        n = len(a)
        if self.count == 0:
            self.mean, self.mean_square = mean, square
            self.lo, self.hi = lo, hi
            self.edges = [np.linspace(x - 1e-10, y + 1e-10, self.bins + 1) for x, y in zip(lo, hi, strict=True)]
            self.hist = [np.zeros(self.bins) for _ in lo]
        else:
            weight = n / (self.count + n)
            self.mean += (mean - self.mean) * weight
            self.mean_square += (square - self.mean_square) * weight
            if np.any(lo < self.lo) or np.any(hi > self.hi):
                self.lo, self.hi = np.minimum(lo, self.lo), np.maximum(hi, self.hi)
                edges = [np.linspace(x, y, self.bins + 1) for x, y in zip(self.lo, self.hi, strict=True)]
                self.hist = [np.histogram(old[:-1], bins=new, weights=hist)[0]
                             for old, new, hist in zip(self.edges, edges, self.hist, strict=True)]
                self.edges = edges
        self.count += n
        for i, edge in enumerate(self.edges):
            self.hist[i] += np.histogram(a[:, i], bins=edge)[0]

    def result(self):
        if self.count < 2:
            raise ValueError("cannot compute statistics for fewer than two vectors")
        std = np.sqrt(np.maximum(0, self.mean_square - self.mean**2))
        quantiles = [np.asarray([edge[np.searchsorted(hist.cumsum(), q * self.count)]
                                 for edge, hist in zip(self.edges, self.hist, strict=True)])
                     for q in (0.01, 0.99)]
        return NormStats(self.mean, std, *quantiles)


def compute_stats(dataset, batch_size, *, max_frames=None, seed=0):
    state, action = RunningStats(), RunningStats()
    subset = max_frames is not None and max_frames < len(dataset)
    for i, indices in enumerate(sample_batches(len(dataset), batch_size, np.random.default_rng(seed), shuffle=subset)):
        if subset and (i + 1) * batch_size > max_frames:
            break
        rows = [dataset.sample(k, images=False) for k in indices]
        state.update(np.stack([row[1] for row in rows]))
        action.update(np.stack([row[2] for row in rows]))
    return {"state": state.result(), "actions": action.result()}


def save_stats(path, stats):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {key: {name: val.tolist() if val is not None else None
                  for name, val in dataclasses.asdict(value).items()} for key, value in stats.items()}
    path.write_text(json.dumps({"norm_stats": data}, indent=2) + "\n")
