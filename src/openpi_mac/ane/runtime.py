"""Asynchronous batch-one Core ML vision inference."""

from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore

import numpy as np

from openpi_mac.ane.export import compile_model


@dataclass(frozen=True)
class PendingVision:
    """Vision work submitted for one observation, with its remaining GPU inputs."""

    encoder: AneVision
    result: Future[np.ndarray]
    gpu_pixels: np.ndarray
    camera_count: int


class AneVision:
    def __init__(self, path: str | Path):
        from coremltools import ComputeUnit
        from coremltools.models import CompiledMLModel

        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{path}: export it with python -m openpi_mac.ane.export")
        compiled = compile_model(path) if path.suffix == ".mlpackage" else path
        self._model = CompiledMLModel(str(compiled), compute_units=ComputeUnit.CPU_AND_NE)
        self._slots = BoundedSemaphore(2)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="siglip-ane")

    def close(self):
        self._worker.shutdown(wait=True, cancel_futures=True)

    def encode(self, pixels: np.ndarray) -> np.ndarray:
        """Encode NHWC float pixels in [-1, 1], returning camera-major vision tokens."""
        nchw = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float16)
        feats = [self._model.predict({"pixels": nchw[i : i + 1]})["feats"] for i in range(len(nchw))]
        return np.ascontiguousarray(np.concatenate(feats, axis=0).transpose(0, 2, 1))

    def submit(self, pixels: np.ndarray, ane_cameras: int | None) -> PendingVision:
        # The cameras are independent batch entries. Keep their original token order.
        n = len(pixels) if ane_cameras is None else min(ane_cameras, len(pixels))
        self._slots.acquire()
        try:
            future = self._worker.submit(self.encode, pixels[:n])
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return PendingVision(self, future, pixels[n:], len(pixels))
