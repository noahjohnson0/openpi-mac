"""Asynchronous batch-one Core ML vision inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore

import numpy as np

from openpi_mac.ane.export import compile_model, weight_digest
from openpi_mac.mlx_pi.runtime import PendingVision


class AneVision:
    def __init__(self, path: str | Path, vision=None):
        from coremltools import ComputeUnit
        from coremltools.models import CompiledMLModel

        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{path}: export it with python -m openpi_mac.ane.export")
        if vision is not None:
            import coremltools as ct
            from mlx.utils import tree_flatten

            if path.suffix != ".mlpackage":
                raise ValueError("policy vision requires the source .mlpackage for checkpoint verification")
            spec = ct.utils.load_spec(str(path))
            recorded = spec.description.metadata.userDefined.get("openpi_vision_sha256")
            if recorded != weight_digest(tree_flatten(vision.parameters())):
                raise ValueError("vision weights differ or fingerprint is missing; export from this checkpoint")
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
