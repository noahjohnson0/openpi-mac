"""Camera image preprocessing shared by the MLX runtime and the Metal engine (NumPy and Pillow only)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def resize_with_pad(img: np.ndarray, size: int = 224) -> np.ndarray:
    """openpi image_tools.resize_with_pad: keep aspect, bilinear, center-pad with black. uint8 HWC."""
    if img.ndim != 3 or img.shape[-1] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("expected a nonempty HWC RGB image")
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    ratio = max(w / size, h / size)
    rh, rw = max(1, int(h / ratio)), max(1, int(w / ratio))
    small = np.asarray(Image.fromarray(img).resize((rw, rh), Image.BILINEAR))
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = small
    return out


def to_model_pixels(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return resize_with_pad(img).astype(np.float32) / 127.5 - 1.0


def lerobot_pixels(img: np.ndarray, size: int = 224) -> np.ndarray:
    """LeRobot π0.5 float bilinear resize, with align_corners=False and no antialiasing."""
    if img.ndim != 3 or img.shape[-1] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("expected a nonempty HWC RGB image")
    h, w = img.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = max(1, int(h / ratio)), max(1, int(w / ratio))

    def coordinates(source, dest):
        points = ((np.arange(dest, dtype=np.float32) + 0.5) * (source / dest) - 0.5).clip(0, source - 1)
        left = points.astype(np.intp)
        return left, np.minimum(left + 1, source - 1), points - left.astype(np.float32)

    pixels = img.astype(np.float32) / 255.0
    i, j, weight = coordinates(w, rw)
    horizontal = pixels[:, i] * (1 - weight[:, None]) + pixels[:, j] * weight[:, None]
    i, j, weight = coordinates(h, rh)
    resized = horizontal[i] * (1 - weight[:, None, None]) + horizontal[j] * weight[:, None, None]
    out = np.full((size, size, 3), -1, dtype=np.float32)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = resized * 2.0 - 1.0
    return out
