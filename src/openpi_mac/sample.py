"""Fixed synthetic observation shared by benchmarks and parity dumps."""

import numpy as np

PROMPT = "balance on one leg and hop to the red marker"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def fixed_inputs(seed: int = 0, action_horizon: int = 50, action_dim: int = 32, cams: int = 3, state_dim: int = 8):
    """Smooth synthetic images (pure noise is out of distribution), uniform state, Gaussian noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:224, 0:224] / 223.0
    images = {}
    for i, k in enumerate(CAMERAS):
        f = rng.uniform(1, 4, 3)
        img = np.stack([0.5 + 0.5 * np.sin(2 * np.pi * (f[c] * xx + (c + i) * yy)) for c in range(3)], -1)
        if i < cams:
            images[k] = (img * 255).astype(np.uint8)
    state = rng.uniform(-1, 1, state_dim).astype(np.float32)
    noise = rng.standard_normal((1, action_horizon, action_dim)).astype(np.float32)
    return images, state, noise
