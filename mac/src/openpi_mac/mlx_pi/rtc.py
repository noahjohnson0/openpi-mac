"""Pseudoinverse guidance for Real-Time Chunking (arXiv:2506.07339v2)."""

import math

import mlx.core as mx
import numpy as np

DEFAULT_GUIDANCE_WEIGHT = 5.0  # Appendix A.5


def prefix_weights(horizon: int, overlap: int, delay: int) -> np.ndarray:
    """Exponential overlap mask from Eq. (5), with H-s supplied as overlap."""
    frozen = min(delay, overlap)
    weights = np.zeros(horizon, dtype=np.float32)
    weights[:frozen] = 1
    c = np.arange(overlap - frozen, 0, -1, dtype=np.float32) / (overlap - frozen + 1)
    weights[frozen:overlap] = c * np.expm1(c) / math.expm1(1)
    return weights


def guidance_scale(t: float, beta: float) -> float:
    """Clipped multiplier from Eqs. (2) and (4), with openpi time t = 1 - tau."""
    return min(beta, (t * t + (1 - t) ** 2) / (t * (1 - t))) if 0 < t < 1 else beta


def guided_velocity(velocity, x, t, target, weights, scale):
    """Eqs. (2), (3) and (4) and Alg. 1 with openpi's reversed flow direction.

    The endpoint estimate is x - t*v. The VJP of its negative weighted squared
    error gives J.T @ (weights * (target - endpoint)) in one expert forward and
    backward pass. The cached prefix, state and time modulations are constants
    captured by velocity. The correction is subtracted from openpi's velocity.
    """

    def objective(a):
        v = velocity(a)
        error = target - (a - t * v)
        return -0.5 * mx.sum(weights * mx.square(error)), mx.stop_gradient(v)

    cotangents = [mx.array(1.0, dtype=x.dtype), mx.zeros_like(x)]
    (_, v), (correction,) = mx.vjp(objective, [x], cotangents)
    return v - scale * correction
