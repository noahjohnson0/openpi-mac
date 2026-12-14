"""Pseudoinverse guidance for Real-Time Chunking (arXiv:2506.07339v2)."""

import copy
import math

import mlx.core as mx
import mlx.nn as nn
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


class TransposedBackward(nn.Module):
    """A bias-free float projection whose input gradient multiplies by a stored transpose.

    Autodiff forms ct @ W, which MLX runs about half as fast as x @ W.T for the expert's short
    sequences on M5. Keeping both layouts makes the two directions the same kind of product.
    """

    def __init__(self, weight: mx.array, transposed: mx.array):
        super().__init__()

        @mx.custom_function
        def project(x):
            return x @ weight.T

        @project.vjp
        def project_vjp(primals, cotangent, output):
            return cotangent @ transposed.T

        self._project = project

    def __call__(self, x: mx.array) -> mx.array:
        return self._project(x)


def guided_expert(expert):
    """The action expert with both layouts of every bias-free float projection, for the guided sampler only.

    Returns the module and the arrays it adds to the model's own. Other projections, such as quantized ones, keep MLX's own gradient. The rest of the expert is shared.
    """
    from openpi_mac.mlx_pi.runtime import KNLinear  # noqa: PLC0415

    stack = copy.copy(expert)
    stack.layers = [copy.copy(layer) for layer in expert.layers]
    added = []
    for layer in stack.layers:
        for name in ("self_attn", "mlp"):
            block = copy.copy(getattr(layer, name))
            for key, projection in list(block.children().items()):
                if type(projection) is KNLinear:
                    transposed = projection.weight_kn
                    weight = mx.contiguous(transposed.T)
                    added.append(weight)
                elif type(projection) is nn.Linear and "bias" not in projection:
                    weight = projection.weight
                    transposed = mx.contiguous(weight.T)
                    added.append(transposed)
                else:
                    continue
                setattr(block, key, TransposedBackward(weight, transposed))
            setattr(layer, name, block)
    mx.eval(added)
    return stack, added
