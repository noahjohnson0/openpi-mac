"""Metal kernels for the inference precision policy."""

from __future__ import annotations

import functools

import mlx.core as mx


@functools.cache
def _rms_affine_kernel(residual: bool):
    residual_ops = """
        // Round the gate, product and residual at the same points as the separate ops.
        const T gate = T(previous[param + 2 * WIDTH + col]);
        const T gated = T(float(branch[offset + col]) * float(gate));
        value = T(float(value) + float(gated));
        state[offset + col] = value;
    """ if residual else ""
    return mx.fast.metal_kernel(
        name="pi_residual_rms_affine" if residual else "pi_rms_affine",
        input_names=["x", "affine", "eps"] + (["branch", "previous"] if residual else []),
        output_names=["out", "state"] if residual else ["out"],
        source="""
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const uint first = 4 * thread_position_in_threadgroup.x;
            const uint offset = row * WIDTH;
            const uint param = ADAPTIVE ? (row / TOKENS) * 3 * WIDTH : 0;
            float vals[4];
            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint col = first + i;
                T value = T(0.0f);
                if (col < WIDTH) {
                    value = x[offset + col];
                    """ + residual_ops + """
                }
                vals[i] = float(value);
                sum += vals[i] * vals[i];
            }
            sum = simd_sum(sum);
            threadgroup float partial[32];
            threadgroup float inv_rms;
            if (lane == 0) {
                partial[group] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0) {
                sum = simd_sum(lane < GROUPS ? partial[lane] : 0.0f);
                if (lane == 0) {
                    inv_rms = metal::precise::rsqrt(sum / float(WIDTH) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4 && first + i < WIDTH; ++i) {
                const uint col = first + i;
                const float normalized = vals[i] * inv_rms;
                const float scaled = normalized * (1.0f + affine[param + col]);
                out[offset + col] = T(ADAPTIVE ? scaled + affine[param + WIDTH + col] : scaled);
            }
        """,
    )


def _launch_rms_affine(
    x: mx.array, affine: mx.array, eps: float, *, adaptive: bool, residual_inputs: tuple[mx.array, ...] = ()
) -> list[mx.array]:
    width = x.shape[-1]
    if adaptive:
        shape = (x.shape[0], 3 * width)
        affine = mx.broadcast_to(affine, shape)
        if residual_inputs:
            branch, previous = residual_inputs
            if branch.shape != x.shape:
                raise ValueError("residual shape must match the activation")
            residual_inputs = (branch, mx.broadcast_to(previous, shape))
    groups = (width + 127) // 128
    threads = groups * 32
    residual = bool(residual_inputs)
    outputs = 2 if residual else 1
    return _rms_affine_kernel(residual)(
        inputs=[x, affine, mx.array(eps, dtype=mx.float32), *residual_inputs],
        template=[("T", x.dtype), ("WIDTH", width), ("TOKENS", x.shape[-2]),
                  ("GROUPS", groups), ("ADAPTIVE", adaptive)],
        grid=(threads * (x.size // width), 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape] * outputs,
        output_dtypes=[x.dtype] * outputs,
    )


def rms_affine(x: mx.array, affine: mx.array, eps: float, *, adaptive: bool) -> mx.array:
    """Compute RMS and its affine transform in float32 before rounding once."""
    return _launch_rms_affine(x, affine, eps, adaptive=adaptive)[0]


def residual_adarms(
    x: mx.array, branch: mx.array, previous: mx.array, affine: mx.array, eps: float
) -> tuple[mx.array, mx.array]:
    """Return the rounded gated residual and its normalization for the next sublayer."""
    normalized, state = _launch_rms_affine(x, affine, eps, adaptive=True, residual_inputs=(branch, previous))
    return state, normalized
