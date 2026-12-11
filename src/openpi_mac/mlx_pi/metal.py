"""Metal kernels for the inference precision policy."""

from __future__ import annotations

import functools

import mlx.core as mx


@functools.cache
def _rms_affine_kernel():
    return mx.fast.metal_kernel(
        name="pi_rms_affine",
        input_names=["x", "affine", "eps"],
        output_names=["out"],
        source="""
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const uint first = 4 * thread_position_in_threadgroup.x;
            const uint offset = row * WIDTH;
            float vals[4];
            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint col = first + i;
                vals[i] = col < WIDTH ? float(x[offset + col]) : 0.0f;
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
            const uint param = ADAPTIVE ? (row / TOKENS) * 3 * WIDTH : 0;
            for (uint i = 0; i < 4 && first + i < WIDTH; ++i) {
                const uint col = first + i;
                const float normalized = vals[i] * inv_rms;
                const float scaled = normalized * (1.0f + affine[param + col]);
                out[offset + col] = T(ADAPTIVE ? scaled + affine[param + WIDTH + col] : scaled);
            }
        """,
    )


def rms_affine(x: mx.array, affine: mx.array, eps: float, *, adaptive: bool) -> mx.array:
    """Compute RMS and its affine transform in float32 before rounding once."""
    width = x.shape[-1]
    groups = (width + 127) // 128
    threads = groups * 32
    return _rms_affine_kernel()(
        inputs=[x, affine, mx.array(eps, dtype=mx.float32)],
        template=[("T", x.dtype), ("WIDTH", width), ("TOKENS", x.shape[-2]),
                  ("GROUPS", groups), ("ADAPTIVE", adaptive)],
        grid=(threads * (x.size // width), 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
