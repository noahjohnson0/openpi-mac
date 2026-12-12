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


@functools.cache
def _thin_matmul_kernel():
    return mx.fast.metal_kernel(
        name="pi_thin_matmul",
        input_names=["x", "weight"],
        output_names=["out"],
        header="""
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        """,
        source="""
            using namespace mpp::tensor_ops;
            using Shape = metal::dextents<int, 2>;
            const int row = int(threadgroup_position_in_grid.y) * TM;
            const int column = int(threadgroup_position_in_grid.x) * TN;
            const int part = int(threadgroup_position_in_grid.z);
            const int offset = part * (K / PARTS);

            const auto left = metal::tensor<device T, Shape, metal::tensor_inline>(
                const_cast<device T*>(x) + offset, Shape(K / PARTS, M), metal::array<int, 2>{1, K});
            const auto right = metal::tensor<device T, Shape, metal::tensor_inline>(
                const_cast<device T*>(weight) + offset, Shape(K / PARTS, N), metal::array<int, 2>{1, K});
            auto a = left.slice(0, row);
            auto b = right.slice(0, column);
            constexpr auto descriptor = matmul2d_descriptor(
                TM, TN, int(metal::dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<descriptor, metal::execution_simdgroups<GROUPS>> op;
            auto tile = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
            op.run(a, b, tile);

            for (uint i = 0; i < tile.get_capacity(); ++i) {
                if (!tile.is_valid_element(i)) continue;
                auto index = tile.get_multidimensional_index(i);
                const int r = row + index[1], c = column + index[0];
                if (r < M && c < N) {
                    const int offset = (part * M + r) * N + c;
                    if constexpr (PARTS == 1) out[offset] = T(tile[i]);
                    else out[offset] = float(tile[i]);
                }
            }
        """,
    )


def thin_matmul(x: mx.array, weight: mx.array, *, parts: int | None = None) -> mx.array:
    """BF16 tensor-unit GEMM with independent K partitions and one output rounding."""
    n, k = weight.shape
    m = x.size // k
    if parts is None:
        parts = 4 if n < 4096 else 1
    if k % (parts * 64):
        return x @ weight.T
    tm = 16 if m <= 16 else 64
    tn, groups = 64, 2 if tm == 16 else 4
    out = _thin_matmul_kernel()(
        inputs=[x, weight],
        template=[("T", x.dtype), ("M", m), ("N", n), ("K", k), ("PARTS", parts),
                  ("TM", tm), ("TN", tn), ("GROUPS", groups)],
        grid=(-(-n // tn) * groups * 32, -(-m // tm), parts),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[(parts, m, n)], output_dtypes=[x.dtype if parts == 1 else mx.float32],
    )[0]
    if parts > 1:
        out = mx.sum(out, axis=0).astype(x.dtype)
    return out.reshape(*x.shape[:-1], n)
