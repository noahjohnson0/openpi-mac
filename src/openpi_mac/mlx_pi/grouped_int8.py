"""INT8 GEMM with independent input-channel blocks and an FP32 reduction."""

from __future__ import annotations

import functools

import mlx.core as mx


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="pi_grouped_down",
        input_names=["a", "w", "ascales", "wscales"],
        output_names=["y"],
        header="""
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        """,
        source="""
            using namespace mpp::tensor_ops;
            using Shape = metal::dextents<int, 2>;
            constexpr int TM = 32, TN = 64, SIMD = 2, G = K / BLOCK;
            const int row = int(threadgroup_position_in_grid.y) * TM;
            const int col = int(threadgroup_position_in_grid.x) * TN;
            constexpr auto desc = matmul2d_descriptor(TM, TN, int(metal::dynamic_extent), false, true, false,
                                                      matmul2d_descriptor::mode::multiply);
            matmul2d<desc, metal::execution_simdgroups<SIMD>> op;
            using Tensor = metal::tensor<device int8_t, Shape, metal::tensor_inline>;
            auto product = op.template get_destination_cooperative_tensor<Tensor, Tensor, int>();
            float total[TM * TN / (SIMD * 32)] = {};
            for (int group = 0; group < G; ++group) {
                auto xg = Tensor(const_cast<device int8_t*>(a) + group * BLOCK, Shape(BLOCK, M), array<int, 2>{1, K});
                auto wg = Tensor(const_cast<device int8_t*>(w) + group * BLOCK, Shape(BLOCK, N), array<int, 2>{1, K});
                auto xs = xg.slice(0, row), ws = wg.slice(0, col);
                op.run(xs, ws, product);
                for (uint i = 0; i < product.get_capacity(); ++i) {
                    if (!product.is_valid_element(i)) continue;
                    auto index = product.get_multidimensional_index(i);
                    int m = row + index[1], n = col + index[0];
                    if (m < M && n < N) {
                        total[i] += float(product[i]) * (ascales[m * G + group] * wscales[n * G + group]);
                    }
                }
            }
            for (uint i = 0; i < product.get_capacity(); ++i) {
                if (!product.is_valid_element(i)) continue;
                auto index = product.get_multidimensional_index(i);
                int m = row + index[1], n = col + index[0];
                if (m < M && n < N) y[m * N + n] = T(total[i]);
            }
        """,
    )


def grouped_int8_matmul(
    codes: mx.array, weight: mx.array, row_scales: mx.array, weight_scales: mx.array,
    block_size: int, dtype: mx.Dtype,
) -> mx.array:
    """Multiply signed INT8 operands and apply one pair of scales per K block."""
    rows, width = codes.shape
    columns = weight.shape[0]
    (result,) = _kernel()(
        inputs=[codes, weight, row_scales, weight_scales],
        template=[("T", dtype), ("M", rows), ("N", columns), ("K", width), ("BLOCK", block_size)],
        grid=(-(-columns // 64) * 64, -(-rows // 32), 1),
        threadgroup=(64, 1, 1), output_shapes=[(rows, columns)], output_dtypes=[dtype],
    )
    return result
