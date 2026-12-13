// INT8 prefix projections with the arithmetic of MLX's `--prefill-quant metal-int8` kernels
// (openpi_mac/mlx_pi/prefill_quant.py, grouped_int8.py), so the engine reproduces that policy exactly:
//   pe_quantize_rows  per-row (or per-block) symmetric INT8 codes of SmoothQuant-scaled activations
//   pe_int8_matmul    codes x weight codes on the tensor units, rescaled, + optional bias / residual
//   pe_grouped_int8   the same with an independent scale pair per 4096-wide K block (down projection)
//   pe_int8_gate_up   both MLP input projections and bf16(gelu_approx(gate) * up) in one pass
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "common.h"
#include "activations.h"

#pragma clang fp contract(off)

using namespace metal;

constant bool smooth [[function_constant(500)]];
constant bool f32_input [[function_constant(501)]];
constant int int8_epilogue [[function_constant(502)]];

enum : int { I8_STORE = 0, I8_RESIDUAL = 1, I8_BIAS = 2 };

struct QuantizeDims {
  int K;        // values per scale row
  int padded;   // code columns per scale row (K rounded up to 128; equal to K for blocks)
  int groups;   // scale rows per smoothing vector (blocks per token row; 1 without blocks)
};

// One threadgroup per scale row. With `groups` > 1 a token row of groups * K values is cut into
// `groups` rows of K, and row r scales by inverse[(r % groups) * K + j], as MLX's
// x.astype(float32) * inverse followed by a reshape to [-1, K].
template <int THREADS>
[[kernel]] void pe_quantize_rows(const device bf16* x [[buffer(0)]], const device float* xf [[buffer(1)]],
                                 const device float* inverse [[buffer(2)]], device int8_t* codes [[buffer(3)]],
                                 device float* scales [[buffer(4)]], constant QuantizeDims& d [[buffer(5)]],
                                 uint3 tg [[threadgroup_position_in_grid]], uint3 tid3 [[thread_position_in_threadgroup]],
                                 uint subgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, t = tid3.x;
  const int K = d.K;
  const device float* inv = inverse + (int(row) % d.groups) * K;
  auto load = [&](uint j) {
    float value = f32_input ? xf[size_t(row) * K + j] : float(x[size_t(row) * K + j]);
    if (smooth) value *= inv[j];
    return value;
  };
  float amax = 0.0f;
  for (uint j = t; j < uint(K); j += THREADS) amax = max(amax, abs(load(j)));
  threadgroup float maxima[THREADS / 32];
  threadgroup float step;
  amax = simd_max(amax);
  if (lane == 0) maxima[subgroup] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (subgroup == 0) {
    amax = simd_max(lane < THREADS / 32 ? maxima[lane] : 0.0f);
    if (lane == 0) {
      step = amax > 0.0f ? amax / 127.0f : 1.0f;
      scales[row] = step;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float reciprocal = 1.0f / step;
  for (uint j = t; j < uint(d.padded); j += THREADS) {
    const float value = j < uint(K) ? load(j) : 0.0f;
    codes[size_t(row) * d.padded + j] = int8_t(clamp(rint(value * reciprocal), -127.0f, 127.0f));
  }
}

template [[host_name("pe_quantize_rows_256")]] [[kernel]] decltype(pe_quantize_rows<256>) pe_quantize_rows<256>;
template [[host_name("pe_quantize_rows_128")]] [[kernel]] decltype(pe_quantize_rows<128>) pe_quantize_rows<128>;

// The same quantization for up to three projections that read one input with their own smoothing
// (q, k, v or gate, up): one dispatch, identical results to separate pe_quantize_rows calls.
constant int quant_count [[function_constant(503)]];

template <int THREADS>
inline void quantize_row(const device bf16* xr, const device float* inv, device int8_t* codes, device float* scales,
                         uint row, int K, int padded, uint t, uint subgroup, uint lane,
                         threadgroup float* maxima, threadgroup float& step) {
  auto load = [&](uint j) { return float(xr[j]) * inv[j]; };
  float amax = 0.0f;
  for (uint j = t; j < uint(K); j += THREADS) amax = max(amax, abs(load(j)));
  amax = simd_max(amax);
  if (lane == 0) maxima[subgroup] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (subgroup == 0) {
    amax = simd_max(lane < THREADS / 32 ? maxima[lane] : 0.0f);
    if (lane == 0) {
      step = amax > 0.0f ? amax / 127.0f : 1.0f;
      scales[row] = step;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float reciprocal = 1.0f / step;
  for (uint j = t; j < uint(padded); j += THREADS) {
    const float value = j < uint(K) ? load(j) : 0.0f;
    codes[size_t(row) * padded + j] = int8_t(clamp(rint(value * reciprocal), -127.0f, 127.0f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

[[kernel]] void pe_quantize_rows_multi(
    const device bf16* x [[buffer(0)]], constant QuantizeDims& d [[buffer(1)]],
    const device float* inv0 [[buffer(2)]], device int8_t* codes0 [[buffer(3)]], device float* scales0 [[buffer(4)]],
    const device float* inv1 [[buffer(5)]], device int8_t* codes1 [[buffer(6)]], device float* scales1 [[buffer(7)]],
    const device float* inv2 [[buffer(8)]], device int8_t* codes2 [[buffer(9)]], device float* scales2 [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint3 tid3 [[thread_position_in_threadgroup]],
    uint subgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int THREADS = 256;
  threadgroup float maxima[THREADS / 32];
  threadgroup float step;
  const uint row = tg.x;
  const device bf16* xr = x + size_t(row) * d.K;
  quantize_row<THREADS>(xr, inv0, codes0, scales0, row, d.K, d.padded, tid3.x, subgroup, lane, maxima, step);
  if (quant_count > 1)
    quantize_row<THREADS>(xr, inv1, codes1, scales1, row, d.K, d.padded, tid3.x, subgroup, lane, maxima, step);
  if (quant_count > 2)
    quantize_row<THREADS>(xr, inv2, codes2, scales2, row, d.K, d.padded, tid3.x, subgroup, lane, maxima, step);
}

struct Int8Dims {
  int M, N, K;   // K is the padded width of both code matrices
  int ldy, ldc;  // output and residual row strides
};

// y[m, n] = bf16(float(sum_k x[m, k] w[n, k]) * (x_scale[m] * w_scale[n]) (+ bias[n])), then for
// I8_RESIDUAL y = bf16(y + c[m, n]). Tiles of TM x TN on GROUPS simdgroups, as MLX's kernel.
template <int TM, int TN, int GROUPS>
[[kernel, max_total_threads_per_threadgroup(GROUPS * 32)]] void pe_int8_matmul(
    const device int8_t* x [[buffer(0)]], const device int8_t* w [[buffer(1)]],
    const device float* x_scales [[buffer(2)]], const device float* w_scales [[buffer(3)]],
    const device bf16* bias [[buffer(4)]], device bf16* y [[buffer(5)]], const device bf16* c [[buffer(6)]],
    constant Int8Dims& d [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  using Shape = metal::dextents<int, 2>;
  const int first_row = int(tg.y) * TM;
  const int first_column = int(tg.x) * TN;
  auto matrix_x = metal::tensor<device int8_t, Shape, metal::tensor_inline>(
      const_cast<device int8_t*>(x), Shape(d.K, d.M), metal::array<int, 2>{1, d.K});
  auto matrix_w = metal::tensor<device int8_t, Shape, metal::tensor_inline>(
      const_cast<device int8_t*>(w), Shape(d.K, d.N), metal::array<int, 2>{1, d.K});
  auto a = matrix_x.slice(0, first_row);
  auto b = matrix_w.slice(0, first_column);
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, int(metal::dynamic_extent), false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, metal::execution_simdgroups<GROUPS>> gemm;
  auto sums = gemm.template get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
  gemm.run(a, b, sums);
  for (uint i = 0; i < sums.get_capacity(); ++i) {
    if (!sums.is_valid_element(i)) continue;
    auto index = sums.get_multidimensional_index(i);
    const int row = first_row + index[1];
    const int column = first_column + index[0];
    if (row < d.M && column < d.N) {
      float value = float(sums[i]) * (x_scales[row] * w_scales[column]);
      if (int8_epilogue == I8_BIAS) value += float(bias[column]);
      bf16 out = bf16(value);
      if (int8_epilogue == I8_RESIDUAL) out = bf16(float(out) + float(c[size_t(row) * d.ldc + column]));
      y[size_t(row) * d.ldy + column] = out;
    }
  }
}

template [[host_name("pe_int8_matmul_32_128_4")]] [[kernel]] decltype(pe_int8_matmul<32, 128, 4>)
    pe_int8_matmul<32, 128, 4>;

// Down projection: K split into BLOCK-wide groups, each with its own activation and weight scale; the
// group products accumulate in float32 in group order.
template <int BLOCK>
[[kernel, max_total_threads_per_threadgroup(64)]] void pe_grouped_int8(
    const device int8_t* a [[buffer(0)]], const device int8_t* w [[buffer(1)]],
    const device float* ascales [[buffer(2)]], const device float* wscales [[buffer(3)]],
    device bf16* y [[buffer(5)]], const device bf16* c [[buffer(6)]], constant Int8Dims& d [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  using Shape = metal::dextents<int, 2>;
  constexpr int TM = 32, TN = 64, SIMD = 2;
  const int M = d.M, N = d.N, K = d.K, G = K / BLOCK;
  const int row = int(tg.y) * TM;
  const int col = int(tg.x) * TN;
  constexpr auto desc = matmul2d_descriptor(TM, TN, int(metal::dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, metal::execution_simdgroups<SIMD>> op;
  using Tensor = metal::tensor<device int8_t, Shape, metal::tensor_inline>;
  auto product = op.template get_destination_cooperative_tensor<Tensor, Tensor, int>();
  float total[TM * TN / (SIMD * 32)] = {};
  for (int group = 0; group < G; ++group) {
    auto xg = Tensor(const_cast<device int8_t*>(a) + group * BLOCK, Shape(BLOCK, M), metal::array<int, 2>{1, K});
    auto wg = Tensor(const_cast<device int8_t*>(w) + group * BLOCK, Shape(BLOCK, N), metal::array<int, 2>{1, K});
    auto xs = xg.slice(0, row), ws = wg.slice(0, col);
    op.run(xs, ws, product);
    for (uint i = 0; i < product.get_capacity(); ++i) {
      if (!product.is_valid_element(i)) continue;
      auto index = product.get_multidimensional_index(i);
      int m = row + index[1], n = col + index[0];
      // MLX compiles `total += product * scale` with FP contraction: one fused multiply-add.
      if (m < M && n < N) total[i] = fma(float(product[i]), ascales[m * G + group] * wscales[n * G + group], total[i]);
    }
  }
  for (uint i = 0; i < product.get_capacity(); ++i) {
    if (!product.is_valid_element(i)) continue;
    auto index = product.get_multidimensional_index(i);
    int m = row + index[1], n = col + index[0];
    if (m < M && n < N) {
      bf16 out = bf16(total[i]);
      if (int8_epilogue == I8_RESIDUAL) out = bf16(float(out) + float(c[size_t(m) * d.ldc + n]));
      y[size_t(m) * d.ldy + n] = out;
    }
  }
}

template [[host_name("pe_grouped_int8_4096")]] [[kernel]] decltype(pe_grouped_int8<4096>) pe_grouped_int8<4096>;


// Gate and up projections of one MLP in one pass: out[m, n] = bf16(gelu_approx(g) * u) with
// g = bf16(gate codes . gate weights * scales) and u likewise, the values the separate MLX
// projections and its compiled GELU product produce.
template <int TM, int TN, int GROUPS>
[[kernel, max_total_threads_per_threadgroup(GROUPS * 32)]] void pe_int8_gate_up(
    const device int8_t* xg [[buffer(0)]], const device int8_t* xu [[buffer(1)]],
    const device int8_t* wg [[buffer(2)]], const device int8_t* wu [[buffer(3)]],
    const device float* xg_scales [[buffer(4)]], const device float* xu_scales [[buffer(5)]],
    const device float* wg_scales [[buffer(6)]], const device float* wu_scales [[buffer(8)]],
    device bf16* y [[buffer(9)]], constant Int8Dims& d [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  using Shape = metal::dextents<int, 2>;
  using Tensor = metal::tensor<device int8_t, Shape, metal::tensor_inline>;
  const int first_row = int(tg.y) * TM;
  const int first_column = int(tg.x) * TN;
  auto ag = Tensor(const_cast<device int8_t*>(xg), Shape(d.K, d.M), metal::array<int, 2>{1, d.K}).slice(0, first_row);
  auto au = Tensor(const_cast<device int8_t*>(xu), Shape(d.K, d.M), metal::array<int, 2>{1, d.K}).slice(0, first_row);
  auto bg = Tensor(const_cast<device int8_t*>(wg), Shape(d.K, d.N), metal::array<int, 2>{1, d.K}).slice(0, first_column);
  auto bu = Tensor(const_cast<device int8_t*>(wu), Shape(d.K, d.N), metal::array<int, 2>{1, d.K}).slice(0, first_column);
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, int(metal::dynamic_extent), false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, metal::execution_simdgroups<GROUPS>> gemm;
  auto gate = gemm.template get_destination_cooperative_tensor<decltype(ag), decltype(bg), int>();
  auto up = gemm.template get_destination_cooperative_tensor<decltype(au), decltype(bu), int>();
  gemm.run(ag, bg, gate);
  gemm.run(au, bu, up);
  for (uint i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    auto index = gate.get_multidimensional_index(i);
    const int row = first_row + index[1];
    const int column = first_column + index[0];
    if (row < d.M && column < d.N) {
      const bf16 g = bf16(float(gate[i]) * (xg_scales[row] * wg_scales[column]));
      const bf16 u = bf16(float(up[i]) * (xu_scales[row] * wu_scales[column]));
      y[size_t(row) * d.ldy + column] = bf16(gelu_mul_bf16(float(g), float(u)));
    }
  }
}

template [[host_name("pe_int8_gate_up_32_128_4")]] [[kernel]] decltype(pe_int8_gate_up<32, 128, 4>)
    pe_int8_gate_up<32, 128, 4>;
