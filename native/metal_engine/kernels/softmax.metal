// Row softmax with MLX's arithmetic (mlx/backend/metal/kernels/softmax.h, softmax_single_row, MIT
// license, see vendor/mlx/LICENSE): bf16 in and out, float32 accumulation, 4 reads per thread, one
// threadgroup of ceil(axis / 128) simdgroups per row. Used for the MLX-exact prefix attention mode.
#include "common.h"

#pragma clang fp contract(off)

constant constexpr int N_READS = 4;

// out[row] = softmax(scale * in[row]); `scale` must be a power of two so that scaling the bf16 scores
// equals MLX's scaling of q before the score product.
[[kernel]] void pe_softmax_rows(const device bf16* in [[buffer(0)]], device bf16* out [[buffer(1)]],
                                constant int& axis_size [[buffer(2)]], constant float& scale [[buffer(3)]],
                                uint3 tg [[threadgroup_position_in_grid]], uint3 lid3 [[thread_position_in_threadgroup]],
                                uint simd_lane_id [[thread_index_in_simdgroup]],
                                uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  const int lid = int(lid3.x);
  const uint gid = tg.x;
  constexpr int SIMD_SIZE = 32;
  constexpr float NEG_INF = -metal::numeric_limits<float>::infinity();
  constexpr float FINITE_MIN = -metal::numeric_limits<float>::max();
  threadgroup float local_max[SIMD_SIZE];
  threadgroup float local_normalizer[SIMD_SIZE];
  float ld[N_READS];
  in += gid * size_t(axis_size) + lid * N_READS;
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) ld[i] = float(in[i]) * scale;
  } else {
    for (int i = 0; i < N_READS; i++) ld[i] = ((lid * N_READS + i) < axis_size) ? float(in[i]) * scale : NEG_INF;
  }
  if (simd_group_id == 0) {
    local_max[simd_lane_id] = NEG_INF;
    local_normalizer[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float maxval = FINITE_MIN;
  for (int i = 0; i < N_READS; i++) maxval = (maxval < ld[i]) ? ld[i] : maxval;
  maxval = simd_max(maxval);
  if (simd_lane_id == 0) local_max[simd_group_id] = maxval;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    maxval = simd_max(local_max[simd_lane_id]);
    if (simd_lane_id == 0) local_max[0] = maxval;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maxval = local_max[0];
  float normalizer = 0;
  for (int i = 0; i < N_READS; i++) {
    float exp_x = fast::exp(ld[i] - maxval);
    ld[i] = exp_x;
    normalizer += exp_x;
  }
  normalizer = simd_sum(normalizer);
  if (simd_lane_id == 0) local_normalizer[simd_group_id] = normalizer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    normalizer = simd_sum(local_normalizer[simd_lane_id]);
    if (simd_lane_id == 0) local_normalizer[0] = normalizer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  normalizer = 1 / local_normalizer[0];
  out += gid * size_t(axis_size) + lid * N_READS;
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) out[i] = bf16(ld[i] * normalizer);
  } else {
    for (int i = 0; i < N_READS; i++)
      if ((lid * N_READS + i) < axis_size) out[i] = bf16(ld[i] * normalizer);
  }
}
