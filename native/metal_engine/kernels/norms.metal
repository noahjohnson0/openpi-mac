// Normalization kernels. Each reproduces the arithmetic of the MLX operation it replaces.
#include "common.h"

constant int WIDTH [[function_constant(400)]];
constant int GROUPS [[function_constant(401)]];
constant bool ADAPTIVE [[function_constant(402)]];
constant bool RESIDUAL [[function_constant(403)]];
constant bool OUT_F32 [[function_constant(404)]];

// Gemma RMSNorm and π0.5 adaptive RMSNorm (src/openpi_mac/mlx_pi/metal.py, rms_affine/residual_adarms).
// One row per threadgroup of GROUPS simdgroups, four columns per thread.
//   RESIDUAL: value = x + bf16(branch * bf16(gate)), with gate = previous[2W + col]; state = value.
//   out = bf16(rms(value) * (1 + affine[col]) [+ affine[W + col] if ADAPTIVE]).
//   OUT_F32: also out_f32 = float(out) (the cast before a float32 projection).
[[kernel]] void pe_rms_affine(const device bf16* x [[buffer(0)]], const device float* affine [[buffer(1)]],
                              constant float& eps [[buffer(2)]], const device bf16* branch [[buffer(3)]],
                              const device float* previous [[buffer(4)]], device bf16* out [[buffer(5)]],
                              device bf16* state [[buffer(6)]],
                              device float* out_f32 [[buffer(7), function_constant(OUT_F32)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],
                              uint tpos [[thread_position_in_threadgroup]]) {
  const uint first = 4 * tpos;
  const uint offset = row * WIDTH;
  float vals[4];
  float sum = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    const uint col = first + i;
    bf16 value = bf16(0.0f);
    if (col < uint(WIDTH)) {
      value = x[offset + col];
      if (RESIDUAL) {
        const bf16 gate = bf16(previous[2 * WIDTH + col]);
        const bf16 gated = bf16(float(branch[offset + col]) * float(gate));
        value = bf16(float(value) + float(gated));
        state[offset + col] = value;
      }
    }
    vals[i] = float(value);
    sum += vals[i] * vals[i];
  }
  sum = simd_sum(sum);
  threadgroup float partial[32];
  threadgroup float inv_rms;
  if (lane == 0) partial[group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    sum = simd_sum(lane < uint(GROUPS) ? partial[lane] : 0.0f);
    if (lane == 0) inv_rms = metal::precise::rsqrt(sum / float(WIDTH) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < 4 && first + i < uint(WIDTH); ++i) {
    const uint col = first + i;
    const float normalized = vals[i] * inv_rms;
    const float scaled = normalized * (1.0f + affine[col]);
    const bf16 result = bf16(ADAPTIVE ? scaled + affine[WIDTH + col] : scaled);
    out[offset + col] = result;
    if (OUT_F32) out_f32[offset + col] = float(result);
  }
}

constant bool VECTOR_IO [[function_constant(405)]];  // rows are a multiple of 8 wide

// mx.fast.layer_norm (MLX layer_norm_single_row, 8 reads per thread) with bf16 weight and bias.
[[kernel]] void pe_layer_norm(const device bf16* x [[buffer(0)]], const device bf16* w [[buffer(1)]],
                              const device bf16* b [[buffer(2)]], device bf16* out [[buffer(3)]],
                              constant float& eps [[buffer(4)]], constant uint& axis_size [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                              uint simd_lane_id [[thread_index_in_simdgroup]],
                              uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr int N_READS = 8;
  float thread_x[N_READS] = {0};
  threadgroup float local_buffer[32];
  if (simd_group_id == 0) local_buffer[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  x += gid * size_t(axis_size) + lid * N_READS;
  w += lid * N_READS;
  b += lid * N_READS;
  out += gid * size_t(axis_size) + lid * N_READS;
  const bool safe = lid * N_READS + N_READS <= axis_size;
  const int n = max(int(axis_size) - int(lid * N_READS), 0);
  if (VECTOR_IO) {
    if (n > 0) {
      const float4 lo = float4(*(const device bfloat4*)x), hi = float4(*(const device bfloat4*)(x + 4));
      for (int i = 0; i < 4; i++) {
        thread_x[i] = lo[i];
        thread_x[i + 4] = hi[i];
      }
    }
  } else {
    for (int i = 0; i < (safe ? N_READS : n); i++) thread_x[i] = x[i];
  }

  auto threadgroup_sum = [&](thread float& v) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) local_buffer[simd_group_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = local_buffer[simd_lane_id];
    v = simd_sum(v);
  };
  float mean = 0;
  for (int i = 0; i < N_READS; i++) mean += thread_x[i];
  threadgroup_sum(mean);
  mean /= axis_size;
  float normalizer = 0;
  if (!safe) {
    for (int i = n; i < N_READS; i++) thread_x[i] = mean;
  }
  for (int i = 0; i < N_READS; i++) {
    thread_x[i] -= mean;
    normalizer += thread_x[i] * thread_x[i];
  }
  threadgroup_sum(normalizer);
  normalizer = metal::precise::rsqrt(normalizer / axis_size + eps);
  if (VECTOR_IO) {
    if (n > 0) {
      for (int part = 0; part < N_READS; part += 4) {
        bfloat4 v;
        for (int i = 0; i < 4; i++) v[i] = bf16(thread_x[part + i] * normalizer);
        // One expression, as in the scalar loop below, so both contract to the same fused multiply-add.
        *(device bfloat4*)(out + part) = *(const device bfloat4*)(w + part) * v + *(const device bfloat4*)(b + part);
      }
    }
    return;
  }
  for (int i = 0; i < (safe ? N_READS : n); i++) {
    thread_x[i] *= normalizer;
    out[i] = w[i] * bf16(thread_x[i]) + b[i];
  }
}
