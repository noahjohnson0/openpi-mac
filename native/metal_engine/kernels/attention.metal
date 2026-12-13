// Attention: MLX's NAX attention kernels (vendored, MIT) instantiated for the engine's shapes, and a split
// reduction (same arithmetic as MLX's sdpa_split_reduce) that writes rows in the engine's layout.
#include "common.h"

// The numeric limits MLX's attention kernels use (from MLX utils.h).
template <typename U>
struct Limits;
template <>
struct Limits<float> {
  static constexpr constant float max = metal::numeric_limits<float>::infinity();
  static constexpr constant float min = -metal::numeric_limits<float>::infinity();
  static constexpr constant float finite_max = metal::numeric_limits<float>::max();
  static constexpr constant float finite_min = -metal::numeric_limits<float>::max();
};

#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

// Full attention, head dim 96 (SigLIP heads of 72 padded to 96) and 256 (Gemma prefix, split over D).
template [[host_name("pe_attention_nax_64_32_96_96_4_1")]] [[kernel]] decltype(attention_nax<bf16, 64, 32, 96, 96, 4, 1, bf16, float>)
    attention_nax<bf16, 64, 32, 96, 96, 4, 1, bf16, float>;
template [[host_name("pe_attention_nax_dsplit_64_32_256_4_2")]] [[kernel]] decltype(attention_nax_dsplit<bf16, 64, 32, 256, 4, 2, bf16, float>)
    attention_nax_dsplit<bf16, 64, 32, 256, 4, 2, bf16, float>;
// Other prefix tilings (BQ, BK, WM, WN), selectable in ops.attention.
#define PE_DSPLIT(BQ, BK, WM, WN)                                                                              \
  template [[host_name("pe_attention_nax_dsplit_" #BQ "_" #BK "_256_" #WM "_" #WN)]] [[kernel]]              \
  decltype(attention_nax_dsplit<bf16, BQ, BK, 256, WM, WN, bf16, float>)                                    \
      attention_nax_dsplit<bf16, BQ, BK, 256, WM, WN, bf16, float>;
PE_DSPLIT(16, 32, 1, 2)
PE_DSPLIT(32, 32, 2, 2)
PE_DSPLIT(32, 64, 2, 2)
PE_DSPLIT(64, 64, 4, 2)
PE_DSPLIT(32, 32, 2, 4)
PE_DSPLIT(64, 32, 4, 4)
// Few-query attention split over key blocks (action expert: horizon x heads query rows, one KV head).
template [[host_name("pe_attention_split_nax_32_256_2")]] [[kernel]] decltype(attention_split_nax<bf16, 32, 256, 2, float>)
    attention_split_nax<bf16, 32, 256, 2, float>;

// out[row] = sum_b exp(max_b - max) * partial_b / sum_b exp(max_b - max) * sum_b, for row = head * qL + q.
// The output goes to out + q * out_row_stride + head * D (tokens-major, heads contiguous).
template <int D>
[[kernel]] void pe_split_reduce(const device float* partials [[buffer(0)]], const device float* sums [[buffer(1)]],
                                const device float* maxs [[buffer(2)]], device bf16* out [[buffer(3)]],
                                constant int& blocks [[buffer(4)]], constant int& out_row_stride [[buffer(5)]],
                                uint3 tid [[threadgroup_position_in_grid]], uint3 tpg [[threadgroups_per_grid]],
                                uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int elem_per_thread = D / BN;
  const int q_seq_idx = tid.x, head_idx = tid.y;
  const int64_t row = int64_t(head_idx) * tpg.x + q_seq_idx;
  partials += row * blocks * D + simd_lid * elem_per_thread;
  sums += row * blocks;
  maxs += row * blocks;
  out += int64_t(q_seq_idx) * out_row_stride + head_idx * D + simd_lid * elem_per_thread;

  float max_score = -FLT_MAX;
  for (int b = simd_lid; b < blocks; b += BN) max_score = max(max_score, maxs[b]);
  max_score = simd_max(max_score);
  float sum_exp_score = 0;
  for (int b = simd_lid; b < blocks; b += BN) sum_exp_score += fast::exp(maxs[b] - max_score) * sums[b];
  sum_exp_score = simd_sum(sum_exp_score);
  float o[elem_per_thread] = {0};
  for (int b = 0; b < blocks; b++) {
    float factor = fast::exp(maxs[b] - max_score);
    for (int i = 0; i < elem_per_thread; i++) o[i] += factor * partials[i];
    partials += D;
  }
  float scale = sum_exp_score == 0 ? 0 : 1 / sum_exp_score;
  for (int i = 0; i < elem_per_thread; i++) out[i] = bf16(o[i] * scale);
}

template [[host_name("pe_split_reduce_256")]] [[kernel]] decltype(pe_split_reduce<256>) pe_split_reduce<256>;
