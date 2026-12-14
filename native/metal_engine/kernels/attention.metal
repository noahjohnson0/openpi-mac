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

// Second phase of the two-phase few-query attention. The first phase (gemm_thin with EPI_FLOAT) writes the
// float32 scores S = Q K^T [rows, ldS]; here each threadgroup computes 16 rows by 16 * TD output dims of
// softmax(scale * S) V. Its KS simdgroups take interleaved 32-key blocks with the running maximum of the
// vendored split kernel, and the first one merges them in threadgroup memory, so no partial result is stored.
struct AttnValuesParams {
  int rows, keys, dims, ld_scores;
  float scale;
};

template <int TD, int KS>
[[kernel, max_total_threads_per_threadgroup(32 * KS)]] void pe_attention_values(
    const device float* S [[buffer(0)]], const device bf16* V [[buffer(1)]], device bf16* O [[buffer(2)]],
    constant AttnValuesParams& p [[buffer(3)]], uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short kU = 16, BK = 32, TK = BK / kU;
  using otile_t = NAXTile<float, 1, TD>;
  using stile_t = NAXTile<float, 1, TK>;
  constexpr short kRowsPT = otile_t::kRowsPerThread;
  const short sn = otile_t::NAXFrag_t::get_coord().x;
  const int row0 = int(tid.y) * kU, d0 = int(tid.x) * TD * kU;
  S += size_t(row0) * p.ld_scores;
  V += d0;
  O += size_t(row0) * p.dims + d0;

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score{Limits<float>::finite_min};
  metal::vec<float, kRowsPT> sum_score{0};
  const float scale2 = p.scale * 1.44269504089f;

  for (int k0 = int(group) * BK; k0 < p.keys; k0 += KS * BK) {
    const int left = p.keys - k0;
    stile_t Stile;
    Stile.load(S + k0, p.ld_scores);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& fg = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
          const auto at = ii * stile_t::kFragThrCols + jj;
          fg[at] = ik * kU + sn + jj < left ? fg[at] * scale2 : Limits<float>::finite_min;
        }
      }
    }
    metal::vec<float, kRowsPT> new_max = max_score, factor;
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
      sum_score[i] *= factor[i];
    }
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<bf16, 1, 2> Vtile;
        const device bf16* v = V + size_t(k0 + ik * kU) * p.dims + id * kU;
        if (left < BK) {
          Vtile.load_rows(v, p.dims, left - ik * kU);
        } else {
          Vtile.load(v, p.dims);
        }
        otile_t::NAXFrag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik),
                                metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
      }
    }
  }
  if (KS > 1) {
    constexpr short kElems = otile_t::kElemsPerTile;
    threadgroup float part_o[(KS > 1 ? KS - 1 : 1) * kElems * 32];
    threadgroup float part_s[(KS > 1 ? KS - 1 : 1) * 2 * kRowsPT * 32];
    if (group > 0) {
      threadgroup float* po = part_o + (group - 1) * kElems * 32 + lane;
      threadgroup float* ps = part_s + (group - 1) * 2 * kRowsPT * 32 + lane;
      for (short i = 0; i < kElems; ++i) po[i * 32] = Otile.elems()[i];
      for (short i = 0; i < kRowsPT; ++i) {
        ps[2 * i * 32] = max_score[i];
        ps[(2 * i + 1) * 32] = sum_score[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group > 0) return;
    const metal::vec<float, kRowsPT> first_max = max_score;
    for (short g = 0; g < KS - 1; ++g) {
      for (short i = 0; i < kRowsPT; ++i) max_score[i] = max(max_score[i], part_s[(g * 2 * kRowsPT + 2 * i) * 32 + lane]);
    }
    metal::vec<float, kRowsPT> factor;
    for (short i = 0; i < kRowsPT; ++i) factor[i] = fast::exp2(first_max[i] - max_score[i]);
    Otile.template row_bin_op<MulOp>(factor);
    sum_score *= factor;
    for (short g = 0; g < KS - 1; ++g) {
      const threadgroup float* ps = part_s + g * 2 * kRowsPT * 32 + lane;
      otile_t other;
      for (short i = 0; i < kElems; ++i) other.elems()[i] = part_o[(g * kElems + i) * 32 + lane];
      for (short i = 0; i < kRowsPT; ++i) {
        factor[i] = fast::exp2(ps[2 * i * 32] - max_score[i]);
        sum_score[i] += factor[i] * ps[(2 * i + 1) * 32];
      }
      other.template row_bin_op<MulOp>(factor);
      for (short i = 0; i < kElems; ++i) Otile.elems()[i] += other.elems()[i];
    }
  }

  metal::vec<float, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.0f / sum_score[i];
  Otile.template row_bin_op<MulOp>(rcp);
  if (p.rows - row0 < kU) {
    Otile.store_rows(O, p.dims, p.rows - row0);
  } else {
    Otile.store(O, p.dims);
  }
}

#define PE_VALUES(TD, KS)                                                                                  \
  template [[host_name("pe_attention_values_" #TD "_" #KS)]] [[kernel]] void pe_attention_values<TD, KS>(  \
      const device float*, const device bf16*, device bf16*, constant AttnValuesParams&, uint, uint, uint3);
PE_VALUES(2, 1)
PE_VALUES(2, 3)
PE_VALUES(2, 4)
PE_VALUES(2, 6)
PE_VALUES(2, 9)
PE_VALUES(4, 4)
PE_VALUES(4, 6)
