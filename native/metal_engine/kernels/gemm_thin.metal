// Thin tensor-unit GEMM for a few rows (the action expert's M = horizon), D = A[M, K] * B^T with B [N, K].
//
// The main loop follows MLX's steel_gemm_thin_nax.h (MIT): each simdgroup computes a 16*UM x 16*UN block
// with A in registers, KS simdgroups split K and group 0 adds their partial sums in a fixed order. Fused
// epilogues read the finished block from threadgroup memory:
//   EPI_STORE     D = bf16(acc)
//   EPI_RESIDUAL  D = bf16(float(C) + float(bf16(acc)))
//   EPI_FLOAT     D = acc in float32 (ldd counts floats)
//   EPI_GELU_MUL  gate and up rows interleaved in blocks of 16; D[:, N/2] = gelu(bf16 g) * bf16 u
//   EPI_QKV_ROPE  q | k | v projection with q and k rows permuted so that each 32-row block holds 16 dims
//                 from the first half of a head and the matching 16 from the second half; applies rotary
//                 position embedding (as mx.fast.rope, non-traditional) and writes q to D and k, v into
//                 the key and value caches at row `position + r` for r < cache_rows (later rows pad M).
//   EPI_GATED     state update of the adaptive norm: D = bf16(D + bf16(bf16(acc) * bf16(gate))) in place for rows
//                 < cache_rows, and the squared sum of each row's 32 updated columns to `squares`
// With the NORM constant, A is the state itself and is normalized as it is loaded: the adaptive RMSNorm of
// norms.metal with each row's mean square taken from `squares` (written by the EPI_GATED that updated it).
#include "common.h"
#include "activations.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"

using namespace mlx::steel;

struct ThinParams {
  int M, N, K;
  int lda, ldb, ldd, ldc;
  int tiles_m, tiles_n;
  int k_iterations;  // ceil(ceil(K / 64) / KS)
  // EPI_QKV_ROPE
  int q_cols, kv_cols, head_dim, position, ld_cache;
  float log2_base;
  int cache_rows;  // rows written to the caches; rows past it are padding
};

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];
constant int epilogue [[function_constant(300)]];

enum : int { EPI_STORE = 0, EPI_RESIDUAL = 1, EPI_GELU_MUL = 2, EPI_QKV_ROPE = 3, EPI_GATED = 8, EPI_FLOAT = 10 };

constant bool norm_c [[function_constant(340)]];
constant bool NORM = is_function_constant_defined(norm_c) && norm_c;
constant bool GATED = epilogue == EPI_GATED;
constant bool SQUARES = NORM || GATED;
constant int SQUARE_BLOCKS = 32;  // per row: the 1024-wide state in 32-column blocks

template <int UM, int UN, int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void pe_gemm_thin(
    const device bf16* A [[buffer(0)]], const device bf16* B [[buffer(1)]], const device bf16* C [[buffer(2)]],
    device bf16* D [[buffer(3)]], constant ThinParams& p [[buffer(4)]], device bf16* Kc [[buffer(5)]],
    device bf16* Vc [[buffer(6)]], const device bf16* gelu_table [[buffer(7), function_constant(use_gelu_table)]],
    const device float* affine [[buffer(8), function_constant(NORM)]],
    device float* squares [[buffer(9), function_constant(SQUARES)]],
    const device float* gate [[buffer(10), function_constant(GATED)]], constant float& eps [[buffer(11)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device bf16, extents_t, metal::tensor_inline>;
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const int M = p.M, N = p.N, K = p.K;

  const int tile_m = int(tid.x) % p.tiles_m, tile_n = int(tid.x) / p.tiles_m;
  const int k_group = simd_group_id;
  int m_off = tile_m * TSM, n_off = tile_n * TSN;
  const bool active = (align_M || m_off < M) && (align_N || n_off < N);
  // Epilogues that permute columns need whole, aligned blocks; plain stores may shift the edge block.
  if (epilogue == EPI_STORE || epilogue == EPI_RESIDUAL || epilogue == EPI_FLOAT) {
    if (!align_M && m_off + TSM > M && M >= TSM) m_off = M - TSM;
    if (!align_N && n_off + TSN > N && N >= TSN) n_off = N - TSN;
  }
  const bool inside = (align_M || m_off + TSM <= M) && (align_N || n_off + TSN <= N);
  const int rows = active ? M - m_off : 0;
  const int cols = active ? N - n_off : 0;

  A += int64_t(m_off) * p.lda;
  B += int64_t(n_off) * p.ldb;
  tensor_t tA((device bf16*)A, extents_t(K, rows), strides_t{1, p.lda});
  tensor_t tB((device bf16*)B, extents_t(K, cols), strides_t{1, p.ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();

  float inv_rms[TSM];
  if (NORM) {
    for (int r = 0; r < TSM; r++) {
      const float sum = simd_sum(r < p.cache_rows ? squares[r * SQUARE_BLOCKS + int(lane)] : 0.0f);
      inv_rms[r] = r < p.cache_rows ? metal::precise::rsqrt(sum / float(K) + eps) : 0.0f;
    }
  }

  for (int it = 0; it < p.k_iterations; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (!active || k >= K) continue;
    if (inside && (align_K || k + BK <= K)) {
      auto a = a_chunk(k);
      Areg.load(a);
      if (NORM) {
        for (uint16_t i = 0; i < Areg.get_capacity(); i++) {
          const auto idx = Areg.get_multidimensional_index(i);
          const int col = k + int(idx[0]);
          Areg[i] = bf16(float(Areg[i]) * inv_rms[idx[1]] * (1.0f + affine[col]) + affine[K + col]);
        }
      }
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else if (inside) {
      auto a = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
      auto b = tB.template slice<metal::dynamic_extent, TSN>(k, 0);
      op.run(a, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      tensor_t vA((device bf16*)A + k, extents_t(kk, rows), strides_t{1, p.lda});
      tensor_t vB((device bf16*)B + k, extents_t(kk, cols), strides_t{1, p.ldb});
      op.run(vA, vB, Dacc);
    }
  }

  using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
  constexpr int kBlock = TSM * TSN;
  threadgroup float partials[(KS > 1 ? KS - 1 : 1) * kBlock];
  if (KS > 1) {
    if (active && k_group > 0) {
      tg_tensor_t tP(partials + (k_group - 1) * kBlock, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && k_group == 0) {
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(partials + g * kBlock, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
      }
    }
  }
  if (k_group != 0 || !active) return;

  if (epilogue == EPI_FLOAT) {
    using float_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;
    device float* Df = reinterpret_cast<device float*>(D) + int64_t(m_off) * p.ldd + n_off;
    float_tensor_t tD(Df, extents_t(cols, rows), strides_t{1, p.ldd});
    if (inside) {
      auto d = tD.template slice<TSN, TSM>(0, 0);
      Dacc.store(d);
    } else {
      Dacc.store(tD);
    }
    return;
  }

  if (epilogue == EPI_STORE || epilogue == EPI_RESIDUAL) {
    D += int64_t(m_off) * p.ldd + n_off;
    auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, bf16>();
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
      float d = Dacc[i];
      if (epilogue == EPI_RESIDUAL) {
        auto idx = Dacc.get_multidimensional_index(i);
        const int r = idx[1], c = idx[0];
        d = rbf(d);
        if (inside || (r < rows && c < cols)) d += float(C[int64_t(m_off + r) * p.ldc + n_off + c]);
      }
      Dout[i] = bf16(d);
    }
    tensor_t tD(D, extents_t(cols, rows), strides_t{1, p.ldd});
    if (inside) {
      auto d = tD.template slice<TSN, TSM>(0, 0);
      Dout.store(d);
    } else {
      Dout.store(tD);
    }
    return;
  }

  // Stage the block in threadgroup memory (the partial-sum space is free once group 0 has read it).
  threadgroup float block[kBlock];
  tg_tensor_t tBlock(block, extents_t(TSN, TSM), strides_t{1, TSN});
  Dacc.store(tBlock);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int valid_rows = min(TSM, rows);
  if (GATED) {
    const int col = n_off + int(lane);
    const bf16 g = bf16(gate[col]);
    for (int r = 0; r < min(valid_rows, p.cache_rows); r++) {
      const bf16 gated = bf16(rbf(block[r * TSN + int(lane)]) * float(g));
      device bf16& s = D[int64_t(m_off + r) * p.ldd + col];
      const bf16 value = bf16(float(s) + float(gated));
      s = value;
      const float sum = simd_sum(float(value) * float(value));
      if (lane == 0) squares[(m_off + r) * SQUARE_BLOCKS + tile_n] = sum;
    }
    return;
  }
  constexpr int HALF = TSN / 2;
  for (int e = int(lane); e < valid_rows * HALF; e += 32) {
    const int r = e / HALF, c = e % HALF;
    const float lo = block[r * TSN + c], hi = block[r * TSN + HALF + c];
    if (epilogue == EPI_GELU_MUL) {
      D[int64_t(m_off + r) * p.ldd + n_off / 2 + c] =
          bf16(use_gelu_table ? gelu_lookup(gelu_table, lo) * rbf(hi) : gelu_mul_bf16(lo, hi));
      continue;
    }
    // EPI_QKV_ROPE: this block covers head columns [d0, d0 + 16) and [d0 + half, d0 + half + 16).
    const int hd2 = p.head_dim / 2;
    const int col = n_off + c;  // permuted column of the first element
    const int row = m_off + r;
    if (col < p.q_cols + p.kv_cols) {
      const int head = col / p.head_dim, within = col % p.head_dim;
      const int d = (within / TSN) * HALF + within % TSN;  // dim index in [0, half)
      const float inv_freq = metal::exp2(-(float(d) / float(hd2)) * p.log2_base);
      const float theta = float(p.position + row) * inv_freq;
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float x1 = rbf(lo), x2 = rbf(hi);
      const bf16 r1 = bf16(x1 * cs - x2 * sn), r2 = bf16(x1 * sn + x2 * cs);
      if (col < p.q_cols) {
        device bf16* q = D + int64_t(row) * p.ldd + head * p.head_dim;
        q[d] = r1;
        q[d + hd2] = r2;
      } else if (row < p.cache_rows) {
        device bf16* k = Kc + int64_t(p.position + row) * p.ld_cache;
        k[d] = r1;
        k[d + hd2] = r2;
      }
    } else if (row < p.cache_rows) {
      // Value columns keep their natural order.
      device bf16* v = Vc + int64_t(p.position + row) * p.ld_cache + (col - p.q_cols - p.kv_cols);
      v[0] = bf16(lo);
      v[HALF] = bf16(hi);
    }
  }
}

#define PE_THIN(UM, UN, KS)                                                                                \
  template [[host_name("pe_gemm_thin_" #UM "_" #UN "_" #KS)]] [[kernel]] void pe_gemm_thin<UM, UN, KS>(    \
      const device bf16*, const device bf16*, const device bf16*, device bf16*, constant ThinParams&,     \
      device bf16*, device bf16*, const device bf16*, const device float*, device float*, const device float*, \
      constant float&, uint, uint, uint3);

PE_THIN(2, 2, 4)
PE_THIN(1, 2, 4)
PE_THIN(1, 2, 8)
PE_THIN(1, 2, 1)
PE_THIN(1, 2, 2)
PE_THIN(1, 4, 2)
PE_THIN(1, 4, 4)
PE_THIN(2, 2, 8)
PE_THIN(2, 4, 2)
