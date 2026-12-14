// GEMM without tensor units, D[M, N] = A[M, K] * B[K, N], with the fused epilogues of gemm.metal and gemm_thin.metal.
// B is stored in 32-column panels (block.h). Each threadgroup computes 16 rows of one panel:
//   KS = 1  one simdgroup runs over K, in the split-K partitions MLX uses for the shape, if any;
//   KS > 1  KS simdgroups take one K partition each and the first adds their sums in order (the few-row GEMMs of
//           the action expert, where a single row of threadgroups would leave GPU cores idle).
#include "block.h"
#include "../activations.h"

struct SimdGemmParams {
  int M, N, K;
  int lda, ldd, ldc;
  int tiles_m, tiles_n, group;  // tile rows launched together, column by column
  int parts, partition;         // K partitions summed separately, and the size of all but the last
  // QKV epilogue: q | k | v columns, q and k ordered as in pack_qkv
  int q_cols, head_dim, position, cache_rows;
};

constant int epilogue [[function_constant(300)]];
enum : int { EPI_STORE = 0, EPI_RESIDUAL = 1, EPI_GELU_MUL = 2, EPI_QKV = 3, EPI_BIAS = 4, EPI_BIAS_RESIDUAL = 5,
             EPI_BIAS_GELU = 6, EPI_BIAS_SPLIT3 = 7 };
constant bool HAS_C = epilogue == EPI_RESIDUAL || epilogue == EPI_BIAS_RESIDUAL;
constant bool HAS_BIAS = epilogue >= EPI_BIAS;
constant bool GELU = epilogue == EPI_GELU_MUL || epilogue == EPI_BIAS_GELU;
constant bool QKV = epilogue == EPI_QKV;
constant bool KV_PARTS = epilogue == EPI_QKV;

METAL_FUNC float2 rbf2(float2 x) { return float2(vec<bf16, 2>(x)); }
METAL_FUNC void put2(device bf16* dst, float2 v) { *reinterpret_cast<device vec<bf16, 2>*>(dst) = vec<bf16, 2>(v); }

constant short TM = 2, TN = 4, ROWS = TM * 8;

METAL_FUNC void store_block(thread Block<TM, TN>& acc, device bf16* D, const device bf16* C, const device bf16* bias,
                            const device bf16* gelu_table, device bf16* k_cache, device bf16* v_cache,
                            const device float2* rope_table, constant SimdGemmParams& p, int row0, int col0, short2 at) {
#pragma clang loop unroll(full)
  for (short i = 0; i < TM; ++i) {
    const int row = row0 + i * 8 + at.y;
    if (row >= p.M) return;
    if (epilogue == EPI_GELU_MUL) {  // a panel holds 16 gate and the matching 16 up columns
      device bf16* d = D + size_t(row) * p.ldd + col0 / 2 + at.x;
#pragma clang loop unroll(full)
      for (short j = 0; j < TN / 2; ++j) {
        const float2 g = acc.at(i, j), u = rbf2(acc.at(i, j + TN / 2));
        put2(d + j * 8, float2(gelu_lookup(gelu_table, g.x), gelu_lookup(gelu_table, g.y)) * u);
      }
      continue;
    }
    if (epilogue == EPI_QKV) {
      const int kv0 = p.q_cols, hd = p.head_dim, half_dim = hd / 2;
      if (col0 >= kv0 + hd) {
        if (row >= p.cache_rows) continue;
        device bf16* v = v_cache + size_t(p.position + row) * hd + (col0 - kv0 - hd) + at.x;
#pragma clang loop unroll(full)
        for (short j = 0; j < TN; ++j) put2(v + j * 8, acc.at(i, j));
        continue;
      }
      const bool key = col0 >= kv0;
      if (key && row >= p.cache_rows) continue;
      const device float2* rotation = rope_table + size_t(p.position + row) * half_dim;
      device bf16* out = key ? k_cache + size_t(p.position + row) * hd : D + size_t(row) * p.ldd + col0 / hd * hd;
#pragma clang loop unroll(full)
      for (short j = 0; j < TN / 2; ++j) {
        // 16 dims of a head's first half and the matching 16 of its second; RoPE as mx.fast.rope.
        const int d = (col0 % hd) / 2 + j * 8 + at.x;
        const float2 r0 = rotation[d], r1 = rotation[d + 1];
        const float2 cs = float2(r0.x, r1.x), sn = float2(r0.y, r1.y);
        const float2 x1 = rbf2(acc.at(i, j)), x2 = rbf2(acc.at(i, j + TN / 2));
        put2(out + d, x1 * cs - x2 * sn);
        put2(out + d + half_dim, x1 * sn + x2 * cs);
      }
      continue;
    }
#pragma clang loop unroll(full)
    for (short j = 0; j < TN; ++j) {
      const int col = col0 + j * 8 + at.x;
      if (col >= p.N) break;
      float2 v = acc.at(i, j);
      if (HAS_BIAS) v += float2(*reinterpret_cast<const device vec<bf16, 2>*>(bias + col));
      v = rbf2(v);
      if (HAS_C) v = float2(*reinterpret_cast<const device vec<bf16, 2>*>(C + size_t(row) * p.ldc + col)) + v;
      if (epilogue == EPI_BIAS_GELU) v = float2(gelu_lookup(gelu_table, v.x), gelu_lookup(gelu_table, v.y));
      if (epilogue == EPI_BIAS_SPLIT3) {  // q | k | v columns to three [M, N / 3] matrices
        const int width = p.N / 3;
        put2(D + (size_t(col / width) * p.M + row) * width + col % width, v);
      } else {
        put2(D + size_t(row) * p.ldd + col, v);
      }
    }
  }
}

template <int KS>
[[kernel, max_total_threads_per_threadgroup(KS * 32)]] void pe_simd_gemm(
    const device bf16* A [[buffer(0)]], const device bf16* B [[buffer(1)]],
    const device bf16* C [[buffer(2), function_constant(HAS_C)]], device bf16* D [[buffer(3)]],
    constant SimdGemmParams& p [[buffer(4)]], const device bf16* bias [[buffer(5), function_constant(HAS_BIAS)]],
    const device bf16* gelu_table [[buffer(7), function_constant(GELU)]],
    device bf16* k_cache [[buffer(8), function_constant(QKV)]],
    device bf16* v_cache [[buffer(9), function_constant(QKV)]],
    const device float2* rope_table [[buffer(10), function_constant(QKV)]], ushort ks [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  const int tile_m = int(tid.y) * p.group + int(tid.x) % p.group, tile_n = int(tid.x) / p.group;
  if (tile_m >= p.tiles_m || tile_n >= p.tiles_n) return;
  const int row0 = tile_m * ROWS, col0 = tile_n * PANEL, rows = p.M - row0;
  const short2 at = lane_coord(lane);
  A += size_t(row0) * p.lda;
  B += size_t(col0) * p.K;
  Block<TM, TN> acc;
  acc.clear();
  if (KS == 1) {
    // Only k and v of a q | k | v product are split (MLX routes the three projections separately).
    const int parts = KV_PARTS && col0 < p.q_cols ? 1 : p.parts;
    if (rows >= ROWS) accumulate_parts<false>(acc, A, B, p.lda, p.K, parts, p.partition, rows, at);
    else accumulate_parts<true>(acc, A, B, p.lda, p.K, parts, p.partition, rows, at);
  } else {
    const int k0 = int(ks) * p.partition, k1 = ks + 1 == KS ? p.K : k0 + p.partition;
    if (rows >= ROWS) accumulate<false>(acc, A, B, p.lda, k0, k1, rows, at);
    else accumulate<true>(acc, A, B, p.lda, k0, k1, rows, at);
    threadgroup float2 partial[(KS > 1 ? KS - 1 : 1) * TM * TN * 32];
    if (ks > 0) {
#pragma clang loop unroll(full)
      for (short i = 0; i < TM * TN; ++i) partial[((ks - 1) * TM * TN + i) * 32 + lane] = acc.at(0, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks > 0) return;
    for (short z = 0; z < KS - 1; ++z) {
#pragma clang loop unroll(full)
      for (short i = 0; i < TM * TN; ++i) acc.at(0, i) += partial[(z * TM * TN + i) * 32 + lane];
    }
  }
  store_block(acc, D, C, bias, gelu_table, k_cache, v_cache, rope_table, p, row0, col0, at);
}

// (cos, sin) of mx.fast.rope's angles, [positions][head_dim / 2]. The GEMM reads them here because evaluating them in
// its epilogue halves the speed of its K loop.
[[kernel]] void pe_simd_rope_table(device float2* table [[buffer(0)]], constant float& log2_base [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
  const float inv_freq = metal::exp2(-(float(gid.x) / float(size.x)) * log2_base);
  const float theta = float(gid.y) * inv_freq;
  table[gid.y * size.x + gid.x] = float2(metal::fast::cos(theta), metal::fast::sin(theta));
}

#define PE_SIMD_GEMM(KS) \
  template [[host_name("pe_simd_gemm_" #KS)]] [[kernel]] decltype(pe_simd_gemm<KS>) pe_simd_gemm<KS>;
PE_SIMD_GEMM(1)
PE_SIMD_GEMM(2)
PE_SIMD_GEMM(4)
PE_SIMD_GEMM(8)
PE_SIMD_GEMM(16)

// Float32 action projections. Without TF32 (tensor units only) MLX computes these in fp32 throughout.
//   pe_simd_action_in:   D = bf16(A @ B + bias), in fp32, then the cast
//   pe_simd_action_out:  v = A @ B + bias with MLX's split-K partitions; x += dt * v
#pragma clang fp contract(off)
[[kernel]] void pe_simd_action_in(const device float* A [[buffer(0)]], const device float* B [[buffer(1)]],
                                  const device float* bias [[buffer(2)]], device bf16* D [[buffer(3)]],
                                  constant SimdGemmParams& p [[buffer(4)]], ushort lane [[thread_index_in_simdgroup]],
                                  uint3 tid [[threadgroup_position_in_grid]]) {
  const int row0 = int(tid.y) * ROWS, col0 = int(tid.x) * PANEL;
  const short2 at = lane_coord(lane);
  Block<TM, TN> acc;
  acc.clear();
  accumulate<true>(acc, A + size_t(row0) * p.lda, B + size_t(col0) * p.K, p.lda, 0, p.K, p.M - row0, at);
  for (short i = 0; i < TM; ++i) {
    const int row = row0 + i * 8 + at.y;
    if (row >= p.M) return;
    for (short j = 0; j < TN; ++j) {
      const int col = col0 + j * 8 + at.x;
      put2(D + size_t(row) * p.ldd + col, acc.at(i, j) + *reinterpret_cast<const device float2*>(bias + col));
    }
  }
}

[[kernel]] void pe_simd_action_out(const device float* A [[buffer(0)]], const device float* B [[buffer(1)]],
                                   const device float* bias [[buffer(2)]], device float* x [[buffer(3)]],
                                   constant SimdGemmParams& p [[buffer(4)]], constant float& dt [[buffer(5)]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   uint3 tid [[threadgroup_position_in_grid]]) {
  const int row0 = int(tid.y) * 8, col0 = int(tid.x) * 8, rows = p.M - row0;  // one 8x8 matrix per simdgroup
  const short2 at = lane_coord(lane);
  Block<1, 1> acc;
  acc.clear();
  accumulate_parts<true>(acc, A + size_t(row0) * p.lda, B + size_t(col0 / PANEL * PANEL) * p.K + col0 % PANEL, p.lda,
                         p.K, p.parts, p.partition, rows, at);
  if (at.y >= rows) return;
  const int col = col0 + at.x;
  device float2* out = reinterpret_cast<device float2*>(x + size_t(row0 + at.y) * p.N + col);
  const float2 v = acc.at(0, 0) + *reinterpret_cast<const device float2*>(bias + col);
  const float2 step = dt * v;
  *out = *out + step;
}
