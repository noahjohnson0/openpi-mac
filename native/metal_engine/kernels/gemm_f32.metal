// Float32 GEMMs for the action projections. MLX runs float32 matmuls on the tensor units with TF32
// inputs (MLX_ENABLE_TF32 defaults to 1); these kernels use the same NAX loop and tiles so the
// results match it exactly.
//   pe_gemm_f32_bias:   D = bf16(acc + bias[col])          (action_in_proj, then the cast to bf16)
//   pe_gemm_splitk_f32: fp32 partial products per K partition
//   pe_splitk_bias_euler: v = sum(partials) + bias[col]; x += dt * v   (action_out_proj and the Euler step)
#include "common.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"

#pragma clang fp contract(off)

using namespace mlx::steel;

struct GemmParams {
  int M, N, K;
  int lda, ldb, ldd, ldc;
  int tiles_m, tiles_n;
  int swizzle_log;
  int k_iterations;
};

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

template <int BM, int BN, int BK, int WM, int WN, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void pe_gemm_f32_bias(
    const device float* A [[buffer(0)]], const device float* B [[buffer(1)]], const device float* bias [[buffer(2)]],
    device bf16* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  const int tid_y = (int(tid.y) << p.swizzle_log) + (int(tid.x) & ((1 << p.swizzle_log) - 1));
  const int tid_x = int(tid.x) >> p.swizzle_log;
  if (p.tiles_n <= tid_x || p.tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_col = tid_x * BN;
  A += size_t(c_row) * p.lda;
  B += TB ? size_t(c_col) * p.ldb : size_t(c_col);
  constexpr short SM = BM / WM, SN = BN / WN, SK = 32;
  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);
  const short sgp_sm = align_M ? SM : short(min(int(SM), p.M - (c_row + tm)));
  const short sgp_sn = align_N ? SN : short(min(int(SN), p.N - (c_col + tn)));
  const bool unaligned_sm = !align_M && sgp_sm != SM;
  const bool unaligned_sn = !align_N && sgp_sn != SN;
  A += tm * p.lda;
  B += TB ? tn * p.ldb : tn;
  using Tile = NAXTile<float, SM / 16, SN / 16>;
  Tile acc;
  dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !unaligned_sn, [&](auto kAlignedN) {
        acc = gemm_loop<float, SM, SN, SK, BK, false, TB, kAlignedM.value, kAlignedN.value, kAlignedK.value, float>(
            A, B, p.lda, p.ldb, p.K, p.k_iterations, sgp_sm, sgp_sn);
      });
    });
  });
  if (sgp_sm <= 0 || sgp_sn <= 0) return;
  using Frag = typename Tile::NAXFrag_t;
  const int row0 = c_row + tm, col0 = c_col + tn;
  STEEL_PRAGMA_UNROLL
  for (short mm = 0; mm < Tile::kTileRows; ++mm) {
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < Tile::kTileCols; ++nn) {
      thread auto& f = acc.frag_at(mm, nn);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < Tile::kElemsPerFrag; ++i) {
        const short2 rc = Frag::get_coord(i);
        const int r = mm * 16 + rc.y, c = nn * 16 + rc.x;
        if (r < sgp_sm && c < sgp_sn) D[(row0 + r) * p.ldd + col0 + c] = bf16(f[i] + bias[col0 + c]);
      }
    }
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void pe_gemm_splitk_f32(
    const device float* A [[buffer(0)]], const device float* B [[buffer(1)]], device float* P [[buffer(2)]],
    constant GemmParams& p [[buffer(4)]], constant int& partition [[buffer(5)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  const int tn_swizzled = p.tiles_n << p.swizzle_log;
  const int tm_swizzled = (p.tiles_m + (1 << p.swizzle_log) - 1) >> p.swizzle_log;
  const int per_partition = tn_swizzled * tm_swizzled;
  const int z = int(tid.x) / per_partition, flat = int(tid.x) % per_partition;
  const int gx = flat % tn_swizzled, gy = flat / tn_swizzled;
  const int tid_y = (gy << p.swizzle_log) + (gx & ((1 << p.swizzle_log) - 1));
  const int tid_x = gx >> p.swizzle_log;
  if (p.tiles_n <= tid_x || p.tiles_m <= tid_y) return;
  const int c_row = tid_y * BM, c_col = tid_x * BN;
  const int k_start = partition * z, k_size = min(partition, p.K - k_start);
  A += size_t(c_row) * p.lda + k_start;
  B += TB ? size_t(c_col) * p.ldb + k_start : size_t(c_col) + size_t(k_start) * p.ldb;
  P += size_t(z) * p.M * p.N;
  constexpr short SM = BM / WM, SN = BN / WN, SK = 32;
  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);
  const short sgp_sm = align_M ? SM : short(min(int(SM), p.M - (c_row + tm)));
  const short sgp_sn = align_N ? SN : short(min(int(SN), p.N - (c_col + tn)));
  const bool unaligned_sm = !align_M && sgp_sm != SM;
  const bool unaligned_sn = !align_N && sgp_sn != SN;
  A += tm * p.lda;
  B += TB ? tn * p.ldb : tn;
  NAXTile<float, SM / 16, SN / 16> acc;
  dispatch_bool(k_size % BK == 0, [&](auto kAlignedK) {
    dispatch_bool(align_M || !unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !unaligned_sn, [&](auto kAlignedN) {
        acc = gemm_loop<float, SM, SN, SK, BK, false, TB, kAlignedM.value, kAlignedN.value, kAlignedK.value, float>(
            A, B, p.lda, p.ldb, k_size, k_size / BK, sgp_sm, sgp_sn);
      });
    });
  });
  if (sgp_sm <= 0 || sgp_sn <= 0) return;
  if (!unaligned_sm && !unaligned_sn) acc.store(P + size_t(c_row + tm) * p.N + c_col + tn, p.N);
  else acc.store_safe(P + size_t(c_row + tm) * p.N + c_col + tn, p.N, short2(sgp_sn, sgp_sm));
}

[[kernel]] void pe_splitk_bias_euler(const device float* P [[buffer(0)]], const device float* bias [[buffer(1)]],
                                     device float* x [[buffer(2)]], constant GemmParams& p [[buffer(4)]],
                                     constant int& partitions [[buffer(5)]], constant float& dt [[buffer(6)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x), row = int(gid.y);
  if (row >= p.M || col >= p.N) return;
  float sum = 0.0f;
  for (int z = 0; z < partitions; ++z) sum += P[size_t(z) * p.M * p.N + size_t(row) * p.N + col];
  const float v = sum + bias[col];
  const float step = dt * v;
  x[row * p.N + col] = x[row * p.N + col] + step;
}

template [[host_name("pe_gemm_f32_bias_64_128_256_2_4_true")]] [[kernel]] decltype(pe_gemm_f32_bias<64, 128, 256, 2, 4, true>)
    pe_gemm_f32_bias<64, 128, 256, 2, 4, true>;
template [[host_name("pe_gemm_splitk_f32_64_64_256_2_2_true")]] [[kernel]] decltype(pe_gemm_splitk_f32<64, 64, 256, 2, 2, true>)
    pe_gemm_splitk_f32<64, 64, 256, 2, 2, true>;
