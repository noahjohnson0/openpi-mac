// Tensor-unit GEMM, D[M, N] = A[M, K] * op(B), with fused epilogues.
//
// The main loop is MLX's NAX steel loop (vendor/, MIT). The epilogues replace separate elementwise
// kernels and round at the same points as the separate MLX operations:
//   EPI_STORE    D = bf16(acc)
//   EPI_RESIDUAL D = bf16(float(C) + float(bf16(acc)))            (C may alias D)
//   EPI_GELU_MUL B holds gate and up rows interleaved in blocks of 16; D[:, N/2] = gelu(bf16 g) * bf16 u
// With a bf16 bias (MLX addmm: the bias is added to the float accumulator before the one rounding):
//   EPI_BIAS          D = bf16(acc + bias)
//   EPI_BIAS_RESIDUAL D = bf16(float(C) + float(bf16(acc + bias)))
//   EPI_BIAS_GELU     D = gelu(bf16(acc + bias))                     (MLX's bf16 gelu_approx)
//   EPI_BIAS_HEADS    as EPI_BIAS, scattered into zero-padded heads: column c of [q | k | v] (width W each,
//                     heads of HEAD_DIM) goes to D[which][row][head][d] with heads padded to PAD_DIM.
#include "common.h"
#include "activations.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"

using namespace mlx::steel;

struct GemmParams {
  int M, N, K;
  int lda, ldb, ldd, ldc;
  int tiles_m, tiles_n;
  int swizzle_log;
  int k_iterations;  // K / BK
};

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];
constant int epilogue [[function_constant(300)]];

constant int head_dim_c [[function_constant(320)]];
constant int pad_dim_c [[function_constant(321)]];
constant int HEAD_DIM = is_function_constant_defined(head_dim_c) ? head_dim_c : 1;
constant int PAD_DIM = is_function_constant_defined(pad_dim_c) ? pad_dim_c : 1;

enum : int { EPI_STORE = 0, EPI_RESIDUAL = 1, EPI_GELU_MUL = 2, EPI_BIAS = 4, EPI_BIAS_RESIDUAL = 5,
             EPI_BIAS_GELU = 6, EPI_BIAS_HEADS = 7 };

// Column `col` of a [M, 3W] q | k | v product -> element offset in three [M, W / HEAD_DIM, PAD_DIM] blocks.
inline size_t padded_head_offset(int row, int col, int M, int width) {
  const int which = col / width, within = col % width;
  const int heads = width / HEAD_DIM;
  return (size_t(which) * M + row) * size_t(heads * PAD_DIM) + (within / HEAD_DIM) * PAD_DIM + within % HEAD_DIM;
}

template <typename Tile>
METAL_FUNC void store_epilogue(thread Tile& acc, device bf16* D, const device bf16* C, const device bf16* bias,
                               constant GemmParams& p, int row0, int col0, short rows, short cols) {
  using Frag = typename Tile::NAXFrag_t;
  constexpr short TM = Tile::kTileRows, TN = Tile::kTileCols;
  if (epilogue == EPI_GELU_MUL) {
    // Fragment pair (2j, 2j+1) holds gate and up for the same 16 output columns.
    const int out_col0 = col0 / 2;
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; ++mm) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN / 2; ++j) {
        thread auto& g = acc.frag_at(mm, 2 * j);
        thread auto& u = acc.frag_at(mm, 2 * j + 1);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < Tile::kElemsPerFrag; ++i) {
          const short2 rc = Frag::get_coord(i);
          const int r = mm * 16 + rc.y, c = j * 16 + rc.x;
          if (r < rows && 2 * j * 16 + rc.x < cols) {
            D[(row0 + r) * p.ldd + out_col0 + c] = bf16(gelu_mul_bf16(g[i], u[i]));
          }
        }
      }
    }
    return;
  }
  STEEL_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      thread auto& f = acc.frag_at(mm, nn);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < Tile::kElemsPerFrag; ++i) {
        const short2 rc = Frag::get_coord(i);
        const int r = mm * 16 + rc.y, c = nn * 16 + rc.x;
        if (r < rows && c < cols) {
          const bool biased = epilogue >= EPI_BIAS;
          float v = rbf(biased ? f[i] + float(bias[col0 + c]) : f[i]);
          if (epilogue == EPI_RESIDUAL || epilogue == EPI_BIAS_RESIDUAL) v = float(C[(row0 + r) * p.ldc + col0 + c]) + v;
          if (epilogue == EPI_BIAS_GELU) v = gelu_approx_bf16(v);
          if (epilogue == EPI_BIAS_HEADS) {
            D[padded_head_offset(row0 + r, col0 + c, p.M, p.N / 3)] = bf16(v);
          } else {
            D[(row0 + r) * p.ldd + col0 + c] = bf16(v);
          }
        }
      }
    }
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void pe_gemm(
    const device bf16* A [[buffer(0)]], const device bf16* B [[buffer(1)]], const device bf16* C [[buffer(2)]],
    device bf16* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]], const device bf16* bias [[buffer(5)]],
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

  NAXTile<float, SM / 16, SN / 16> acc;
  dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !unaligned_sn, [&](auto kAlignedN) {
        acc = gemm_loop<bf16, SM, SN, SK, BK, false, TB, kAlignedM.value, kAlignedN.value, kAlignedK.value, float>(
            A, B, p.lda, p.ldb, p.K, p.k_iterations, sgp_sm, sgp_sn);
      });
    });
  });
  if (sgp_sm <= 0 || sgp_sn <= 0) return;
  store_epilogue(acc, D, C, bias, p, c_row + tm, c_col + tn, sgp_sm, sgp_sn);
}

// Split-K partial products: P[z] = A[:, kz] * op(B)[kz, :] in fp32 for partition z = tid.z.
template <int BM, int BN, int BK, int WM, int WN, bool TB>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void pe_gemm_splitk(
    const device bf16* A [[buffer(0)]], const device bf16* B [[buffer(1)]], device float* P [[buffer(2)]],
    constant GemmParams& p [[buffer(4)]], constant int& partition [[buffer(5)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  // One-dimensional, partition-major grid (as MLX), so threadgroups launch in a fixed linear order.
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
        acc = gemm_loop<bf16, SM, SN, SK, BK, false, TB, kAlignedM.value, kAlignedN.value, kAlignedK.value, float>(
            A, B, p.lda, p.ldb, k_size, k_size / BK, sgp_sm, sgp_sn);
      });
    });
  });
  if (sgp_sm <= 0 || sgp_sn <= 0) return;
  if (!unaligned_sm && !unaligned_sn) acc.store(P + size_t(c_row + tm) * p.N + c_col + tn, p.N);
  else acc.store_safe(P + size_t(c_row + tm) * p.N + c_col + tn, p.N, short2(sgp_sn, sgp_sm));
}

// Sum split-K partials in partition order, round once, then apply the epilogue (STORE, RESIDUAL, BIAS or
// BIAS_RESIDUAL; MLX adds the bias to the float sum before rounding).
[[kernel]] void pe_splitk_reduce(const device float* P [[buffer(0)]], const device bf16* C [[buffer(2)]],
                                 device bf16* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]],
                                 constant int& partitions [[buffer(5)]], const device bf16* bias [[buffer(6)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x) * 4, row = int(gid.y);
  if (row >= p.M || col >= p.N) return;
  const size_t stride = size_t(p.M) * p.N;
  float4 sum = *(const device float4*)(P + size_t(row) * p.N + col);
  for (int z = 1; z < partitions; ++z) sum += *(const device float4*)(P + z * stride + size_t(row) * p.N + col);
  for (int i = 0; i < 4; ++i) {
    float v = rbf(epilogue >= EPI_BIAS ? sum[i] + float(bias[col + i]) : sum[i]);
    if (epilogue == EPI_RESIDUAL || epilogue == EPI_BIAS_RESIDUAL) v = float(C[row * p.ldc + col + i]) + v;
    D[row * p.ldd + col + i] = bf16(v);
  }
}

#define PE_GEMM(BM, BN, BK, WM, WN, TB)                                                              \
  template [[host_name("pe_gemm_" #BM "_" #BN "_" #BK "_" #WM "_" #WN "_" #TB)]] [[kernel]] void     \
  pe_gemm<BM, BN, BK, WM, WN, TB>(const device bf16*, const device bf16*, const device bf16*,        \
                                  device bf16*, constant GemmParams&, const device bf16*, uint, uint3);

PE_GEMM(64, 128, 256, 2, 4, true)
PE_GEMM(64, 128, 256, 2, 4, false)
PE_GEMM(64, 128, 64, 2, 4, true)
PE_GEMM(64, 128, 64, 2, 4, false)
PE_GEMM(128, 128, 256, 4, 4, true)
PE_GEMM(128, 128, 256, 4, 4, false)
PE_GEMM(64, 64, 256, 2, 2, true)
PE_GEMM(64, 64, 256, 2, 2, false)
// Further tiles for the prefill and vision shapes (M = 512 or 524); the tile does not change results.
PE_GEMM(48, 128, 256, 3, 4, true)
PE_GEMM(48, 128, 256, 3, 4, false)
PE_GEMM(64, 256, 256, 2, 4, true)
PE_GEMM(64, 256, 256, 2, 4, false)
PE_GEMM(128, 256, 256, 4, 4, true)
PE_GEMM(128, 256, 256, 4, 4, false)
PE_GEMM(128, 128, 512, 4, 4, true)
PE_GEMM(128, 128, 512, 4, 4, false)
PE_GEMM(96, 128, 256, 3, 4, true)
PE_GEMM(96, 128, 256, 3, 4, false)
PE_GEMM(32, 128, 256, 1, 4, true)
PE_GEMM(32, 128, 256, 1, 4, false)
PE_GEMM(64, 128, 128, 2, 4, true)
PE_GEMM(64, 128, 128, 2, 4, false)
PE_GEMM(128, 64, 256, 4, 2, true)
PE_GEMM(128, 64, 256, 4, 2, false)

#define PE_GEMM_SPLITK(BM, BN, BK, WM, WN, TB)                                                           \
  template [[host_name("pe_gemm_splitk_" #BM "_" #BN "_" #BK "_" #WM "_" #WN "_" #TB)]] [[kernel]] void  \
  pe_gemm_splitk<BM, BN, BK, WM, WN, TB>(const device bf16*, const device bf16*, device float*,           \
                                         constant GemmParams&, constant int&, uint, uint3);

PE_GEMM_SPLITK(128, 128, 512, 4, 4, false)
PE_GEMM_SPLITK(128, 128, 512, 4, 4, true)
PE_GEMM_SPLITK(64, 128, 256, 2, 4, false)
PE_GEMM_SPLITK(64, 128, 256, 2, 4, true)
PE_GEMM_SPLITK(64, 64, 256, 2, 2, false)
PE_GEMM_SPLITK(64, 64, 256, 2, 2, true)
PE_GEMM_SPLITK(64, 256, 256, 2, 4, false)
PE_GEMM_SPLITK(64, 256, 256, 2, 4, true)
PE_GEMM_SPLITK(48, 128, 256, 3, 4, false)
PE_GEMM_SPLITK(48, 128, 256, 3, 4, true)
PE_GEMM_SPLITK(128, 64, 256, 4, 2, false)
PE_GEMM_SPLITK(128, 64, 256, 4, 2, true)
PE_GEMM_SPLITK(32, 128, 256, 1, 4, false)
PE_GEMM_SPLITK(32, 128, 256, 1, 4, true)
