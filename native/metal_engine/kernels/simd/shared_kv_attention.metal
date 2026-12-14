// Attention of contiguous query rows to one shared key/value head (Gemma prefix: tokens x heads rows; action expert:
// horizon x heads), in two dispatches.
//   pe_simd_scores:  S = Q K^T in float32, 16 rows by 32 keys per simdgroup
//   pe_simd_values:  softmax(scale * S) V, 16 rows by 32 output dims per threadgroup; its KS simdgroups take one
//                    contiguous part of the keys each and share the row maxima, sums and partial products
#include "block.h"

struct AttnParams {
  int rows, keys, dims, ld_scores;
  float scale;
};

constant short TM = 2, TN = 4, ROWS = TM * 8, COLS = TN * 8;

[[kernel]] void pe_simd_scores(const device bf16* Q [[buffer(0)]], const device bf16* K [[buffer(1)]],
                               device float* S [[buffer(2)]], constant AttnParams& p [[buffer(3)]],
                               ushort lane [[thread_index_in_simdgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  const int row0 = int(tid.y) * ROWS, key0 = int(tid.x) * COLS;
  const short2 at = lane_coord(lane);
  Block<TM, TN> acc;
  acc.clear();
  const device bf16* q[TM];
  const device bf16* k0[TN];
  const device bf16* k1[TN];
#pragma clang loop unroll(full)
  for (short i = 0; i < TM; ++i) q[i] = Q + size_t(min(row0 + i * 8 + at.y, p.rows - 1)) * p.dims + at.x;
#pragma clang loop unroll(full)
  for (short j = 0; j < TN; ++j) {
    k0[j] = K + size_t(min(key0 + j * 8 + at.x, p.keys - 1)) * p.dims + at.y;
    k1[j] = K + size_t(min(key0 + j * 8 + at.x + 1, p.keys - 1)) * p.dims + at.y;
  }
  for (int d = 0; d < p.dims; d += 8) {
    simdgroup_matrix<bf16, 8, 8> a[TM], b[TN];
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) a[i] = load_frag(q[i] + d);
#pragma clang loop unroll(full)
    for (short j = 0; j < TN; ++j) {
      reinterpret_cast<thread vec<bf16, 2>&>(b[j].thread_elements()) = vec<bf16, 2>(k0[j][d], k1[j][d]);
    }
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
      for (short j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc.m[i * TN + j], a[i], b[j], acc.m[i * TN + j]);
    }
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
    for (short j = 0; j < TN; ++j) {
      *reinterpret_cast<device float2*>(S + size_t(row0 + i * 8 + at.y) * p.ld_scores + key0 + j * 8 + at.x) = acc.at(i, j);
    }
  }
}

// Lanes of one row of an 8x8 matrix, reduced.
template <typename Op>
METAL_FUNC float row_reduce(float2 v, Op op) {
  float r = op(v.x, v.y);
  r = op(r, simd_shuffle_xor(r, ushort(1)));
  return op(r, simd_shuffle_xor(r, ushort(8)));
}

template <int KS>
[[kernel, max_total_threads_per_threadgroup(32 * KS)]] void pe_simd_values(
    const device float* S [[buffer(0)]], const device bf16* V [[buffer(1)]], device bf16* O [[buffer(2)]],
    constant AttnParams& p [[buffer(3)]], ushort ks [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], uint3 tid [[threadgroup_position_in_grid]]) {
  const auto maximum = [](float a, float b) { return max(a, b); };
  const auto plus = [](float a, float b) { return a + b; };
  const int row0 = int(tid.y) * ROWS, d0 = int(tid.x) * COLS;
  const short2 at = lane_coord(lane);
  const int blocks = (p.keys + 7) / 8, per = (blocks + KS - 1) / KS;
  const int first = int(ks) * per * 8, last = min(first + per * 8, p.keys);
  const float scale2 = p.scale * M_LOG2E_F;
  S += size_t(row0 + at.y) * p.ld_scores + at.x;
  V += d0 + at.x;
  threadgroup float shared_max[KS * TM * 8];
  threadgroup float shared_sum[KS * TM * 8];
  threadgroup float2 partial[(KS > 1 ? KS - 1 : 1) * TM * TN * 32];

  float top[TM], sum[TM];
  for (short i = 0; i < TM; ++i) {
    float m = -INFINITY;
    const device float* s = S + size_t(i * 8) * p.ld_scores;
    for (int k = first; k < last; k += 8) {
      const float2 v = *reinterpret_cast<const device float2*>(s + k);
      if (k + at.x < p.keys) m = max(m, k + at.x + 1 < p.keys ? max(v.x, v.y) : v.x);
    }
    top[i] = row_reduce(float2(m), maximum);
    if (at.x == 0) shared_max[(ks * TM + i) * 8 + at.y] = top[i];
    sum[i] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short i = 0; i < TM; ++i) {
    for (short g = 0; g < KS; ++g) top[i] = max(top[i], shared_max[(g * TM + i) * 8 + at.y]);
  }

  Block<TM, TN> acc;
  acc.clear();
  for (int k = first; k < last; k += 8) {
    simdgroup_matrix<float, 8, 8> w[TM];
    simdgroup_matrix<bf16, 8, 8> v[TN];
    const bool inside = k + 8 <= p.keys;
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) {
      float2 e = fast::exp2((*reinterpret_cast<const device float2*>(S + size_t(i * 8) * p.ld_scores + k) - top[i]) * scale2);
      if (!inside) e = select(float2(0.0f), e, int2(k + at.x, k + at.x + 1) < p.keys);
      sum[i] += e.x + e.y;
      reinterpret_cast<thread float2&>(w[i].thread_elements()) = e;
    }
    const device bf16* row = V + size_t(min(k + at.y, p.keys - 1)) * p.dims;
#pragma clang loop unroll(full)
    for (short j = 0; j < TN; ++j) v[j] = load_frag(row + j * 8);
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
      for (short j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc.m[i * TN + j], w[i], v[j], acc.m[i * TN + j]);
    }
  }
  for (short i = 0; i < TM; ++i) {
    sum[i] = row_reduce(float2(sum[i], 0.0f), plus);
    if (at.x == 0) shared_sum[(ks * TM + i) * 8 + at.y] = sum[i];
  }
  if (KS > 1 && ks > 0) {
    for (short i = 0; i < TM * TN; ++i) partial[((ks - 1) * TM * TN + i) * 32 + lane] = acc.at(0, i);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ks > 0) return;
  for (short i = 0; i < TM; ++i) {
    float total = 0;
    for (short g = 0; g < KS; ++g) total += shared_sum[(g * TM + i) * 8 + at.y];
    const int row = row0 + i * 8 + at.y;
    if (row >= p.rows) return;
    for (short j = 0; j < TN; ++j) {
      float2 v = acc.at(i, j);
      for (short z = 0; z < KS - 1; ++z) v += partial[((z * TM + i) * TN + j) * 32 + lane];
      *reinterpret_cast<device vec<bf16, 2>*>(O + size_t(row) * p.dims + d0 + j * 8 + at.x) = vec<bf16, 2>(v / total);
    }
  }
}

#define PE_SIMD_VALUES(KS) \
  template [[host_name("pe_simd_values_" #KS)]] [[kernel]] decltype(pe_simd_values<KS>) pe_simd_values<KS>;
PE_SIMD_VALUES(1)
PE_SIMD_VALUES(2)
PE_SIMD_VALUES(4)
PE_SIMD_VALUES(8)
