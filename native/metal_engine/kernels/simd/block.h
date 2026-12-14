// simdgroup_matrix building blocks for GPUs without tensor units (Apple family 9 and earlier).
//
// Weights are stored in panels of 32 columns, [N / 32][K][32], so a simdgroup reads one contiguous run of memory for
// its whole K loop. Inputs stay bf16 in registers and accumulate in float32 through the same 8x8 multiply-accumulate,
// in the same K order, as MLX's steel GEMM, so one K run rounds exactly as MLX's does.
#pragma once
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../common.h"

constant short PANEL = 32;

// Lane -> (column, row) of the first of its two elements in an 8x8 matrix (column, column + 1).
METAL_FUNC short2 lane_coord(ushort lane) {
  const short quad = lane / 4;
  return short2((quad & 2) * 2 + (lane % 2) * 2, (quad & 4) + (lane / 2) % 4);
}

template <typename T>
METAL_FUNC simdgroup_matrix<T, 8, 8> load_frag(const device T* src) {
  simdgroup_matrix<T, 8, 8> m;
  reinterpret_cast<thread vec<T, 2>&>(m.thread_elements()) = *reinterpret_cast<const device vec<T, 2>*>(src);
  return m;
}

template <typename T>
METAL_FUNC simdgroup_matrix<T, 8, 8> load_frag(const threadgroup T* src) {
  simdgroup_matrix<T, 8, 8> m;
  reinterpret_cast<thread vec<T, 2>&>(m.thread_elements()) = *reinterpret_cast<const threadgroup vec<T, 2>*>(src);
  return m;
}

// TM x TN matrices of 8x8 floats: one simdgroup's output block.
template <short TM, short TN>
struct Block {
  simdgroup_matrix<float, 8, 8> m[TM * TN];
  METAL_FUNC thread float2& at(short i, short j) thread {
    return reinterpret_cast<thread float2&>(m[i * TN + j].thread_elements());
  }
  METAL_FUNC void clear() thread {
#pragma clang loop unroll(full)
    for (short i = 0; i < TM * TN; ++i) m[i] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
};

// acc += A[rows, k0:k1] @ B[k0:k1, 8 * TN columns of one panel]. Rows past the last one repeat it; their results are
// dropped. CLAMP = false leaves that out for blocks that lie inside A.
template <bool CLAMP, short TM, short TN, typename T>
METAL_FUNC void accumulate(thread Block<TM, TN>& acc, const device T* A, const device T* B, int lda, int k0, int k1,
                           int rows, short2 at) {
  const device T* a = A + at.x + (CLAMP ? 0 : at.y * lda);
  const device T* b = B + at.y * PANEL + at.x;
  int offset[TM];
  if (CLAMP) {
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) offset[i] = min(i * 8 + at.y, rows - 1) * lda;
  }
  for (int k = k0; k < k1; k += 8) {
    simdgroup_matrix<T, 8, 8> am[TM], bm[TN];
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) am[i] = load_frag(a + (CLAMP ? offset[i] : i * 8 * lda) + k);
#pragma clang loop unroll(full)
    for (short j = 0; j < TN; ++j) bm[j] = load_frag(b + size_t(k) * PANEL + j * 8);
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
      for (short j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc.m[i * TN + j], am[i], bm[j], acc.m[i * TN + j]);
    }
  }
}

// As above over K partitions [k0, k0 + size), ..., each summed on its own and then added in order: MLX's split-K.
template <bool CLAMP, short TM, short TN, typename T>
METAL_FUNC void accumulate_parts(thread Block<TM, TN>& acc, const device T* A, const device T* B, int lda, int K,
                                 int parts, int size, int rows, short2 at) {
  accumulate<CLAMP>(acc, A, B, lda, 0, parts > 1 ? size : K, rows, at);
  for (int z = 1; z < parts; ++z) {
    Block<TM, TN> part;
    part.clear();
    accumulate<CLAMP>(part, A, B, lda, z * size, z + 1 == parts ? K : (z + 1) * size, rows, at);
#pragma clang loop unroll(full)
    for (short i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
      for (short j = 0; j < TN; ++j) acc.at(i, j) += part.at(i, j);
    }
  }
}
