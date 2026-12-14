// The SigLIP patch embedding (float32, as the checkpoint keeps it).
#include "common.h"

#pragma clang fp contract(off)

struct PatchDims {
  int size, patch, channels, width, grid_w;
};

// pixels [images, size, size, channels] float32, w [patch, patch, channels, width] (transposed so a
// simdgroup reads consecutive output channels), bias [width], pos [patches, width];
// out [images * patches, width] bf16. Each thread owns one output channel of PATCHES patches and sums in
// (y, x, channel) order. Pixels pass through threadgroup memory CHUNK values at a time: more patches per
// threadgroup mean fewer passes over the weights, which otherwise bound this kernel.
constant constexpr int PATCHES = 32;
constant constexpr int CHUNK = 196;

[[kernel]] void pe_patch_embed(const device float* pixels [[buffer(0)]], const device float* w [[buffer(1)]],
                               const device float* bias [[buffer(2)]], const device float* pos [[buffer(3)]],
                               device bf16* out [[buffer(4)]], constant PatchDims& d [[buffer(5)]],
                               uint3 tg [[threadgroup_position_in_grid]], uint3 lid3 [[thread_position_in_threadgroup]],
                               uint3 tg_size [[threads_per_threadgroup]]) {
  constexpr int QUADS = PATCHES / 4;
  threadgroup float4 tile[CHUNK * QUADS];  // [CHUNK][PATCHES]
  const int lid = int(lid3.x), threads = int(tg_size.x);
  const int c = int(tg.x) * threads + lid, p0 = int(tg.y) * PATCHES, img = int(tg.z);
  const int row_len = d.patch * d.channels, len = d.patch * row_len;
  const int patches = d.grid_w * d.grid_w;
  const device float* image = pixels + size_t(img) * d.size * d.size * d.channels;
  float4 sums[QUADS];
  for (int j = 0; j < QUADS; ++j) sums[j] = float4(0.0f);
  for (int start = 0; start < len; start += CHUNK) {
    const int count = min(CHUNK, len - start);
    for (int e = lid; e < count * QUADS; e += threads) {
      const int i = start + e / QUADS, first = p0 + (e % QUADS) * 4;
      const int y = i / row_len, x = i % row_len;
      float4 v;
      for (int j = 0; j < 4; ++j) {
        const int p = first + j, py = p / d.grid_w, px = p % d.grid_w;
        v[j] = p < patches ? image[(size_t(py * d.patch + y) * d.size + px * d.patch) * d.channels + x] : 0.0f;
      }
      tile[e] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c < d.width) {
      for (int i = 0; i < count; ++i) {
        const float4 wi = float4(w[size_t(start + i) * d.width + c]);
        for (int j = 0; j < QUADS; ++j) sums[j] = fma(tile[i * QUADS + j], wi, sums[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (c >= d.width) return;
  for (int j = 0; j < PATCHES; ++j) {
    const int p = p0 + j;
    if (p >= patches) break;
    const float with_bias = sums[j / 4][j % 4] + bias[c];
    out[(size_t(img) * patches + p) * d.width + c] = bf16(with_bias + pos[size_t(p) * d.width + c]);
  }
}
