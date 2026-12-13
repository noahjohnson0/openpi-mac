// SigLIP pieces without a GEMM: the patch embedding (float32, as the checkpoint keeps it) and the copy that
// drops the zero padding of 72-wide attention heads.
#include "common.h"

#pragma clang fp contract(off)

struct PatchDims {
  int size, patch, channels, width, grid_w;
};

// pixels [images, size, size, channels] float32, w [patch, patch, channels, width] (transposed so a
// simdgroup reads consecutive output channels), bias [width], pos [patches, width];
// out [images * patches, width] bf16. A threadgroup stages PATCHES patches in threadgroup memory; each
// thread owns one output channel of all of them and sums in (y, x, channel) order.
constant constexpr int PATCHES = 8;
constant constexpr int MAX_ROW = 14 * 14 * 3;

[[kernel]] void pe_patch_embed(const device float* pixels [[buffer(0)]], const device float* w [[buffer(1)]],
                               const device float* bias [[buffer(2)]], const device float* pos [[buffer(3)]],
                               device bf16* out [[buffer(4)]], constant PatchDims& d [[buffer(5)]],
                               uint3 tg [[threadgroup_position_in_grid]], uint3 lid3 [[thread_position_in_threadgroup]],
                               uint3 tg_size [[threads_per_threadgroup]]) {
  threadgroup float tile[PATCHES * MAX_ROW];
  const uint lid = lid3.x, threads = tg_size.x;
  const int c = int(tg.x * threads + lid), p0 = int(tg.y) * PATCHES, img = int(tg.z);
  const int row_len = d.patch * d.channels, len = d.patch * row_len;
  const int patches = d.grid_w * d.grid_w;
  for (int e = int(lid); e < PATCHES * len; e += int(threads)) {
    const int j = e / len, i = e % len, p = p0 + j;
    const int y = i / row_len, x = i % row_len;
    const int py = p / d.grid_w, px = p % d.grid_w;
    tile[e] = p < patches ? pixels[(size_t(img) * d.size * d.size + size_t(py * d.patch + y) * d.size + px * d.patch) *
                                       d.channels + x]
                          : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= d.width) return;
  float acc[PATCHES] = {0.0f};
  for (int i = 0; i < len; ++i) {
    const float wi = w[size_t(i) * d.width + c];
    for (int j = 0; j < PATCHES; ++j) acc[j] = fma(tile[j * len + i], wi, acc[j]);
  }
  for (int j = 0; j < PATCHES; ++j) {
    const int p = p0 + j;
    if (p >= patches) break;
    const float with_bias = acc[j] + bias[c];
    out[(size_t(img) * patches + p) * d.width + c] = bf16(with_bias + pos[size_t(p) * d.width + c]);
  }
}

[[kernel]] void pe_unpad_heads(const device bf16* src [[buffer(0)]], device bf16* dst [[buffer(1)]],
                               constant int& padded [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                               uint3 lid [[thread_position_in_threadgroup]],
                               uint3 tg_size [[threads_per_threadgroup]], uint3 groups [[threadgroups_per_grid]]) {
  const int head = int(tg.x), row = int(tg.y), hd = int(tg_size.x), heads = int(groups.x), lane = int(lid.x);
  dst[(size_t(row) * heads + head) * hd + lane] = src[(size_t(row) * heads + head) * padded + lane];
}
