// Small utility kernels: used by tests and by the host-overhead microbenchmark.
#include "common.h"

// out[i] = in[i] * scale, one thread per element.
[[kernel]] void pe_scale(const device bf16* in [[buffer(0)]], device bf16* out [[buffer(1)]],
                         constant float& scale [[buffer(2)]], constant uint& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = bf16(float(in[i]) * scale);
}

#include "activations.h"

// table[bits] = gelu_approx of the bf16 value with those bits (inputs of gelu_lookup).
[[kernel]] void pe_gelu_table(device bf16* table [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  table[i] = bf16(gelu_approx_bf16(float(as_type<bf16>(ushort(i)))));
}

// Read every `stride` bytes of [offset, offset + bytes) so the range is in the system-level cache when the
// next kernel needs it. `sink` is written only for a sum that 32-bit reads practically never produce.
[[kernel]] void pe_prefetch(const device uint* data [[buffer(0)]], device uint* sink [[buffer(1)]],
                            constant uint& words [[buffer(2)]], constant uint& stride_words [[buffer(3)]],
                            constant uint& reads [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint acc = 0;
  for (uint r = 0; r < reads; ++r) {
    const uint at = (i * reads + r) * stride_words;
    if (at < words) acc |= data[at];
  }
  if (acc == 0x7fc1a55au) sink[0] = acc;
}

// out[i] = gelu_approx(g[i]) * u[i] with the MLX rounding sequence (activation tests).
[[kernel]] void pe_gelu_mul(const device bf16* g [[buffer(0)]], const device bf16* u [[buffer(1)]],
                            device bf16* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = bf16(gelu_mul_bf16(float(g[i]), float(u[i])));
}
