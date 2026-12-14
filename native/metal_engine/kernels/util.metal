// Small utility kernels: the GELU table and a scaling kernel for tests and the host-overhead microbenchmark.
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
