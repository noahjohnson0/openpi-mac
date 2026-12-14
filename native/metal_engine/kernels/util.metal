// Small utility kernels: used by tests and by the host-overhead microbenchmark.
#include "common.h"

// out[i] = in[i] * scale, one thread per element.
[[kernel]] void pe_scale(const device bf16* in [[buffer(0)]], device bf16* out [[buffer(1)]],
                         constant float& scale [[buffer(2)]], constant uint& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = bf16(float(in[i]) * scale);
}

#include "activations.h"

// out[i] = gelu_approx(g[i]) * u[i] with the MLX rounding sequence (activation tests).
[[kernel]] void pe_gelu_mul(const device bf16* g [[buffer(0)]], const device bf16* u [[buffer(1)]],
                            device bf16* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = bf16(gelu_mul_bf16(float(g[i]), float(u[i])));
}
