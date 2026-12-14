// Activations evaluated with the rounding sequence of MLX's bf16 graph, so fused kernels reproduce it.
#pragma once
#include "common.h"

constant int gelu_variant [[function_constant(310)]];
constant bool gelu_variant_set = is_function_constant_defined(gelu_variant);

// MLX 0.32 nn.gelu_approx: t = clip(x, -10, 10); u = 1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t**3));
// out = 0.5 * x * u + 0.5 * t * (u - u), every op rounded to bf16.
inline float gelu_approx_bf16(float x) {
  const float c0 = rbf(0.044715f), c1 = rbf(0.7978845608028654f);
  const int v = gelu_variant_set ? gelu_variant : 0;
  const float t = clamp(x, -10.0f, 10.0f);
  const float cube = (v == 2) ? rbf(rbf(t * t) * t) : (v == 1) ? rbf(precise::pow(t, 3.0f)) : rbf(metal::pow(t, 3.0f));
  const float inner = rbf(c1 * rbf(t + rbf(c0 * cube)));
  const float u = rbf(1.0f + ((v == 3) ? rbf(metal::tanh(inner)) : rbf(precise::tanh(inner))));
  return rbf(rbf(rbf(0.5f * x) * u) + rbf(rbf(0.5f * t) * rbf(u - u)));
}

// gelu(bf16(g)) * bf16(u) from float accumulators.
inline float gelu_mul_bf16(float g, float u) { return rbf(gelu_approx_bf16(rbf(g)) * rbf(u)); }

// The same two functions through a table of gelu_approx_bf16 over all 65536 bf16 inputs
// (pe_gelu_table), selected by function constant 311. The results are identical by construction.
constant bool gelu_table_c [[function_constant(311)]];
constant bool use_gelu_table = is_function_constant_defined(gelu_table_c) && gelu_table_c;

inline float gelu_lookup(const device bf16* table, float x) { return float(table[as_type<ushort>(bf16(x))]); }
