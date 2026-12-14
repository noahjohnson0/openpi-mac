// Shared definitions for the π0.5 Metal engine kernels.
#pragma once
#include <metal_stdlib>
using namespace metal;

typedef bfloat bf16;

// Round a float to bf16 and back, as MLX does after every bf16 operation.
inline float rbf(float x) { return float(bf16(x)); }
