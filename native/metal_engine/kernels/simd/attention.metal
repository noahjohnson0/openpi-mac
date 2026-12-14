// SigLIP attention without tensor units: MLX's steel attention kernel (vendored, MIT) for heads of 72.
#include "../common.h"

// The numeric limits MLX's attention kernels use (from MLX utils.h).
template <typename U>
struct Limits;
template <>
struct Limits<float> {
  static constexpr constant float max = metal::numeric_limits<float>::infinity();
  static constexpr constant float min = -metal::numeric_limits<float>::infinity();
  static constexpr constant float finite_max = metal::numeric_limits<float>::max();
  static constexpr constant float finite_min = -metal::numeric_limits<float>::max();
};

#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

template [[host_name("pe_simd_attention_72")]] [[kernel]] decltype(attention<bf16, 32, 32, 72, 72, 4, 1, bf16, float>)
    attention<bf16, 32, 32, 72, 72, 4, 1, bf16, float>;
