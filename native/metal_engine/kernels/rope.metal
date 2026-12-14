// Rotary position embedding in place, as mx.fast.rope (non-traditional: dims d and d + head_dim/2 rotate
// together, theta = position * 2^(-d / (head_dim/2) * log2(base))). x is [rows, heads * head_dim] with
// row stride ld; row r has position offset + r.
#include "common.h"

[[kernel]] void pe_rope(device bf16* x [[buffer(0)]], constant int& ld [[buffer(1)]],
                        constant int& head_dim [[buffer(2)]], constant int& offset [[buffer(3)]],
                        constant float& log2_base [[buffer(4)]], uint3 pos [[thread_position_in_grid]]) {
  const int hd2 = head_dim / 2;
  const int d = int(pos.x), head = int(pos.y), row = int(pos.z);
  if (d >= hd2) return;
  device bf16* p = x + int64_t(row) * ld + head * head_dim;
  const float inv_freq = metal::exp2(-(float(d) / float(hd2)) * log2_base);
  const float theta = float(offset + row) * inv_freq;
  const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
  const float x1 = float(p[d]), x2 = float(p[d + hd2]);
  p[d] = bf16(x1 * cs - x2 * sn);
  p[d + hd2] = bf16(x1 * sn + x2 * cs);
}
