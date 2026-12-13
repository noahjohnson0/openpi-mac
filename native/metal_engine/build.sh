#!/usr/bin/env bash
# Build the engine's kernel library and host library into native/metal_engine/build.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/build}"
# Fast math stays off: fused activations reproduce the rounding of MLX's bf16 graph bit for bit only
# without reassociation (checked over every finite bf16 input).
mkdir -p "$out/air"
flags=(-std=metal4.0 -O3 -fno-fast-math ${PE_METAL_FLAGS:-} -I "$here/kernels" -I "$here/kernels/vendor")
airs=()
for src in "$here"/kernels/*.metal; do
    air="$out/air/$(basename "${src%.metal}").air"
    xcrun -sdk macosx metal "${flags[@]}" -c "$src" -o "$air"
    airs+=("$air")
done
xcrun -sdk macosx metallib "${airs[@]}" -o "$out/pi05.metallib"
clang++ -std=c++20 -O2 -fobjc-arc -shared -fPIC "$here/host/engine.mm" \
    -framework Metal -framework Foundation -o "$out/libpi05engine.dylib"
rm -rf "$out/air"
echo "built $out/pi05.metallib $out/libpi05engine.dylib"
