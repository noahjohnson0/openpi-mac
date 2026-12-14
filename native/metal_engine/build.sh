#!/usr/bin/env bash
# Build the engine's kernel libraries and host library into native/metal_engine/build:
#   pi05.metallib       kernels for GPUs with tensor units (Apple family 10, M5)
#   pi05_simd.metallib  simdgroup_matrix kernels for the others, plus the kernels both paths share
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/build}"
# Fast math stays off: fused activations reproduce the rounding of MLX's bf16 graph bit for bit only
# without reassociation.
mkdir -p "$out/air/simd"
# The deployment target is fixed because the tensor kernels need 26.2: compiled for an older target, the default on
# a macOS 26 host, they build without a warning and return wrong results.
flags=(-std=metal4.0 -mmacosx-version-min=26.2 -O3 -fno-fast-math ${PE_METAL_FLAGS:-}
       -I "$here/kernels" -I "$here/kernels/vendor")
compile() {  # source, object
    xcrun -sdk macosx metal "${flags[@]}" -c "$1" -o "$2"
}
airs=()
for src in "$here"/kernels/*.metal; do
    air="$out/air/$(basename "${src%.metal}").air"
    compile "$src" "$air"
    airs+=("$air")
done
xcrun -sdk macosx metallib "${airs[@]}" -o "$out/pi05.metallib"
simd_airs=("$out"/air/{norms,rope,util,vision}.air)
for src in "$here"/kernels/simd/*.metal; do
    air="$out/air/simd/$(basename "${src%.metal}").air"
    compile "$src" "$air"
    simd_airs+=("$air")
done
xcrun -sdk macosx metallib "${simd_airs[@]}" -o "$out/pi05_simd.metallib"
clang++ -std=c++20 -O2 -fobjc-arc -shared -fPIC "$here/host/engine.mm" \
    -framework Metal -framework Foundation -o "$out/libpi05engine.dylib"
rm -rf "$out/air"
echo "built $out/{pi05.metallib,pi05_simd.metallib,libpi05engine.dylib}"
