#!/usr/bin/env bash
# Prepare a fresh Ubuntu CUDA box to time official openpi (JAX) training or inference.
# Usage: [CHECKPOINTS="pi05_base pi05_libero"] bash setup.sh [workdir]   (default: $HOME/bench, pi05_base)
# Installs uv, clones openpi at the pinned commit, syncs its locked environment and
# downloads the requested checkpoints into openpi's cache.
set -euo pipefail
OPENPI_REV=215abfb217dbac7d5f1273282331b9b1866c0479
work="${1:-$HOME/bench}"
mkdir -p "$work"
cd "$work"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git git-lfs curl ca-certificates build-essential clang ffmpeg \
    libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libswscale-dev libswresample-dev \
    libavfilter-dev pkg-config >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -d openpi ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone -q --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
fi
cd openpi
git checkout -q "$OPENPI_REV"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
# Fetch checkpoints through openpi's own downloader (public GCS bucket). Training reads only
# pi05_base's params; inference loads pi05_libero's params and its norm-stat assets.
for ckpt in ${CHECKPOINTS:-pi05_base}; do
    path="gs://openpi-assets/checkpoints/$ckpt"
    [ "$ckpt" = pi05_base ] && path="$path/params"
    .venv/bin/python -c "import sys; from openpi.shared import download; print(download.maybe_download(sys.argv[1]))" "$path"
done
.venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"
