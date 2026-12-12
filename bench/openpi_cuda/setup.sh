#!/usr/bin/env bash
# Prepare a fresh Ubuntu CUDA box to time official openpi (JAX) LoRA training.
# Usage: bash setup.sh [workdir]   (default: $HOME/bench)
# Installs uv, clones openpi at the pinned commit, syncs its locked environment and
# downloads the pi05_base checkpoint into openpi's cache.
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
# Fetch the checkpoint through openpi's own downloader (public GCS bucket).
.venv/bin/python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params'))"
.venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"
