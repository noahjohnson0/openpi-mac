#!/usr/bin/env bash
# Builds the LIBERO benchmark client environment on macOS arm64 and checks it end to end.
#
# What it does (idempotent; safe to re-run):
#   1. initialises the third_party/libero submodule if needed;
#   2. creates a Python 3.8 venv (default .venv-libero in this repository) with uv;
#   3. installs examples/libero/requirements.txt with the macOS arm64 substitutions listed
#      below, LIBERO's runtime dependencies and packages/openpi-client;
#   4. puts third_party/libero on the venv's path (upstream exports PYTHONPATH for this);
#   5. writes LIBERO's config file non-interactively (LIBERO otherwise prompts on first import);
#   6. installs an arm64 ffmpeg for imageio (the pinned imageio-ffmpeg 0.5.1 ships none);
#   7. verification: starts scripts/libero_stub_server.py and runs one libero_spatial
#      episode through the unmodified examples/libero/main.py (via scripts/libero_main_mac.py,
#      which renders with MuJoCo's CGL offscreen context), then checks the episode video.
#
# Deviations from upstream pins (examples/libero/requirements.txt), all for macOS arm64:
#   torch==1.11.0+cu113 -> torch==1.11.0 (PyPI arm64 wheel); torchvision/torchaudio dropped
#     (not imported by main.py or the LIBERO benchmark/env code).
#   numba 0.53.1 / llvmlite 0.36.0 -> 0.58.1 / 0.41.1 (no arm64 wheels; the sdist needs llvm-config).
#   evdev, python-xlib dropped (Linux-only input backends of pynput).
#   pyobjc-core==10.3.2 added (pynput's macOS backend; otherwise 11.1 is picked and fails to build on 3.8).
#   From third_party/libero/requirements.txt only the runtime packages are installed (bddl, gym,
#     easydict, cloudpickle, future); hydra-core, wandb, transformers, robomimic, einops and thop are
#     training-only.
#
# Usage:   bash scripts/libero_env.sh
# Env:     LIBERO_VENV=<dir>       venv location (default .venv-libero)
#          SKIP_VERIFY=1           build only
#          LIBERO_GPU_LOCK=<file>  lock held while simulating (default ~/.cache/openpi-mac/gpu.lock)
# Run an evaluation afterwards (policy server listening on port 8000):
#   .venv-libero/bin/python scripts/libero_main_mac.py --args.task-suite-name libero_spatial
set -euo pipefail

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$HERE/third_party/openpi"  # upstream openpi, pinned as a git submodule
VENV="${LIBERO_VENV:-$HERE/.venv-libero}"
PY="$VENV/bin/python"
LOCK="${LIBERO_GPU_LOCK:-$HOME/.cache/openpi-mac/gpu.lock}"
FFMPEG_WHEEL_VERSION=0.6.0
[[ -f "$REPO/examples/libero/main.py" ]] || git -C "$HERE" submodule update --init third_party/openpi
cd "$REPO"

[[ "$(uname -s)/$(uname -m)" == "Darwin/arm64" ]] || { echo "error: needs macOS arm64" >&2; exit 1; }
command -v uv >/dev/null || { echo "error: uv not found (https://docs.astral.sh/uv/)" >&2; exit 1; }

echo "== submodule"
if [[ ! -f third_party/libero/libero/libero/__init__.py ]]; then
  git submodule update --init third_party/libero
fi

echo "== venv $VENV"
[[ -x "$PY" ]] || uv venv --python 3.8 "$VENV"

echo "== requirements"
REQ="$VENV/requirements-macos.txt"
{
  grep -vE '^[[:space:]]*(#|$)' examples/libero/requirements.txt \
    | grep -vE '^(torch|torchvision|torchaudio|evdev|python-xlib)==' \
    | sed -e 's/^numba==.*/numba==0.58.1/' -e 's/^llvmlite==.*/llvmlite==0.41.1/'
  cat <<'EOF'
torch==1.11.0
pyobjc-core==10.3.2
bddl==1.0.1
gym==0.25.2
easydict==1.9
cloudpickle==2.1.0
future==0.18.2
EOF
} > "$REQ"
uv pip install --python "$PY" -q -r "$REQ" -e packages/openpi-client

echo "== libero path + config"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$REPO/third_party/libero" > "$SITE/libero-src.pth"
CFG_DIR="$VENV/libero-config"
ROOT="$REPO/third_party/libero/libero/libero"
mkdir -p "$CFG_DIR"
cat > "$CFG_DIR/config.yaml" <<EOF
assets: $ROOT/assets
bddl_files: $ROOT/bddl_files
benchmark_root: $ROOT
datasets: $ROOT/../datasets
init_states: $ROOT/init_files
EOF

echo "== ffmpeg"
if [[ ! -x "$VENV/bin/ffmpeg" ]]; then
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  URL="$(curl -fsSL "https://pypi.org/pypi/imageio-ffmpeg/$FFMPEG_WHEEL_VERSION/json" \
    | "$PY" -I -c 'import json,sys; print([f["url"] for f in json.load(sys.stdin)["urls"] if "macosx_11_0_arm64" in f["filename"]][0])')"
  curl -fsSL -o "$TMP/w.whl" "$URL"
  "$PY" -I - "$TMP/w.whl" "$VENV/bin/ffmpeg" <<'EOF'
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
name = next(n for n in z.namelist() if n.startswith("imageio_ffmpeg/binaries/ffmpeg-"))
with open(sys.argv[2], "wb") as f:
    f.write(z.read(name))
os.chmod(sys.argv[2], 0o755)
EOF
  rm -rf "$TMP"
  trap - EXIT
fi
"$VENV/bin/ffmpeg" -version | head -1

echo "== import check"
LIBERO_CONFIG_PATH="$CFG_DIR" MUJOCO_GL=cgl "$PY" - <<'EOF'
# robosuite itself is imported only through scripts/libero_main_mac.py, which installs the CGL context.
from importlib.metadata import version
import mujoco, mujoco.cgl, torch, numba, openpi_client
from libero.libero import benchmark
print("mujoco", mujoco.__version__, "robosuite", version("robosuite"), "torch", torch.__version__,
      "numba", numba.__version__, "libero_spatial tasks", benchmark.get_benchmark_dict()["libero_spatial"]().n_tasks)
EOF

[[ "${SKIP_VERIFY:-0}" == "1" ]] && { echo "== built (verification skipped)"; exit 0; }

echo "== verify: one stub episode (libero_spatial task 0)"
command -v flock >/dev/null || { echo "error: flock not found (brew install flock)" >&2; exit 1; }
mkdir -p "$(dirname "$LOCK")"
OUT="$HERE/.scratch/libero-verify"
rm -rf "$OUT"
mkdir -p "$OUT"
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
"$PY" "$HERE/scripts/libero_stub_server.py" --port "$PORT" --mode gripper > "$OUT/stub.log" 2>&1 &
STUB=$!
trap 'kill "$STUB" 2>/dev/null || true' EXIT
TIMEOUT=(); command -v timeout >/dev/null && TIMEOUT=(timeout 900)
LIBERO_MAX_TASKS=1 flock "$LOCK" ${TIMEOUT[@]+"${TIMEOUT[@]}"} "$PY" "$HERE/scripts/libero_main_mac.py" \
  --args.host 127.0.0.1 --args.port "$PORT" --args.num-trials-per-task 1 \
  --args.video-out-path "$OUT/videos" > "$OUT/run.log" 2>&1 || { tail -30 "$OUT/run.log" >&2; exit 1; }
grep -q "Total episodes: 1" "$OUT/run.log" || { tail -30 "$OUT/run.log" >&2; exit 1; }
VIDEO="$(ls "$OUT"/videos/*.mp4)"
FRAMES="$(IMAGEIO_FFMPEG_EXE="$VENV/bin/ffmpeg" "$PY" -c 'import sys, imageio; print(len(imageio.mimread(sys.argv[1], memtest=False)))' "$VIDEO")"
grep "timing:" "$OUT/run.log"
echo "video: $VIDEO ($FRAMES frames)"
[[ "${FRAMES:-0}" -gt 100 ]] || { echo "error: video has too few frames" >&2; exit 1; }
echo "== OK"
