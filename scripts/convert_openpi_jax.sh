#!/usr/bin/env bash
# Convert an openpi JAX/orbax checkpoint (e.g. gs://openpi-assets/checkpoints/pi05_libero, fetched with
# scripts/fetch_openpi_assets.py) to openpi's PyTorch safetensors on macOS, with upstream
# examples/convert_jax_model_to_pytorch.py.
#
# The upstream openpi environment requires CUDA on macOS (jax[cuda12] pulls jax-cuda12-plugin, Linux-only wheels), so this
# builds a separate CPU env from the submodule uv.lock with the CUDA/NVIDIA packages dropped (jax 0.5.3 CPU,
# flax 0.10.2, orbax-checkpoint 0.11.13, torch 2.7.1, transformers 4.53.2 + openpi's transformers_replace),
# and runs openpi from the source tree via PYTHONPATH. The upstream converter copies assets only from
# <checkpoint>/../assets, so <checkpoint>/assets (norm_stats.json) is copied here.
#
#   bash scripts/convert_openpi_jax.sh CHECKPOINT_DIR CONFIG_NAME OUTPUT_DIR [float32|bfloat16] [ENV_DIR]
#   bash scripts/convert_openpi_jax.sh ~/.cache/openpi-mac/pi05_libero_jax pi05_libero ~/.cache/openpi-mac/pi05_libero
#
# The checkpoint path must contain "pi05" for pi0.5 models (the converter branches on the path).
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,15p "$0"; exit 2; }
CKPT=$(cd "$1" && pwd); CONFIG=$2; OUT=$3; PRECISION=${4:-float32}
MAC_DIR=$(cd "$(dirname "$0")/.." && pwd); ROOT="$MAC_DIR/third_party/openpi"
ENV=${5:-$MAC_DIR/.scratch/venv-openpi-jax}
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH

# Reject aliases, ancestors and descendants before the upstream converter writes anything.
python3 - "$CKPT" "$OUT" <<'PYTHON'
from pathlib import Path
import sys
source, destination = (Path(p).resolve() for p in sys.argv[1:])
if source == destination or source in destination.parents or destination in source.parents:
    raise SystemExit("checkpoint and output must be separate directories")
PYTHON
if [ -e "$OUT" ]; then
  echo "output already exists: $OUT" >&2
  exit 1
fi
mkdir -p "$(dirname "$OUT")"
STAGE=$(mktemp -d "$(dirname "$OUT")/.openpi-convert.XXXXXXXX")
trap 'rm -r "$STAGE"' EXIT

if [ ! -f "$ENV/.openpi-ready" ]; then
  [ -x "$ENV/bin/python" ] || uv venv -q -p 3.11 "$ENV"
  REQ="$ENV/requirements-macos.txt"
  (cd "$ROOT" && uv export --frozen --no-hashes --no-dev --no-emit-project --no-emit-workspace -o "$REQ.all" >/dev/null)
  grep -vE '^(jax-cuda12|nvidia-)' "$REQ.all" > "$REQ"
  VIRTUAL_ENV="$ENV" uv pip install -q -r "$REQ"
  cp -r "$ROOT/src/openpi/models_pytorch/transformers_replace/"* "$ENV/lib/python3.11/site-packages/transformers/"
  touch "$ENV/.openpi-ready"
fi

export PYTHONPATH="$ROOT/src:$ROOT/packages/openpi-client/src" JAX_PLATFORMS=cpu
"$ENV/bin/python" "$ROOT/examples/convert_jax_model_to_pytorch.py" \
  --checkpoint_dir "$CKPT" --config_name "$CONFIG" --output_path "$STAGE/model" --precision "$PRECISION"
if [ -d "$CKPT/assets" ]; then
  [ ! -d "$STAGE/model/assets" ] || rm -r "$STAGE/model/assets"
  cp -R "$CKPT/assets" "$STAGE/model/assets"
fi

# Check that the staged file contains the action expert before publishing.
"$ENV/bin/python" - "$STAGE/model/model.safetensors" "$CONFIG" <<'EOF'
import json
from pathlib import Path
import sys
from safetensors import safe_open
keys = list(safe_open(sys.argv[1], "pt").keys())
assert any(k.startswith("paligemma_with_expert.gemma_expert.") for k in keys), "no action expert tensors"
config = Path(sys.argv[1]).with_name("config.json")
metadata = json.loads(config.read_text())
metadata["training_config"] = sys.argv[2]
config.write_text(json.dumps(metadata, indent=2) + "\n")
print(f"ok: {len(keys)} tensors in {sys.argv[1]}")
EOF
python3 - "$STAGE/model" "$OUT" <<'PYTHON'
import os
import sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
if dst.exists():
    raise SystemExit(f"output already exists: {dst}")
os.rename(src, dst)
PYTHON
ls "$OUT"
