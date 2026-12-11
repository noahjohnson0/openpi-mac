#!/usr/bin/env bash
# Install the optional PyTorch side of openpi-mac (MPS model, fp32 reference dumps, parity
# tests) into .venv, including openpi's patched transformers files
# (src/openpi/models_pytorch/transformers_replace), which openpi's PyTorch pi0 requires.
# Rerun after any `uv sync`, which restores the stock transformers files.
set -euo pipefail
MAC="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MAC"
uv sync --extra torch --extra bench
SITE="$(uv run python -c 'import transformers, os; print(os.path.dirname(transformers.__file__))')"
cp -r third_party/openpi/src/openpi/models_pytorch/transformers_replace/* "$SITE/"
uv run python -c 'from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print("transformers_replace OK")'
