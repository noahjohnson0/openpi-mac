#!/usr/bin/env bash
# Headline benchmarks (pi0.5, 10 steps, 3 cams): MLX vs PyTorch MPS, then a cold re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY bench/run.py mlx --tag headline
$PY bench/run.py mlx --fuse --quant expert:8 --tag headline
$PY bench/run.py mlx --cams 1 --fuse --quant expert:8 --tag headline
$PY bench/run.py mlx --steps 5 --fuse --quant expert:8 --tag headline
$PY bench/run.py mps --attn sdpa --tag headline
$PY bench/run.py mps --attn eager --tag headline
$PY bench/run.py mlx --idle-before 120 --tag cold
