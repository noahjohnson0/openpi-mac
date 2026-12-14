#!/usr/bin/env bash
# A/B each Metal engine option (src/openpi_mac/metal_engine/options.py) on its own against the engine without it:
# official, interleaved, two cameras, horizon 10, ten flow steps, LIBERO checkpoint.
# Usage: bash bench/metal_engine_options.sh RECORDS.jsonl NAME=VALUE [NAME=VALUE ...]
# Env: ROUNDS (default 3), BASE (options both sides share, space separated), RETRIES (default 200), WAIT (seconds
# to wait for an idle machine before each run, default 900). Each run takes the GPU lock on its own.
set -euo pipefail

out="$1"; shift
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
python="${OPENPI_MAC_BENCH_PYTHON:-.venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$out")"
bash native/metal_engine/build.sh

common="--checkpoint $cache/pi05_libero_mlx_bf16 --cams 2 --horizon 10 --no-discrete-state-input --engine metal"
for option in ${BASE:-}; do common+=" --engine-option $option"; done
configs=("base=$common")
for option in "$@"; do configs+=("${option//[=+.]/-}=$common --engine-option $option"); done
"$python" -u bench/ab.py --official --wait-quiet "${WAIT:-900}" --rounds "${ROUNDS:-3}" \
    --max-retries "${RETRIES:-200}" --no-fidelity --idle-before 4 --out "$out" "${configs[@]}"
