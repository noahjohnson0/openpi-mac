#!/usr/bin/env bash
# Time and score the standalone Metal engine against the MLX policy on one Mac:
#   1. kernel parity tests (tests/test_metal_engine.py, and tests/test_metal_engine_simd.py for GPUs without
#      tensor units);
#   2. interleaved official timing of the engine, the tuned BF16 MLX policy and, where the GPU has the tensor units
#      it needs, the tuned INT8 MLX control (two cameras, horizon 10, ten flow steps, LIBERO checkpoint, same
#      CPU-in/CPU-out boundary);
#   3. raw-action error of each against a saved FP32 reference (16 fixed inputs).
# Every timing record carries the timed process's peak and active device memory, physical footprint and
# weight versus working bytes.
# Usage: bash bench/metal_engine.sh [output-directory] [all|timing]
set -euo pipefail

out="${1:-results}"
stages="${2:-all}"
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
python="${OPENPI_MAC_BENCH_PYTHON:-.venv/bin/python}"
lock="$cache/gpu.lock"
calibration="${OPENPI_MAC_LIBERO_CALIBRATION:-.scratch/libero-calibration.safetensors}"
weights="$cache/pi05_libero_mlx_bf16"
fp32="${OPENPI_MAC_FP32_CHECKPOINT:-$cache/pi05_libero}"
reference=".scratch/metal-engine-libero-2-10-fp32.npz"

mkdir -p "$out" .scratch
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset MLX_ENABLE_TF32 LIBERO_MAX_TASKS LIBERO_TASK_IDS LIBERO_VIDEO_FULL
has_tensor_units="import sys; from openpi_mac.mlx_pi.prefill_quant import has_tensor_units; sys.exit(not has_tensor_units())"
tensor_units=0
if "$python" -c "$has_tensor_units"; then
    tensor_units=1
    [[ -f "$calibration" ]] || { echo "missing INT8 calibration: $calibration" >&2; exit 2; }
fi

bash native/metal_engine/build.sh
flock "$lock" "$python" -m pytest -q tests/test_metal_engine.py tests/test_metal_engine_simd.py

shape=(--cams 2 --horizon 10 --no-discrete-state-input)
bf16=(--tuned --expert-attention split-kv)
int8=("${bf16[@]}" --prefill-quant metal-int8 --prefill-calibration "$calibration")
printf -v common '%q ' --checkpoint "$weights" "${shape[@]}"
configs=("engine=${common}--engine metal" "mlx-bf16=${common}${bf16[*]}")
candidates=("--engine metal" "${bf16[*]}")
if ((tensor_units)); then
    configs+=("mlx-int8=${common}${int8[*]}")
    candidates+=("${int8[*]}")
fi
# Each run takes the GPU lock on its own, after waiting up to WAIT seconds for an idle machine.
"$python" -u bench/ab.py --official --wait-quiet "${WAIT:-900}" --rounds 3 --max-retries 200 --no-fidelity \
    --idle-before 4 --out "$out/metal_engine_timing.jsonl" \
    "${configs[@]}"

[[ "$stages" == timing ]] && exit 0

geometry=(--checkpoint "$fp32" "${shape[@]}" --reference-steps 10 --seeds 16)
if [[ ! -f "$reference" ]]; then
    flock "$lock" env MLX_ENABLE_TF32=0 "$python" -u bench/policy_accuracy.py "${geometry[@]}" \
        --out "$reference" --save-reference
fi
for flags in "${candidates[@]}"; do
    # shellcheck disable=SC2086
    flock "$lock" "$python" -u bench/policy_accuracy.py "${geometry[@]}" --candidate-checkpoint "$weights" \
        --reference "$reference" --out "$out/metal_engine_accuracy.jsonl" $flags
done
