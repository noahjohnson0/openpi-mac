#!/usr/bin/env bash
# Compare one inference lever at a time on the Mac Studio.
set -euo pipefail

study="${1:?usage: bash bench/speed_next.sh prune|down|expert|gates|candidate [output-directory] [candidate flags]}"
out="${2:-.scratch/speed-next}"
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
python="${OPENPI_MAC_BENCH_PYTHON:-.venv/bin/python}"
lock="$cache/gpu.lock"
case "$study" in
    prune|down|expert|gates|candidate) ;;
    *) printf 'Unknown study: %s\n' "$study" >&2; exit 2 ;;
esac

mkdir -p "$out"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset MLX_ENABLE_TF32 LIBERO_MAX_TASKS LIBERO_TASK_IDS LIBERO_VIDEO_FULL

if [[ ( "$study" == expert || "$study" == candidate ) && -n "${OPENPI_MAC_OMLX_SOURCE:-}" ]]; then
    export PYTHONPATH="$PYTHONPATH:$OPENPI_MAC_OMLX_SOURCE"
    OPENPI_MAC_OMLX_REVISION="$(git -C "$OPENPI_MAC_OMLX_SOURCE" rev-parse HEAD)"
    export OPENPI_MAC_OMLX_REVISION
fi

run_timing() {
    local shape="$1"
    shift
    flock "$lock" "$python" -u bench/ab.py --lock-held --official --rounds 3 --max-retries 48 \
        --no-fidelity --idle-before 4 --out "$out/$study-$shape-timing.jsonl" "$@"
}

run_accuracy() {
    local shape="$1" full="$2" weights="$3" cams="$4" horizon="$5" discrete="$6"
    shift 6
    local ref="$out/$study-$shape-fp32.npz"
    local geometry=(--checkpoint "$full" --cams "$cams" --horizon "$horizon" "$discrete"
                    --reference-steps 10 --seeds 16)
    flock "$lock" env MLX_ENABLE_TF32=0 "$python" -u bench/policy_accuracy.py "${geometry[@]}" \
        --out "$ref" --save-reference
    local entry
    for entry in "$@"; do
        local variant_flags=()
        read -r -a variant_flags <<< "${entry#*=}"
        flock "$lock" "$python" -u bench/policy_accuracy.py "${geometry[@]}" \
            --candidate-checkpoint "$weights" --reference "$ref" --out "$out/$study-$shape-accuracy.jsonl" \
            "${score_flags[@]}" ${variant_flags[@]+"${variant_flags[@]}"}
    done
}

run_shape() {
    local cams="$1" horizon="$2" name="$3"
    shift 3
    local extra=("$@")
    local layout=split-kv mode=metal-int8 discrete=--no-discrete-state-input
    if [[ "$horizon" == 50 ]]; then
        layout=packed
        mode=metal-int8-selective
        discrete=--discrete-state-input
    fi
    local full="$cache/pi05_$name" weights="$cache/pi05_${name}_mlx_bf16"
    local score_flags=(--steps 10 --tuned --expert-attention "$layout" --prefill-quant "$mode"
                       --prefill-calibration ".scratch/$name-calibration.safetensors")
    local common
    printf -v common '%q ' --checkpoint "$weights" --cams "$cams" --horizon "$horizon" "$discrete" "${score_flags[@]}"
    local timing_cases=("control=$common") entry
    for entry in "${extra[@]}"; do
        timing_cases+=("${entry%%=*}=$common${entry#*=}")
    done
    run_timing "$cams-$horizon" "${timing_cases[@]}"
    run_accuracy "$cams-$horizon" "$full" "$weights" "$cams" "$horizon" "$discrete" control= "${extra[@]}"
}

run_gate() {
    local tag="$1"
    shift
    flock "$lock" "$python" -u bench/libero_eval.py --checkpoint "$cache/pi05_libero_mlx_bf16" \
        --norm-stats "$cache/pi05_libero_jax/assets" --suites libero_10 --trials 50 \
        --steps 10 --seed 0 --parallel 1 --port 18743 --tuned --expert-attention split-kv \
        --prefill-quant metal-int8 --prefill-calibration .scratch/libero-calibration.safetensors \
        --out "$out/rollout-logs" --records "$out/rollouts.jsonl" --tag "$tag" "$@"
}

case "$study" in
    prune)
        run_shape 2 10 libero "keep75=--image-keep-ratio 0.75" "keep50=--image-keep-ratio 0.5" \
            "keep25=--image-keep-ratio 0.25"
        ;;
    down)
        run_shape 2 10 libero "hadamard=--hadamard-down"
        run_shape 3 50 base "hadamard=--hadamard-down"
        ;;
    expert)
        stock=("w8=--expert-linear mxfp8" "a8=--expert-linear mxfp8-a8"
               "hadamard=--expert-linear hadamard-int8" "split-k=--expert-linear split-k-nax")
        if [[ -n "${OPENPI_MAC_OMLX_SOURCE:-}" ]]; then
            flock "$lock" env MLX_ENABLE_TF32=0 "$python" -m pytest tests/test_prefill_quant.py -q -k omlx
            stock+=("omlx=--expert-linear omlx-affine8")
        fi
        run_shape 2 10 libero "${stock[@]}"
        run_shape 3 50 base "gemv-wide=--expert-linear gemv-wide" "split-k=--expert-linear split-k-nax"
        ;;
    gates)
        for steps in 5 2 1; do
            run_gate "int8_steps$steps" --steps "$steps"
        done
        ;;
    candidate)
        if (( $# < 3 )); then
            printf 'Pass the candidate inference flags after the output directory.\n' >&2
            exit 2
        fi
        shift 2
        run_shape 2 10 libero "candidate=$*"
        run_gate int8_candidate "$@"
        ;;
esac
