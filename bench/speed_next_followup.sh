#!/usr/bin/env bash
# Finish the isolated gates and interleave the qualifying configurations.
set -euo pipefail

out="${1:-.scratch/speed-next}"
control_records="${2:-results/libero_int8.jsonl}"
wait_for="${3:-}"
omlx="${OPENPI_MAC_OMLX_SOURCE:-$PWD/.scratch/omlx}"
export PYTHONPATH="$PWD/src:$omlx${PYTHONPATH:+:$PYTHONPATH}"
OPENPI_MAC_OMLX_REVISION="$(git -C "$omlx" rev-parse HEAD)"
export OPENPI_MAC_OMLX_REVISION
unset MLX_ENABLE_TF32 LIBERO_MAX_TASKS LIBERO_TASK_IDS LIBERO_VIDEO_FULL
cache=${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}
lock="$cache/gpu.lock"
python="${OPENPI_MAC_BENCH_PYTHON:-.venv/bin/python}"
weights="$cache/pi05_libero_mlx_bf16"
common=(--tuned --expert-attention split-kv --prefill-quant metal-int8
        --prefill-calibration .scratch/libero-calibration.safetensors)

if [[ -n "$wait_for" ]]; then
    echo "Waiting for the running flow-step worker"
    while ps -p "$wait_for" -o stat=,command= |
          grep -Eq '^[[:space:]]*[^Z[:space:]][^[:space:]]*[[:space:]].*speed-next/run.sh'; do
        sleep 25
    done
fi
mkdir -p "$out"

run_gate() {
    local tag="$1"
    shift
    if [[ -f "$out/rollouts.jsonl" ]] &&
       "$python" -c 'import json, sys; sys.exit(not any(
           json.loads(line)["name"] == "libero_libero_10_" + sys.argv[2]
           for line in open(sys.argv[1])
       ))' "$out/rollouts.jsonl" "$tag"; then
        echo "Already completed LIBERO-10: $tag"
        return
    fi
    echo "Starting LIBERO-10: $tag"
    flock "$lock" "$python" -u bench/libero_eval.py --checkpoint "$weights" \
        --norm-stats "$cache/pi05_libero_jax/assets" --suites libero_10 --trials 50 \
        --steps 10 --seed 0 --parallel 1 --port 18743 "${common[@]}" "$@" \
        --out "$out/rollout-logs" --records "$out/rollouts.jsonl" --tag "$tag"
}

qualified() {
    "$python" - "$out" "$1" "$control_records" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
records = [json.loads(line) for line in Path(sys.argv[3]).read_text().splitlines()]
control, = [row for row in records if row["env"]["git_commit"] == "08edb4c"]
lo, hi = control["result"]["wilson95"]
rollouts = root / "rollouts.jsonl"
if not rollouts.is_file():
    sys.exit(1)
match = [r for r in map(json.loads, rollouts.read_text().splitlines()) if r["name"].endswith("_" + sys.argv[2])]
if len(match) != 1:
    sys.exit(1)
r, = match
result = r["result"]
assert result["episodes"] == 500 and control["result"]["episodes"] == 500
assert r["openpi_commit"] == control["openpi_commit"]
for field in ("checkpoint", "tokenizer", "norm_stats", "prefill_calibration", "server_seed", "client_seed",
              "replan_steps", "trials_per_task", "task_ids", "libero_commit", "cams", "horizon", "dtype",
              "siglip_gelu_fp32"):
    assert r["protocol"][field] == control["protocol"][field]
a, b = result["wilson95"]
sys.exit(0 if a <= hi and lo <= b else 1)
PY
}

score() {
    local records="$1"
    shift
    flock "$lock" "$python" -u bench/policy_accuracy.py --checkpoint "$cache/pi05_libero" \
        --candidate-checkpoint "$weights" --cams 2 --horizon 10 --no-discrete-state-input \
        --reference-steps 10 --seeds 16 --reference "$out/prune-2-10-fp32.npz" \
        --out "$records" "${common[@]}" "$@"
}

for n in 5 2 1; do
    run_gate "int8_steps$n" --steps "$n"
done
for n in 10 5 2 1; do
    score "$out/steps-2-10-accuracy.jsonl" --steps "$n"
done
run_gate prune_keep75 --image-keep-ratio 0.75
run_gate expert_omlx --expert-linear omlx-affine8
expert=
if qualified expert_omlx; then
    expert=omlx-affine8
else
    run_gate expert_mxfp8 --expert-linear mxfp8
    if qualified expert_mxfp8; then
        expert=mxfp8
    fi
fi

step_cases=()
other_cases=()
other_count=0
for n in 1 2 5; do
    if qualified "int8_steps$n"; then
        step_cases+=("steps$n=--steps $n")
    fi
done
if qualified prune_keep75; then
    other_cases+=("prune=--image-keep-ratio 0.75")
    other_count=$((other_count + 1))
fi
if [[ -n "$expert" ]]; then
    other_cases+=("expert=--expert-linear $expert")
    other_count=$((other_count + 1))
fi
cases=(${step_cases[@]+"${step_cases[@]}"} ${other_cases[@]+"${other_cases[@]}"})
if [[ -z "${cases[0]:-}" ]]; then
    echo "Individual gates retained the 10-step control"
    exit 0
fi

printf -v baseline '%q ' --checkpoint "$weights" --cams 2 --horizon 10 \
    --no-discrete-state-input --steps 10 "${common[@]}"
timing_cases=("control=$baseline")
for entry in "${cases[@]}"; do
    timing_cases+=("${entry%%=*}=$baseline${entry#*=}")
done
add_combination() {
    local tag=combo flags="" entry
    for entry in "$@"; do
        tag="$tag-${entry%%=*}"
        flags="$flags ${entry#*=}"
    done
    timing_cases+=("$tag=$baseline$flags")
    combined_cases+=("$tag=$flags")
}
combined_cases=()
if (( other_count == 2 )); then
    add_combination "${other_cases[@]}"
fi
for step_case in ${step_cases[@]+"${step_cases[@]}"}; do
    for other_case in ${other_cases[@]+"${other_cases[@]}"}; do
        add_combination "$step_case" "$other_case"
    done
    if (( other_count == 2 )); then
        add_combination "$step_case" "${other_cases[@]}"
    fi
done

echo "Starting final interleaved sweep"
flock "$lock" "$python" -u bench/ab.py --lock-held --official --rounds 3 --max-retries 48 \
    --no-fidelity --idle-before 4 --out "$out/final-2-10-timing.jsonl" "${timing_cases[@]}"
score "$out/final-2-10-accuracy.jsonl"
for entry in "${cases[@]}" ${combined_cases[@]+"${combined_cases[@]}"}; do
    read -r -a variant_flags <<< "${entry#*=}"
    score "$out/final-2-10-accuracy.jsonl" "${variant_flags[@]}"
done
if [[ -n "${combined_cases[0]:-}" ]]; then
    ranked="$("$python" - "$out/final-2-10-timing.jsonl" <<'PYRANK'
from collections import defaultdict
import json
import statistics
import sys

timings = defaultdict(list)
for line in open(sys.argv[1]):
    row = json.loads(line)
    if row["label"] == "official":
        key = row["name"].rsplit("_ab-", 1)[1]
        timings[key].append(row["result"]["median_ms"])
assert all(len(times) == 3 for times in timings.values())
medians = {name: statistics.median(values) for name, values in timings.items()}
best_single = min(ms for name, ms in medians.items() if not name.startswith("combo-"))
for name in sorted(medians, key=medians.get):
    if name.startswith("combo-") and medians[name] < best_single:
        print(name)
PYRANK
)"
    for tag in $ranked; do
        for entry in "${combined_cases[@]}"; do
            if [[ "${entry%%=*}" == "$tag" ]]; then
                read -r -a combined_flags <<< "${entry#*=}"
                run_gate "$tag" "${combined_flags[@]}"
                break
            fi
        done
        if qualified "$tag"; then
            break
        fi
    done
fi
echo "Completed closed-loop follow-up"
