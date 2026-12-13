#!/usr/bin/env bash
# Time openpi pi0.5 LoRA updates at each requested batch size on the box set up by setup.sh.
# Usage: bash run.sh SRC_DATASET RECORDS HOST_MANIFEST SOURCE_COMMIT [BATCH ...]   (default batches: 8 32)
# Env: MAX_TOKEN_LEN (default 80), WORK (default $HOME/bench), EPISODES (default 2).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$1"; records="$(realpath -m "$2")"; manifest="$(realpath "$3")"; commit="$4"; shift 4
batches=("$@"); [ $# -eq 0 ] && batches=(8 32)
work="${WORK:-$HOME/bench}"
export HF_LEROBOT_HOME="$work/lerobot"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd "$work/openpi"
[ -f "$HF_LEROBOT_HOME/local/towel/meta/episodes_stats.jsonl" ] ||
    .venv/bin/python "$here/prepare_towel.py" --src "$src" --dst "$HF_LEROBOT_HOME/local/towel" --episodes "${EPISODES:-2}"
failed=0
for b in "${batches[@]}"; do
    .venv/bin/python "$here/train_updates_openpi.py" --repo-id local/towel --assets "$work/assets" \
        --scratch "$work/scratch" --records "$records" --host-manifest "$manifest" --source-commit "$commit" \
        --checkpoint-digest "$work/pi05_base_params.sha256" --batch-size "$b" \
        --max-token-len "${MAX_TOKEN_LEN:-80}" --warmup 5 --iters 30 || failed=1
done
# A failed process may have exited before writing its record.
if ((failed)); then exit 1; fi
tail -n "${#batches[@]}" "$records" | .venv/bin/python -c \
    'import json,sys; [print(r["name"], r["label"], r["result"].get("mean_seconds_per_update")) for r in map(json.loads, sys.stdin)]'
