#!/usr/bin/env bash
# Time openpi pi0.5 LIBERO inference in both image layouts, interleaved, on the box set up by setup.sh
# (run setup.sh with CHECKPOINTS=pi05_libero). Run from an openpi-mac source tree at SOURCE_COMMIT.
# Usage: bash infer.sh RECORDS HOST_MANIFEST SOURCE_COMMIT [ROUNDS]   (default 3 rounds)
# Env: WORK (default $HOME/bench), ITERS (default 100 timed calls per run).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
records="$(realpath -m "$1")"; manifest="$(realpath "$2")"; commit="$3"; rounds="${4:-3}"
work="${WORK:-$HOME/bench}"
cd "$work/openpi"
failed=0
for round in $(seq "$rounds"); do
    for layout in two-slot three-slot; do
        .venv/bin/python "$here/infer_openpi.py" --layout "$layout" --round "$round" --records "$records" \
            --host-manifest "$manifest" --source-commit "$commit" --checkpoint-digest "$work/pi05_libero.sha256" \
            --warmup 5 --iters "${ITERS:-100}" || failed=1
    done
done
exit "$failed"
