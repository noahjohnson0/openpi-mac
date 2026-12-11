#!/usr/bin/env bash
# Sweep MPS inference configs; appends JSON lines to results/mps.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in "bfloat16 eager 10" "float16 sdpa 10" "float32 sdpa 10" "bfloat16 sdpa 5" "bfloat16 sdpa 10 1"; do
  set -- $cfg
  .venv/bin/python scripts/bench_mps.py --dtype $1 --attn $2 --steps $3 --cams ${4:-3} --iters 8 --out results/mps.jsonl 2>&1 | grep -E "^\{|Error" || true
done
