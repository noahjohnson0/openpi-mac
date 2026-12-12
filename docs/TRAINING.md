# Train a towel LoRA on Apple Silicon

The training and serving config lives beside the simulator exporter in the cobot repository.
The M4 setup uses cobot revision `3fb2ef2e6e6cc1f56107c8cd017f6b321be58ead` with
`scripts/lora/export_lerobot.py` and
`scripts/lora/towel_config.py`. The exporter creates LeRobot v2.1 episode parquet files
with three embedded 224 × 224 RGB images per frame. At 10 Hz, a 20-action chunk spans two seconds.

The parquet `action` is already the **next absolute command**. The chunk begins at the current
row and repeats the final command at the episode boundary. Before normalization, the robot
config subtracts the observation’s twelve measured joints from every command in the chunk.
Channels 6 and 13 keep the absolute gripper gaps in metres. Norm stats use these transformed
targets. Training tokenizes the 14 normalized state values and pads actions to the model’s
32 channels. Serving unnormalizes the first 14 action channels and adds the observed joints
back. Use the same config and horizon on both sides.

## Reproduce the smoke run

Install the trainer and point Python to the checkout containing the exporter and its config.
Use the `d15` export described in the cobot progress log. In that export, episodes 0 and 1
are seeds 100 and 101. Episode 2 is seed 102. Its frames are held out of both the optimizer
and normalization. Confirm those identities in `meta/source.jsonl` when using another export.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
uv sync --locked --group dev --extra train
export PYTHONPATH="$COBOT_REPO/scripts/lora"
export TOWEL_HORIZON=20
cache="$HOME/.cache/openpi-mac"
data="$cache/data/towel-d15"
out="$cache/train/towel-pr4-smoke"
base="$cache/pi05_base_mlx_bf16"
split=(--config towel_config:DATA --dataset "$data" --episode 0 --episode 1 --validation-episode 2)

.venv/bin/python scripts/train_mlx.py norm "${split[@]}" --batch-size 4 --out "$out/norm_stats.json"

flock "$cache/gpu.lock" .venv/bin/python bench/train_updates.py \
    --records results/towel_lora_m4.jsonl --warmup 5 --iters 30 -- \
    "${split[@]}" --base "$base" --out "$out" --norm-stats "$out/norm_stats.json" \
    --batch-size 8 --micro-batch 8 --checkpoint mlp --max-token-len 250 --seed 0 \
    --peak-lr 5e-5 --warmup-steps 5 --decay-steps 35 --end-lr 2e-5 \
    --validate-every 35 --validation-samples 8

flock "$cache/gpu.lock" env OPENPI_MAC_TOWEL_SMOKE="$out/step-000035" \
    .venv/bin/python -m pytest tests/test_towel_smoke.py -q
```

The benchmark runs the shipped `scripts/train_mlx.py fit` command. The timer includes the
wait for the batch, forward and backward passes, AdamW and synchronization. It excludes
model loading, validation and checkpoint writes. Warmup updates also train the model.
Five warmups and 30 timed updates use 280 sample draws at batch eight. For ordinary training,
invoke `fit` directly with `--steps`. Use a fresh output directory for a new run.

`--checkpoint all` rematerializes entire transformer layers. `--checkpoint mlp`
rematerializes activation intermediates in the VLM and vision MLPs. Both pass trainable
parameters explicitly through MLX’s module-aware checkpoint wrapper. The fixed-batch
regression compares every trainable gradient against checkpointing off.

```bash
flock "$cache/gpu.lock" env MLX_ENABLE_TF32=0 \
    .venv/bin/python -m pytest tests/test_training_parity.py -k checkpoint_parameter_gradients -q

flock "$cache/gpu.lock" .venv/bin/python -m openpi_mac.serving.server \
    --config towel_config:SERVE --checkpoint "$base" --adapter "$out/step-000035" \
    --steps 10 --seed 0 --host 127.0.0.1 --port 8000
```

The adapter directory contains its normalization statistics. The server loads the adapter
before compiling the policy. To export a standalone checkpoint for optimized inference, use
`scripts/train_mlx.py merge --config towel_config:DATA --base "$base" --adapter "$out/step-000035" --out "$out/merged"`.
