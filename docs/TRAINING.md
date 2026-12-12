# Train a towel LoRA on Apple Silicon

The built-in `towel_fold` configuration is shared by the trainer and the websocket server.
It uses three RGB cameras at 224 × 224, two six-joint arms with grippers, and a 20-action
horizon at 10 Hz. [Robot transforms](../src/openpi_mac/serving/towel.py)

## Prepare demonstrations

Record one episode per file. At each observation time, store the synchronized images, measured
state, and the absolute command for the **next** control tick. Use the following frame-aligned
arrays to create a LeRobot v2.1 layout with the provided exporter. Existing datasets with the
same parquet columns and metadata can go directly to the trainer.

| NPZ key | Parquet column | Shape per frame | Meaning |
|---|---|---|---|
| `high` | `observation.images.high` | 224 × 224 × 3 | Overhead RGB, uint8 |
| `left_wrist` | `observation.images.left_wrist` | 224 × 224 × 3 | Left wrist RGB, uint8 |
| `right_wrist` | `observation.images.right_wrist` | 224 × 224 × 3 | Right wrist RGB, uint8 |
| `state` | `observation.state` | 14 | Measured left joints (6), left gap, right joints (6), right gap |
| `action` | `action` | 14 | Next absolute joint references (rad) and commanded gaps (m), same order |

For example, if the command log has one absolute target at the same timestamp as each
observation, shift that log once when making each NPZ. For an already aligned next-command log,
use it as `action` directly.

```python
import numpy as np

next_command = np.concatenate([command[1:], command[-1:]], axis=0)
np.savez("episode_000.npz", state=measured_state, action=next_command,
         high=overhead_rgb, left_wrist=left_rgb, right_wrist=right_rgb)
```

With at least three episodes, run the following from the repository root. Files are assigned
episode indices in argument order. The exporter embeds lossless PNGs, writes frame and episode
indices, and labels the task “fold the towel in four”. [Exporter](../scripts/export_towel.py)

```bash
uv sync --locked --group dev --extra train
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
data="$cache/data/towel"
.venv/bin/python scripts/export_towel.py --out "$data" episode_000.npz episode_001.npz episode_002.npz
```

The parquet `action` is already the **next absolute command**. The chunk begins at the current
row and repeats the final command at the episode boundary. Before normalization, the robot
config subtracts the observation’s twelve measured joints from every command in the chunk.
Channels 6 and 13 keep the absolute gripper gaps in metres. Norm stats use these transformed
targets. Training tokenizes the 14 normalized state values and pads actions to the model’s
32 channels. Serving unnormalizes the first 14 action channels and adds the observed joints
back. Use the same config and horizon on both sides.

## Reproduce the smoke run

The example fits episodes 0 and 1 and validates on episode 2. Keep distinct demonstrations
for validation and for any subsequent closed-loop evaluation. Install the `pi05_base` MLX
weights and PaliGemma tokenizer in the cache (use the asset fetch and conversion commands in
the [README](../README.md#run-it) with `pi05_base` in place of `pi05_libero`). Run the following
in Bash. A normalization batch of one includes all recorded frames for any episode lengths.

```bash
out="$cache/train/towel-smoke"
base="$cache/pi05_base_mlx_bf16"
split=(--config towel_fold --dataset "$data" --episode 0 --episode 1 --validation-episode 2)

.venv/bin/python scripts/train_mlx.py norm "${split[@]}" --batch-size 1 --out "$out/norm_stats.json"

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
    --config towel_fold --checkpoint "$base" --adapter "$out/step-000035" \
    --steps 10 --seed 0 --host 127.0.0.1 --port 8000
```

The adapter directory contains its normalization statistics. The server merges the adapter
into the base before compiling or applying inference options such as `--tuned` and
`--quant expert:8`. RTC is available through the same server.
See the [RTC serving protocol](REALTIME.md#shared-serving-options-and-towel-folding).
To export a standalone checkpoint, use
`scripts/train_mlx.py merge --config towel_fold --base "$base" --adapter "$out/step-000035" --out "$out/merged"`.

## M4 Max smoke result

The smoke run tested whether two recorded episodes could pass through normalization, training
and serving on a 48 GiB M4 Max. It used 1,908 training frames and evaluated the same eight
frames from a third episode before and after training. Flow-matching validation loss went
from 0.2161 to 0.1066 over 35 updates. The saved adapter produced a finite 20 × 14 action
chunk from a recorded observation. Fold success requires a separate closed-loop evaluation.

| GPU | Batch | Timed updates | Mean s/update | Samples/s | Peak MLX allocation (GiB) | Run label |
|---|---:|---:|---:|---:|---:|---|
| M4 Max, 40 cores | 8 | 30 | 7.93 | 1.01 | 31.70 | Contended |
| M4 Max, 40 cores | 8 | 30 | 7.29 | 1.10 | 31.70 | Contended |

Each run covers steps 6–35 at bf16 with MLP checkpointing and three 224 × 224 RGB views.
Samples/s divides the 240 timed samples by their total update time. Peak allocation includes
warmup. The harness flagged both attempts. Other CPU use rose from 6.3% before the first run
to 13.9% afterward, and fell from 22.2% before the repeat to 4.3% afterward. The limit is 10%.
Both runs used seed 0 and produced the same validation losses. Use the commands above for the same workload on a new export. Matching the exact
losses requires the recorded demonstrations, which are identified by hash in the record.
[Raw update times, input hashes and machine snapshots](../results/towel_lora_m4.jsonl)

## Training speed against an RTX 4090

The same workload ran in Physical Intelligence’s official openpi JAX trainer on one rented
RTX 4090 to compare training speed. Speed is the only result. The runs used the two training
episodes from the smoke export, the `pi05_base` checkpoint and seed 0. The openpi config uses
`gemma_2b_lora` and `gemma_300m_lora` with openpi’s own LoRA freeze filter. Both trainers
therefore update the same 466,957,072 parameters: the LoRA adapters plus SigLIP and the
projections. Each run timed 30 updates after five warmups. Every batch was tokenized to 59–70
prompt tokens. The matched rows pad to 80, which matches the M4 Max token bucket.

| GPU | Trainer | Batch | Padded prompt tokens | Timed updates | Mean s/update | Samples/s | Peak GPU memory (GiB) | Mean GPU util | Mean power (W) | $ per 1k samples | Run label |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RTX 4090 | openpi JAX | 8 | 80 | 30 | 1.26 | 6.33 | 18.1 | 99% | 299 | 0.0213 | Official |
| RTX 4090 | openpi JAX | 32 | 80 | 30 | 4.53 | 7.07 | 21.7 | 100% | 299 | 0.0191 | Official |
| RTX 4090 | openpi JAX | 8 | 80 | 30 | 1.27 | 6.30 | 18.1 | 100% | 299 | 0.0214 | Official |
| RTX 4090 | openpi JAX | 32 | 80 | 30 | 4.55 | 7.04 | 21.7 | 100% | 299 | 0.0192 | Official |
| RTX 4090 | openpi JAX | 8 | 200 | 30 | 1.40 | 5.73 | 18.4 | 99% | 299 | 0.0236 | Official |
| RTX 4090 | openpi JAX | 32 | 200 | 30 | 5.62 | 5.69 | 22.3 | 100% | 299 | 0.0237 | Official |

The 4090 completed batch-8 updates **5.7–6.3× faster** than the two M4 Max runs above.
The comparison uses mean seconds per update and samples per second from the committed M4 Max
records. Both M4 Max runs carry the Contended label, and the M4 Max was not measured again here.
No committed M4 Max record exists at batch 32. The 4090 batch-32 rows have no Mac counterpart
in this repository.

Batch 32 fit in 24 GB without gradient accumulation. JAX’s peak allocation was 21.7 GiB of the
22.4 GiB allowed by `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`, or 22.3 GiB with 200-token padding. The rental cost was $0.4859/hour for
the whole instance. The dollar column divides that rate by the measured samples/s. The host
caps this card at 300 W, and the stock RTX 4090 limit is 450 W. In every timed window, mean
power was within 2 W of the cap and mean utilization was at least 99%. Results on an uncapped
card may differ.
The rows padded to 200 tokens use openpi’s default `max_token_len` for π0.5 and show the cost of that default.

Differences that the official code does not allow us to remove:

- **Rematerialization.** openpi wraps every Gemma block and every SigLIP block in
  `nn.remat(policy=nothing_saveable)`, so the backward pass recomputes whole layers. The
  M4 Max runs used `--checkpoint mlp`, which recomputes only the VLM and SigLIP MLP
  intermediates. openpi has no setting for this.
- **Batch 32 is one pass on the 4090.** openpi has no gradient accumulation. For batch 32 the
  MLX trainer offers `--micro-batch`.
- **Augmentation placement.** Both trainers apply the same operations: a 95% random crop,
  resize and ±5° rotation on the overhead view, and brightness, contrast and saturation jitter
  on all views. openpi runs them inside the jitted step on the GPU, so they count toward its
  update time. The MLX trainer runs them on CPU in its prefetch thread.
- **Data pipeline.** openpi’s pinned LeRobot needs Hugging Face feature metadata and
  per-episode statistics. `prepare_towel.py` rewrites the two parquet files with the same
  rows. The record keeps both source and rewritten hashes. Batches came from openpi’s PyTorch
  DataLoader with eight workers. The next batch was ready within 0.14 s in every timed update.
- **Numerics and kernels.** Both trainers keep frozen weights in bf16, trainable parameters in
  fp32 and activations in bf16. Both use AdamW with β = (0.9, 0.95), ε = 1e-8, weight decay 1e-10,
  global-norm clipping at 1.0, no EMA, and the same warmup and cosine schedule. They differ in
  kernels and fusion: XLA on CUDA versus MLX on Metal. The MLX trainer computes SigLIP GELU
  in bf16. openpi applies LoRA to its fused attention einsums, with the same ranks, alpha values
  and target layers.
- **Timer boundary.** The 4090 timer runs from the previous update’s synchronized completion to
  the current one. It covers the batch wait, the step and the device sync. This matches the
  MLX harness and excludes model loading and checkpoint I/O.

These runs used vast.ai with the `nvidia/cuda:12.8.1-devel-ubuntu24.04` image. Install openpi
at its pinned commit and fetch the checkpoint. Then copy the export to the box and run the sweep,
with `data` set to the export directory. The record stores the
openpi revision, package versions, driver, GPU limits and host manifest. It also stores per-update
times and losses, `nvidia-smi` samples at 250 ms and the contention snapshots.
[Setup](../bench/openpi_cuda/setup.sh) · [Data preparation](../bench/openpi_cuda/prepare_towel.py) ·
[Harness](../bench/openpi_cuda/train_updates_openpi.py) · [Host manifest](../results/hosts/vast-65481065.json)

```bash
bash bench/openpi_cuda/setup.sh "$HOME/bench"
bash bench/openpi_cuda/run.sh "$data" results/train_4090.jsonl \
    results/hosts/vast-65481065.json "$(git rev-parse HEAD)" 8 32 8 32
MAX_TOKEN_LEN=200 bash bench/openpi_cuda/run.sh "$data" results/train_4090.jsonl \
    results/hosts/vast-65481065.json "$(git rev-parse HEAD)" 8 32
```

[Raw update times, GPU samples, versions and snapshots](../results/train_4090.jsonl)
