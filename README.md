# openpi-mac: π0.5 on Apple Silicon

An unofficial port of Physical Intelligence's [π0.5](https://www.physicalintelligence.company/blog/pi05)
([openpi](https://github.com/Physical-Intelligence/openpi)) to Apple Silicon. It is not affiliated with or endorsed
by Physical Intelligence. openpi itself is pinned as a git submodule (`third_party/openpi`, unmodified); see NOTICE.

![π0.5 on a Mac Studio completing four LIBERO-10 tasks](media/libero10_rollouts.gif)

*π0.5 (PI's `pi05_libero` checkpoint) served from a Mac Studio (M5 Max) by this repository's MLX implementation,
driven by openpi's unmodified LIBERO client. Agent-view camera, played at simulated real time (20 Hz control);
the simulator waits while each action chunk is computed. Recorded for showing with `LIBERO_VIDEO_FULL=1`, which
keeps the frame after the final action (see `scripts/libero_main_mac.py`); 17 of the 18 episodes recorded
this way succeeded.*

## What is here

- **MLX π0.5 (`src/openpi_mac/mlx_pi/`).** π0.5 and π0 written from scratch in MLX: SigLIP So400m, the Gemma 2B VLM,
  the Gemma 300M action expert with adaRMS, the prefix KV cache and the flow-matching sampler. It loads openpi's
  weights and matches openpi's PyTorch model in fp32 at a few 1e-6 relative RMS on the action chunk; in bf16 its
  error against the fp32 reference is the same as PyTorch bf16's (mean over 16 inputs: 0.0265 vs 0.0269 relative
  RMS; `tests/test_parity.py`).
- **openpi-compatible policy server (`src/openpi_mac/serving/`).** Speaks openpi's websocket protocol
  (msgpack-numpy, byte-compatible with `openpi_client`) with openpi's input/output transforms and normalization for
  `pi05_libero` and `pi05_droid`, so openpi's own robot and simulator clients run against a Mac unchanged.
- **PyTorch on MPS (`src/openpi_mac/torch_model/`).** openpi's PyTorch π0/π0.5 model, vendored and changed only as
  far as needed for the Metal backend. Used as the reference and for comparison.
- **Benchmark and evaluation harnesses (`bench/`).** Latency runs that record versions and system state and label
  each run "official" or "contended"; a closed-loop LIBERO driver.

## LIBERO

openpi's LIBERO protocol, unchanged: the `pi05_libero` checkpoint converted from PI's JAX release, openpi's
`examples/libero/main.py` as the client (run headless through `scripts/libero_main_mac.py`), 10 tasks × 50 trials
per suite, replanning every 5 steps, seed 7, 10 flow-matching steps in bf16. 2,000 episodes on a Mac Studio (M5 Max).

| suite | successes | success rate | 95% interval (Wilson) | PI's published π0.5 |
|---|---|---|---|---|
| LIBERO-Spatial | 494 / 500 | 98.8% | 97.4 – 99.4 | 98.8% |
| LIBERO-Object | 493 / 500 | 98.6% | 97.1 – 99.3 | 98.2% |
| LIBERO-Goal | 492 / 500 | 98.4% | 96.9 – 99.2 | 98.0% |
| LIBERO-10 | 456 / 500 | 91.2% | 88.4 – 93.4 | 92.4% |
| mean | | 96.75% | | 96.85% |

The results are consistent with PI's numbers; every published value lies inside our interval. This run used
SigLIP's GELU in bf16 (`--siglip-bf16-gelu` today; the default is now float32, see below). Records:
`results/libero.jsonl`. The client waits for each action chunk, so latency does not affect these results.

To reproduce: `bash scripts/libero_env.sh` (LIBERO client environment for macOS arm64), convert the checkpoint with
`scripts/convert_openpi_jax.sh`, then
`uv run python bench/libero_eval.py --checkpoint <mlx checkpoint> --norm-stats <assets dir> --parallel 4`.

## Latency

π0.5 in bf16 with 10 flow-matching steps on a Mac Studio (M5 Max, 40-core GPU), MLX 0.32.4. Each value is the median
of three "official" runs (harness-verified idle machine, AC power), each 5 warm-up and 30 timed action chunks.
"Tuned" is an opt-in configuration (fused norms and residuals, exact prompt length, packed expert attention,
asynchronous prefill submission); it passes the same bf16 accuracy test as the plain path. Details, every
experiment including the ones that lost, and reproduction commands: [docs/PERF.md](docs/PERF.md).

| input | plain MLX | tuned MLX | prefill (tuned) | denoising (tuned) |
|---|---|---|---|---|
| 3 cameras, horizon 50 | 112.1 ms | **104.1 ms** | 77.7 ms | 25.9 ms |
| 2 cameras, horizon 50 | 90.3 ms | **83.5 ms** | 57.6 ms | 25.5 ms |
| 2 cameras, horizon 10 (LIBERO's shape) | 85.0 ms | **79.3 ms** | 56.7 ms | 22.2 ms |

**Same machine, same weights, against [FlashRT](https://github.com/flashrt-project/FlashRT)'s fixed-shape Metal
pipeline** (BF16, commit `b774cc11`): both start from the same checkpoint, take the same two images, token ids and
noise, and return the raw action chunk to the CPU. End-to-end includes preprocessing; "prepared" starts from
normalized pixels and prompt embeddings.

| horizon | tuned MLX, end-to-end | FlashRT, end-to-end | tuned MLX, prepared | FlashRT, prepared |
|---|---|---|---|---|
| 10 | **79.0 ms** | 89.3 ms | **78.8 ms** | 89.0 ms |
| 50 | **83.4 ms** | 115.3 ms | **83.2 ms** | 114.9 ms |

Their actions agree to cosine 0.99998 (horizon 10). FlashRT also has an INT8 configuration (104.5 ms prepared on an
M5 Pro in its own report), not compared here. openpi's own PyTorch model takes 698 ms on an M4 Max through MPS and
123.4 ms on an RTX 4070 SUPER with `torch.compile` (`results/bench_cuda_4070s.jsonl`).

### Neural Engine (M4 Max)

On M4-generation chips the GPU has no matrix units, so the Neural Engine is worth a share of the work. With one
camera's SigLIP and part of Gemma's MLP channels on the Neural Engine, running concurrently with the GPU, median
latency on an M4 Max fell from 498.5 ms to 422.3 ms (3 cameras, 10 steps, official runs); encoding the next
observation on the Neural Engine one chunk ahead raises sustained throughput from 2.2 to 2.8 chunks/s. Design,
per-engine measurements, accuracy and reproduction: [docs/ANE.md](docs/ANE.md). Requires `uv sync --extra ane`.

## Running it

Requirements: an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), about 8 GB of free unified memory.

```bash
git clone --recursive https://github.com/noahjohnson0/openpi-mac && cd openpi-mac
uv sync
```

Weights: a PyTorch-format π0.5 checkpoint (`model.safetensors`, from openpi's
`examples/convert_jax_model_to_pytorch.py` or LeRobot's `lerobot/pi05_base`) in `~/.cache/openpi-mac/pi05_base/`
and the PaliGemma tokenizer (`paligemma_tokenizer.model`) in `~/.cache/openpi-mac/`. For `pi05_libero`,
`scripts/convert_openpi_jax.sh` converts PI's JAX checkpoint and `scripts/fetch_openpi_assets.py` fetches its
normalization statistics. Convert to MLX bf16 once:

```bash
uv run python -m openpi_mac.mlx_pi.convert ~/.cache/openpi-mac/pi05_base ~/.cache/openpi-mac/pi05_base_mlx_bf16 --dtype bfloat16
```

Serve a policy for openpi clients:

```bash
uv run python -m openpi_mac.serving.server --config pi05_libero \
    --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --port 8000
```

Or call it from Python:

```python
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig
from openpi_mac.sample import PROMPT, fixed_inputs

policy = Policy(load_pretrained("~/.cache/openpi-mac/pi05_base_mlx_bf16"), cfg=PolicyConfig(num_steps=10))
images, state, noise = fixed_inputs(seed=0)  # uint8 HWC images keyed by camera name
actions = policy(images, PROMPT, state, noise=noise)  # [50, 32]
```

Tests: `uv run --group dev pytest tests -q` (the parity tests need reference dumps from `scripts/dump_reference.py`
and skip without them). Benchmarks: `uv run python bench/run.py mlx --steps 10 --cams 3`.

## Related work

- [FlashRT](https://github.com/flashrt-project/FlashRT) runs π0.5 on Apple Silicon through PyTorch MPS and a
  fixed-shape Metal pipeline with custom kernels.
- [LeRobot](https://github.com/huggingface/lerobot) runs π0.5 on MPS and ships real-time chunking.
- Real-time chunking: Black, Galliker and Levine, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
