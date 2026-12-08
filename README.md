# openpi-mac: π0.5 on Apple Silicon

This is an unofficial port of Physical Intelligence's π0.5 to Apple Silicon. It is not affiliated with or
endorsed by Physical Intelligence. The upstream openpi code, history, LICENSE (Apache-2.0) and
LICENSE_GEMMA.txt are kept unchanged; all of the port lives under `mac/`.

There are two inference paths:

- **MLX (`mac/src/openpi_mac/mlx_pi/`).** π0.5 (and π0) written from scratch in MLX: SigLIP So400m, the
  Gemma 2B VLM, the Gemma 300M action expert with adaRMS, the prefix KV cache and the flow-matching sampler.
  It loads the same weights as openpi's PyTorch model and was checked against it layer by layer. In fp32 it
  matches the PyTorch CPU fp32 reference at about 1e-5 relative RMS per layer and 4e-6 on the action chunk
  (`mac/tests/test_parity.py`).
- **PyTorch on MPS (`mac/src/openpi_mac/torch_model/`).** openpi's own PyTorch π0/π0.5 model, vendored and
  changed only as far as needed to run on the Metal backend: no float64, Beta sampling on the CPU, an SDPA
  attention option, an fp16 option, and a denoising loop without host syncs.

## Benchmark

π0.5 base, bf16, 10 flow steps, 3 cameras at 224x224, action horizon 50. Apple M4 Max (40-core GPU), 48 GB,
macOS 26.6.2, MLX 0.32.4, PyTorch 2.14.1. 5 warmup iterations, 30 timed, median end-to-end latency per
action chunk.

| implementation | median | p90 | prefill | denoise (10 steps) |
|---|---|---|---|---|
| MLX (`bench/run.py mlx`) | 380.47 ms | 394.69 ms | 298.56 ms | 81.25 ms |
| PyTorch MPS, SDPA (`bench/run.py mps --attn sdpa`) | 697.94 ms | 721.79 ms | | |

The harness labels both runs "contended": other processes were using CPU time during the runs. The raw
records, with versions and system state, are in `mac/results/bench.jsonl` (the first and fifth lines).
Other rows in that file cover 1 camera, 5 steps, fused projections and an 8-bit action expert.

## Running it

Requirements: an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and about 8 GB of free unified memory
for bf16 inference.

1. Install the package:

   ```bash
   cd mac
   uv sync
   ```

2. Get the weights. Use a PyTorch-format π0.5 base checkpoint: either the output of openpi's
   `examples/convert_jax_model_to_pytorch.py` for `pi05_base`, or LeRobot's `lerobot/pi05_base`. Put
   `model.safetensors` in `~/.cache/openpi-mac/pi05_base/` and the PaliGemma SentencePiece tokenizer
   (`paligemma_tokenizer.model`, the same file openpi downloads) in `~/.cache/openpi-mac/`. Set
   `OPENPI_MAC_HOME` to use a different directory.

3. Convert the weights to MLX bf16 once:

   ```bash
   uv run python -m openpi_mac.mlx_pi.convert ~/.cache/openpi-mac/pi05_base \
       ~/.cache/openpi-mac/pi05_base_mlx_bf16 --dtype bfloat16
   ```

4. Run inference from Python:

   ```python
   from openpi_mac.mlx_pi.convert import load_pretrained
   from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig
   from openpi_mac.sample import PROMPT, fixed_inputs

   model = load_pretrained("~/.cache/openpi-mac/pi05_base_mlx_bf16")
   policy = Policy(model, cfg=PolicyConfig(num_steps=10))
   images, state, noise = fixed_inputs(seed=0)  # uint8 HWC images keyed by camera name
   actions = policy(images, PROMPT, state, noise=noise)  # [50, 32]
   ```

5. Benchmarks and parity:

   ```bash
   uv run python bench/run.py mlx --steps 10 --cams 3
   uv run python bench/run.py mps --dtype bfloat16 --attn sdpa
   bash bench/headline.sh            # all headline rows
   uv run python scripts/dump_reference.py --device cpu --dtype float32 \
       --out ~/.cache/openpi-mac/parity/ref_pi05_fp32.npz
   uv run pytest tests/test_parity.py -s
   ```

   `bench/run.py cuda` runs the same vendored PyTorch path on an NVIDIA GPU for comparison.

## Branches

| branch | contents |
|---|---|
| `mlx-fast` (default) | MLX and MPS ports, benchmark harness, plus an action-fidelity harness (`bench/fidelity.py`, LIBERO and synthetic inputs, compared with the bf16 baseline and PyTorch fp32) and an A/B driver for latency changes. Notes in `mac/docs/RESUME_fast.md`. |
| `mac` | MLX and MPS ports, benchmark harness, an RTX 4070 SUPER CUDA comparison (`mac/results/bench_cuda_4070s.jsonl`) and research notes on further speedups (`mac/docs/frontier_research.md`). |
| `mlx-train` | Plan and openpi reference facts for an MLX training and LoRA stack (`mac/docs/RESUME_train.md`). No training code yet. |
| `ane-siglip` | Work in progress: SigLIP and projector exported to Core ML with every op on the Apple Neural Engine (`mac/src/openpi_mac/ane/`, notes in `mac/docs/RESUME_ane.md`). |
| `main` | Upstream openpi at the commit this port started from. |

Each port branch is one commit on top of upstream openpi commit `215abfb`.
