# Standalone Metal engine

`native/metal_engine` and `src/openpi_mac/metal_engine` run the whole π0.5 action chunk (SigLIP,
Gemma prefix, action-expert flow denoising) as Metal kernels driven by a thin Objective-C++ host, with
no MLX in the compute path. It is built to follow the numerics of the tuned BF16 MLX policy
(`--tuned --expert-attention split-kv`; differences under Numerics) and is selected with `--engine metal` in `bench/run.py`, the policy server
and the accuracy tools.

## Build, test and run

The parity claims and records are for MLX 0.32.5, newer than the locked version, so install it after
syncing and run without re-syncing. `bench/metal_engine.sh` takes its calibration file from the
[calibration setup](PERF.md#calibration-setup).

```sh
uv sync --locked --group dev --extra bench
uv pip install --python .venv/bin/python mlx==0.32.5
```

```
bash native/metal_engine/build.sh            # kernels -> build/pi05.metallib, host -> build/libpi05engine.dylib
uv run --no-sync pytest tests/test_metal_engine.py     # kernel parity against MLX (M5-class GPU)
uv run --no-sync python bench/run.py mlx --engine metal --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
    --cams 2 --horizon 10 --no-discrete-state-input
bash bench/metal_engine.sh                   # interleaved timing and FP32-referenced action error
```

`--engine metal` also works with the policy server (`openpi_mac.serving`) and `bench/policy_accuracy.py`.
It rejects quantization, adapters, ANE vision and Gemma offload, token pruning, `--hadamard-down`, `--fuse`, `--kn`, expert
attention other than split-KV and LeRobot preprocessing, and does not implement RTC guidance. `--bucket`,
`--evaluation`, `--no-compile`, `--smooth-alpha`, `--prefill-calibration`, `--ane-model`, `--siglip-pad-heads`,
`--fused-vlm-norm`, `--fused-expert-residual` and the SigLIP GELU flags have no effect on it.

`bench/metal_engine.sh` also needs `flock` (`brew install flock`), the converted FP32 checkpoint
`~/.cache/openpi-mac/pi05_libero` and the INT8 calibration file for its MLX control, at
`.scratch/libero-calibration.safetensors` or `OPENPI_MAC_LIBERO_CALIBRATION`.

The kernels need the Metal 4 tensor API and a GPU with tensor units (M5 family). Fast math stays off
in the build: fused elementwise epilogues only reproduce MLX's bf16 rounding sequence without
reassociation.

## Layout

| Piece | File | Notes |
|---|---|---|
| Host | `host/engine.mm` | Buffers, pipelines with function constants, recorded programs replayed as serial or concurrent compute encoders; GPU start/end times per run |
| GEMMs | `kernels/gemm.metal`, `gemm_thin.metal`, `gemm_f32.metal` | MLX's NAX loops (vendored, MIT) with fused epilogues; float32 TF32 path for the action projections |
| Attention | `kernels/attention.metal` | MLX NAX full and split-KV attention kernels, engine-layout split reduction |
| Norms | `kernels/norms.metal` | Gemma RMSNorm / adaptive RMSNorm with the gated residual; LayerNorm |
| Other | `rope.metal`, `vision.metal` | RoPE, patch embedding, head unpadding |
| Stages | `vision.py`, `prefill.py`, `expert.py`, `engine.py` | Record each stage into one program per (cameras, prompt length) |
| Weights | `weights.py` | Reads `model.safetensors` with NumPy; computes the adaRMS modulations of the fixed time grid |

## Results

M5 Max Mac Studio (40 GPU cores), LIBERO checkpoint, two cameras, horizon 10, ten flow steps, a 12-token
prompt, CPU uint8 images, text, state and noise in, raw CPU actions out. The MLX policy is `--tuned
--expert-attention split-kv`, BF16, run by the same harness in the same interleaved rounds.

This page compares BF16 only. The engine has no INT8 path. The rounds also timed the INT8-prefix MLX
policy, which does different arithmetic and is not compared here; its results are in the records and
[PERF.md](PERF.md). Use that path when latency matters more than staying in BF16.

### Latency and memory

`bench/metal_engine.sh`: three interleaved rounds of 30 timed calls after 5 warmups. Each cell is the
median over the official rounds of that round's statistic. Footprint is the peak physical footprint of the
whole process. ([Records](../results/metal_engine_timing.jsonl), contended attempts included.)

<!--table results/metal_engine_timing.jsonl{label=official}
cols: - | median(result.median_ms) | median(result.p90_ms) | median(result.memory.peak_phys_footprint_gb)
cmp: vary=result.framework
-->
| Policy | Median latency (ms) | p90 (ms) | Peak footprint (GB) |
|---|---:|---:|---:|
| Metal engine, BF16<!--row:{result.framework=metal-engine}--> | 67.88 | 67.97 | 10.58 |
| MLX tuned BF16<!--row:{result.framework=mlx,result.prefill_quant=null}--> | 79.18 | 79.34 | 9.50 |

The engine's device memory, from Metal's allocation count and its own buffer accounting:

<!--table results/metal_engine_timing.jsonl{label=official,result.framework=metal-engine}
cols: - | median(result.peak_mem_gb) | median(result.active_mem_gb) | median(result.memory.weight_gb) | median(result.memory.working_gb) | median(result.memory.kv_gb)
-->
| Policy | Peak device (GB) | Active device (GB) | Weights and tables (GB) | Working buffers (GB) | KV cache (GB) |
|---|---:|---:|---:|---:|---:|
| Metal engine, BF16<!--row:{result.framework=metal-engine}--> | 5.56 | 5.56 | 5.42 | 0.13 | 0.02 |

The engine allocates all its buffers before the first call. The KV cache is part of the working buffers. The
token embedding table stays in a memory-mapped file read by the CPU, so the device figures exclude it.
MLX's device counters cover a different set of allocations and are not set beside these.

### Action error

Relative RMS of raw actions against the FP32 MLX policy, mean over 16 synthetic inputs (generated images,
state and noise with one fixed prompt, `src/openpi_mac/sample.py`), both against one saved
reference ([records](../results/metal_engine_accuracy.jsonl)).

<!--table results/metal_engine_accuracy.jsonl
cols: - | mean_rel_rms
-->
| Policy | Mean relative RMS error |
|---|---:|
| Metal engine, BF16<!--row:{engine=metal}--> | 0.0097 |
| MLX tuned BF16<!--row:{engine=mlx,prefill_quant=null}--> | 0.0105 |

### Closed loop

With `--engine metal` served by `openpi_mac.serving`, the engine solved LIBERO-10 in 455 of 500<!--rec:L:result.successes;result.episodes-->
episodes (91.0%<!--rec:L:result.successes/result.episodes*100-->, 95% Wilson interval
88.2–93.2%<!--rec:L:result.wilson95[0]*100;result.wilson95[1]*100-->; 50 trials per task, server seed 0, client
seed 7, replanning every 5 steps;
[record](../results/metal_engine_libero.jsonl)). <!--src L=results/metal_engine_libero.jsonl-->

After `bash scripts/libero_env.sh`:

```sh
uv run --no-sync python bench/libero_eval.py --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
    --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --engine metal --suites libero_10 \
    --trials 50 --tag metal-engine-bf16 --records .scratch/metal_engine_libero.jsonl
```

## Speed

Every stage records into one list of dispatches per (camera count, prompt length). Each chunk encodes that
list into a new Metal command buffer. The host writes pixels, token embeddings and noise into shared buffers and reads the actions back.
Beyond reproducing MLX's kernels, the engine:

- picks its own output tiles for the prefix and SigLIP GEMMs (`ops.TUNED_TILES`). A tile changes
  which threadgroup computes an element but not its summation order, so outputs stay identical;
- pads the action expert's 10 rows to 16 so the few-row GEMMs take their aligned path with 16-row
  tiles (rows are independent; the padding rows never reach the cache or the real rows);
- runs prefix attention in 16-query blocks instead of 64;
- fuses biases, residual adds, GELU and q/k/v head padding into GEMM epilogues, and in the action expert
  also RoPE and the KV-cache write (prefix RoPE is its own dispatch).

## Numerics

The GEMM kernels follow MLX 0.32.5's thin / split-K / regular NAX routing (`ops.matmul`), with the
engine's own output tiles where listed above. At horizon 10 the attention kernels match MLX's choice except
in the prefix, below. `tests/test_metal_engine.py` compares the GEMM, attention, normalization, RoPE and
action-head kernels with the MLX operations they replace, and requires bit-exact outputs with these
exceptions:

- the action expert's few-row GEMMs, alone and fused with GELU or RoPE: nearly all elements bit-exact, within the
  test's tolerances (partial sums are added in another order);
- prefix attention and the patch convolution, held to a tolerance.

No test compares a whole chunk with MLX; the action-error table is the end-to-end check. Fusions round where
the separate MLX operations round: GELU(gate)·up in the gate/up epilogue, residual adds in the output
projections, q/k/v + RoPE + KV-cache write in the expert's fused projection, bias in the SigLIP linears.

Known differences from MLX:

- Prefix attention (head dim 256, no mask): MLX runs it unfused (bf16 scores, softmax, matmul); the
  engine runs the fused NAX kernel, which keeps scores in float32. On random inputs of the model's shape
  the test requires the engine to be at least as close to a float32 reference as MLX is.
- MLX runs float32 matmuls in TF32 on the tensor units (`MLX_ENABLE_TF32` defaults to 1). The action
  projections are float32 linears, and the engine reproduces that path.
- The adaRMS modulations are computed at load time in float64 and rounded to float32 (MLX computes
  them in float32).
- The SigLIP patch embedding is a float32 convolution summed in a different order than MLX's.
- Above horizon 16 MLX's split-KV option falls back to packed attention; the engine keeps split-KV. That
  path has no parity test and no record (`bench/run.py` defaults to horizon 50, so pass `--horizon 10`).
