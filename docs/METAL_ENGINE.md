# Standalone Metal engine

`native/metal_engine` and `src/openpi_mac/metal_engine` run the whole π0.5 action chunk (SigLIP,
Gemma prefix, action-expert flow denoising) as Metal kernels driven by a thin Objective-C++ host, with
no MLX in the compute path. It reproduces the numerics of the tuned BF16 MLX policy (`--tuned
--expert-attention split-kv`) and is selected with `--engine metal` in `bench/run.py`, the policy server
and the accuracy tools.

## Build, test and run

```
bash native/metal_engine/build.sh            # kernels -> build/pi05.metallib, host -> build/libpi05engine.dylib
uv run pytest tests/test_metal_engine.py     # kernel parity against MLX (M5-class GPU)
uv run python bench/run.py mlx --engine metal --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
    --cams 2 --horizon 10 --no-discrete-state-input
bash bench/metal_engine.sh                   # interleaved timing and FP32-referenced action error
```

`--engine metal` also works with the policy server (`openpi_mac.serving`) and `bench/policy_accuracy.py`.
It runs the BF16 model, optionally with the INT8 prefix of `--prefill-quant metal-int8
--prefill-calibration FILE`; other quantization, adapters, ANE vision, token pruning and RTC guidance
are not implemented.

### INT8 prefix

With `--prefill-quant metal-int8` the engine runs the Gemma projections as MLX's INT8 policy does:
SmoothQuant-scaled activations quantized per row, INT8 GEMMs on the tensor units, and 4096-wide scale
groups for the down projection at horizon 10 (`kernels/int8.metal`, ported from
`mlx_pi/prefill_quant.py` and `mlx_pi/grouped_int8.py`). The weight codes and scales come from MLX's
own quantizer: `openpi_mac.metal_engine.quantize` exports them once per checkpoint and calibration
(in a subprocess, cached under `~/.cache/openpi-mac/metal_engine/`), so the engine's operands are
identical to the MLX policy's. Projections that read one input share a quantization dispatch, and
gate and up run in one GEMM pass with the GELU product in its epilogue.

### Exact-parity mode

`Pi05Engine(..., mlx_attention=True)` replaces the fused prefix attention with MLX's unfused fallback
(per-head bf16 scores, MLX's float32 softmax kernel, bf16 probabilities times values). Every other
kernel already reproduces MLX, so in this mode a whole chunk can be compared bit for bit against the
MLX policy. It is slower and meant for verification.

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

M5 Max Mac Studio (40 GPU cores), LIBERO checkpoint, two cameras, horizon 10, ten flow steps, 12 prompt
tokens, CPU uint8 images, text, state and noise in, raw CPU actions out. Timing: `bench/metal_engine.sh`,
three interleaved rounds of 30 timed calls after 5 warmups, median of the official round medians
([records](../results/metal_engine_timing.jsonl)). Error: relative RMS of raw actions against the FP32
MLX policy over 16 fixed inputs ([records](../results/metal_engine_accuracy.jsonl)).

| Policy | Chunk latency | p90 | Action error vs FP32 |
|---|---:|---:|---:|
| Metal engine, BF16 | **67.8 ms** | 67.9 ms | **0.0097** |
| MLX tuned BF16 (`--tuned --expert-attention split-kv`) | 79.3 ms | 79.4 ms | 0.0105 |
| MLX tuned INT8 prefix (`... --prefill-quant metal-int8`) | 66.9 ms | 67.0 ms | 0.0210 |

The engine is 14.5% faster than the MLX policy it reproduces and slightly more accurate (its fused
prefix attention keeps float32 scores). It matches the INT8-prefix MLX policy's latency within 1.3% at
half its action error. Of the 67.8 ms, 66.9 ms is GPU time in one command buffer; preprocessing and
tokenization take 0.2 ms and the remaining host work 0.7 ms.

GPU time per stage, each dispatch of the program timed alone (exploratory, same machine):

| Stage | GPU | Dominant kernels |
|---|---:|---|
| SigLIP, 2 cameras | 11.5 ms | GEMMs 9.5 ms (fc1 with GELU 3.9 ms) |
| Gemma prefix, 524 tokens | 38.4 ms | gate/up GEMM 21.6 ms and down GEMM 11.0 ms at ~55 TFLOPS |
| Action expert, 10 steps x 18 layers | 17.1 ms | few-row GEMMs 10.3 ms, split-KV attention 3.4 ms |

## Speed

Every stage records into one Metal command buffer per (camera count, prompt length), replayed per chunk;
the host writes pixels, token embeddings and noise into shared buffers and reads the actions back.
Beyond reproducing MLX's kernels, the engine:

- picks faster output tiles for the prefix and SigLIP GEMMs (`ops.TUNED_TILES`). A tile changes
  which threadgroup computes an element but not its summation order, so outputs stay identical;
- pads the action expert's 10 rows to 16 so the few-row GEMMs take their aligned path with 16-row
  tiles (rows are independent; the padding rows never reach the cache or the real rows);
- runs prefix attention in 16-query blocks instead of 64 (per-row arithmetic is unchanged);
- fuses biases, residual adds, GELU, q/k/v head padding, RoPE and KV-cache writes into GEMM epilogues.

## Numerics

Every kernel that replaces an MLX operation follows MLX 0.32.5's choice of kernel and tiling (the
router in `ops.matmul` mirrors MLX's thin / split-K / regular NAX dispatch), so its output matches MLX
bit for bit; `tests/test_metal_engine.py` checks each one. Fusions round where the separate MLX
operations round: GELU(gate)·up in the gate/up epilogue, residual adds in the output projections,
q/k/v + RoPE + KV-cache write in the expert's fused projection, bias in the SigLIP linears.

Known differences from MLX:

- Prefix attention (head dim 256, no mask): MLX runs it unfused (bf16 scores, softmax, matmul); the
  engine runs the fused NAX kernel, which keeps scores in float32. Relative RMS against a float32
  reference is 1.7e-3 for the engine and 4.3e-3 for MLX on random inputs of the model's shape.
- MLX runs float32 matmuls in TF32 on the tensor units (`MLX_ENABLE_TF32` defaults to 1). The action
  projections are float32 linears; the engine reproduces that path so the denoise loop matches.
- The adaRMS modulations are computed at load time in float64 and rounded to float32 (MLX computes
  them in float32).
- The SigLIP patch embedding is a float32 convolution summed in a different order than MLX's.
