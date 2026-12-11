# MLX π0.5 inference on M5 Max

The fastest configuration uses exact prompt length, fused VLM RMSNorm, fused expert gated
residual and adaRMS, packed expert queries, zero-padded SigLIP heads, expert projection fusion,
KN weights in the VLM, and asynchronous prefill submission. Use it as an opt-in configuration
for fixed-shape M5 Max inference. The policy defaults to the plain path. The `bucketed`
alternative uses a 16-token bucket and measured 107.05 ms on the same fixed input.
Bucketing limits the number of graphs MLX compiles as prompt lengths vary.

## Method

Studio has an Apple M5 Max with a 40-core GPU and 128 GiB of unified memory. It runs macOS
27.2 (26B118), Python 3.12.13, MLX 0.32.4, and NumPy 2.5.4. The runs use the π0.5 base
checkpoint, its bf16 precision policy, fixed seed-0 inputs and noise, and 10 Euler steps.
The main workload has three 224×224 cameras and an action horizon of 50. The two-camera
runs use the same checkpoint. The horizon-10 test also leaves state out of the prompt,
matching the LIBERO input shape with synthetic images and base weights.

Each run uses `bench/run.py` with five warmups and 30 timed calls. Each sweep holds the Studio
GPU lock through three interleaved rounds with a rotating order and four seconds of idle time
before each run. The harness checks GPU utilization, CPU load from other processes, AC
power, and Low Power Mode before each run. It checks CPU load again afterward. Contended
attempts were retried and the tables use only official records from clean commits. Latencies
are medians of the three run statistics. Spread is the minimum and maximum of the three
end-to-end medians. The joint graph exposes total model time through a single evaluation
boundary.

## Results

The tuned configuration reduces median latency by 7.1% at three cameras, 7.5% at two
cameras, and 6.7% at the LIBERO input shape.

| Cameras | Horizon | Variant | Runs | Median (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 3 | 50 | Plain | 3 | 112.05 | 112.02–112.06 | 112.18 | 80.21 | 31.30 | official | `8d12006` |
| 3 | 50 | Tuned | 3 | **104.08** | 103.95–104.12 | 104.16 | 77.66 | 25.90 | official | `8d12006` |
| 2 | 50 | Plain | 3 | 90.31 | 90.31–90.52 | 90.46 | 59.21 | 30.68 | official | `8d12006` |
| 2 | 50 | Tuned | 3 | **83.50** | 83.47–83.62 | 83.59 | 57.61 | 25.48 | official | `8d12006` |
| 2 | 10 | Plain | 3 | 85.01 | 84.90–85.05 | 85.17 | 57.67 | 26.89 | official | `8d12006` |
| 2 | 10 | Tuned | 3 | **79.34** | 79.20–79.35 | 79.55 | 56.66 | 22.21 | official | `8d12006` |

### Experiment sweeps

| Session | Variant | Cams/H | Runs | Median (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| initial | kn | 3/50 | 3 | 128.77 | 128.76–128.80 | 128.95 | 80.06 | 48.17 | official | `ecc3abf` |
| initial | fuse-vlm | 3/50 | 3 | 110.63 | 110.59–110.75 | 110.72 | 78.98 | 31.13 | official | `ecc3abf` |
| initial | exact-tokens | 3/50 | 3 | 109.70 | 109.68–109.89 | 109.85 | 79.09 | 30.09 | official | `ecc3abf` |
| initial | base | 3/50 | 3 | 111.99 | 111.89–112.02 | 112.13 | 80.17 | 31.30 | official | `ecc3abf` |
| initial | eager | 3/50 | 3 | 120.37 | 120.33–120.41 | 120.56 | 83.26 | 36.55 | official | `ecc3abf` |
| initial | fuse-expert | 3/50 | 3 | 111.59 | 111.48–111.60 | 111.71 | 80.10 | 30.94 | official | `ecc3abf` |
| initial | kn-fuse | 3/50 | 3 | 125.76 | 125.71–125.76 | 125.92 | 80.10 | 45.13 | official | `ecc3abf` |
| initial | kn-vlm | 3/50 | 3 | 111.32 | 111.27–111.42 | 111.45 | 79.60 | 31.20 | official | `ecc3abf` |
| attention | kn | 3/50 | 3 | 128.77 | 128.71–128.91 | 128.89 | 80.06 | 48.21 | official | `ecc3abf` |
| attention | vision-fuse | 3/50 | 3 | 111.92 | 111.90–111.97 | 112.06 | 80.16 | 31.22 | official | `ecc3abf` |
| attention | vlm-packed | 3/50 | 3 | 112.84 | 112.75–112.99 | 112.96 | 81.10 | 31.24 | official | `ecc3abf` |
| attention | vlm-fused | 3/50 | 3 | 112.07 | 112.01–112.16 | 112.21 | 80.37 | 31.14 | official | `ecc3abf` |
| attention | expert-packed | 3/50 | 3 | 111.36 | 111.28–111.40 | 111.48 | 80.18 | 30.61 | official | `ecc3abf` |
| attention | expert-fused | 3/50 | 3 | 126.23 | 126.15–126.26 | 126.40 | 80.16 | 45.63 | official | `ecc3abf` |
| attention | update-static | 3/50 | 3 | 112.75 | 112.70–112.78 | 112.89 | 80.21 | 31.99 | official | `ecc3abf` |
| attention | update-dynamic | 3/50 | 3 | 112.44 | 112.34–112.44 | 112.55 | 80.21 | 31.68 | official | `ecc3abf` |
| attention | vlm-norm | 3/50 | 3 | 111.08 | 110.99–111.14 | 111.18 | 79.33 | 31.20 | official | `ecc3abf` |
| attention | expert-norm | 3/50 | 3 | 110.06 | 110.00–110.09 | 110.20 | 80.19 | 29.35 | official | `ecc3abf` |
| attention | expert-residual | 3/50 | 3 | 109.58 | 109.51–109.64 | 109.75 | 80.18 | 28.88 | official | `ecc3abf` |
| attention | overlap | 3/50 | 3 | 110.65 | 110.57–110.70 | 110.82 | 80.19 | 29.91 | official | `ecc3abf` |
| attention | joint | 3/50 | 3 | 111.11 | 111.05–111.31 | 111.26 | — | — | official | `ecc3abf` |
| attention | bucket-16 | 3/50 | 3 | 111.92 | 111.88–111.95 | 112.04 | 80.23 | 31.16 | official | `ecc3abf` |
| attention | bucket-8 | 3/50 | 3 | 111.86 | 111.84–111.90 | 111.96 | 80.22 | 31.10 | official | `ecc3abf` |
| attention | base | 3/50 | 3 | 111.94 | 111.84–112.01 | 112.05 | 80.19 | 31.20 | official | `ecc3abf` |
| attention | pad-heads | 3/50 | 3 | 111.57 | 111.51–111.64 | 111.68 | 79.74 | 31.31 | official | `ecc3abf` |
| attention | segmented | 3/50 | 3 | 113.69 | 113.57–113.70 | 113.80 | 80.16 | 32.94 | official | `ecc3abf` |
| two-cam | base | 2/50 | 3 | 90.34 | 90.32–90.41 | 90.51 | 59.21 | 30.66 | official | `ecc3abf` |
| two-cam | kn-fuse | 2/50 | 3 | 104.24 | 104.22–104.31 | 104.44 | 59.17 | 44.62 | official | `ecc3abf` |
| two-cam | kn | 2/50 | 3 | 107.12 | 107.04–107.15 | 107.27 | 59.07 | 47.50 | official | `ecc3abf` |
| horizon-10 | base | 2/10 | 3 | 85.00 | 84.92–85.01 | 85.10 | 57.66 | 26.85 | official | `ecc3abf` |
| horizon-10 | kn-fuse | 2/10 | 3 | 101.88 | 101.78–101.90 | 102.03 | 57.82 | 43.65 | official | `ecc3abf` |
| horizon-10 | kn | 2/10 | 3 | 104.78 | 104.75–104.79 | 105.01 | 57.70 | 46.65 | official | `ecc3abf` |
| selective | kn-gate-up | 3/50 | 3 | 114.96 | 114.90–114.97 | 115.08 | 80.15 | 34.25 | official | `51979a4` |
| selective | kn-down | 3/50 | 3 | 115.53 | 115.47–115.62 | 115.68 | 80.15 | 34.82 | official | `51979a4` |
| selective | pad64 | 3/50 | 3 | 114.33 | 114.22–114.40 | 114.40 | 80.22 | 33.59 | official | `51979a4` |
| selective | pad65 | 3/50 | 3 | 132.64 | 132.62–132.67 | 132.84 | 80.20 | 51.87 | official | `51979a4` |
| selective | pad96 | 3/50 | 3 | 131.77 | 131.59–131.82 | 131.96 | 80.24 | 51.00 | official | `51979a4` |
| selective | base | 3/50 | 3 | 111.95 | 111.94–112.11 | 112.10 | 80.18 | 31.27 | official | `51979a4` |
| selective | kn-attention | 3/50 | 3 | 123.16 | 123.12–123.19 | 123.30 | 80.14 | 42.46 | official | `51979a4` |
| combined | base | 3/50 | 3 | 111.90 | 111.90–111.97 | 112.08 | 80.18 | 31.17 | official | `51979a4` |
| combined | extras | 3/50 | 3 | 104.82 | 104.65–104.86 | 104.93 | 78.41 | 25.91 | official | `51979a4` |
| combined | bucketed | 3/50 | 3 | 107.05 | 106.99–107.15 | 107.20 | 79.65 | 26.89 | official | `51979a4` |
| combined | joint | 3/50 | 3 | 105.40 | 105.34–105.51 | 105.66 | — | — | official | `51979a4` |
| combined | vlm-kn | 3/50 | 3 | 104.03 | 103.95–104.04 | 104.15 | 77.65 | 25.85 | official | `51979a4` |
| combined | core | 3/50 | 3 | 105.87 | 105.86–105.88 | 106.02 | 78.70 | 26.67 | official | `51979a4` |
| combined-two-cam | core | 2/50 | 3 | 84.47 | 84.43–84.48 | 84.58 | 57.83 | 26.22 | official | `51979a4` |
| combined-two-cam | fast | 2/50 | 3 | 83.57 | 83.44–83.57 | 83.69 | 57.59 | 25.54 | official | `51979a4` |
| combined-two-cam | base | 2/50 | 3 | 90.39 | 90.32–90.40 | 90.54 | 59.20 | 30.67 | official | `51979a4` |
| combined-horizon-10 | base | 2/10 | 3 | 84.98 | 84.95–85.01 | 85.12 | 57.64 | 26.90 | official | `51979a4` |
| combined-horizon-10 | core | 2/10 | 3 | 80.02 | 80.01–80.04 | 80.16 | 56.70 | 22.95 | official | `51979a4` |
| combined-horizon-10 | fast | 2/10 | 3 | 79.30 | 79.28–79.33 | 79.46 | 56.69 | 22.22 | official | `51979a4` |
| combined-horizon-10 | core-pad32 | 2/10 | 3 | 81.95 | 81.94–82.05 | 82.06 | 56.74 | 24.83 | official | `51979a4` |

## Profile and interpretation

The timed probes measured 18.01 ms for SigLIP and 62.12 ms for Gemma. An isolated SigLIP
attention call took 0.25 ms with 72-wide heads and 0.21 ms with zero padding to 96.
The padded call retains the 72-wide attention scale and slices the output to the original
width. Gemma's 256-wide prefill attention took 0.32 ms with default dispatch and 0.40 ms
with forced fusion. The probes include an evaluation boundary and characterize individual
shapes. [MLX 0.32.4 Metal SDPA dispatch](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp#L366)

The 50-row gate projection took 0.84 ms across 18 checkpoint layers with `[N,K]` weights
and 0.52 ms with `[K,N]` weights. In the same sweep, K, V, and down projection times
increased from 0.21 to 0.36, 0.21 to 0.39, and 0.65 to 0.86 ms, respectively. Padding the
50-row gate GEMM to 64 gave 0.47 ms with the thin kernel. At 65 rows it took 0.61 ms.
The MLX thin dispatch for these transposed weights is limited to 64 rows. All selective
expert layouts and row-padding configurations increased end-to-end latency. Full expert
KN moved denoise from 31.30 to 48.17 ms. VLM KN helped in both the layout sweep and the
combined policy. [MLX 0.32.4 Metal matmul dispatch](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/matmul.cpp#L924)

The synthetic prompt has 48 valid tokens. Buckets of 8 and 16 remove 16 padding positions
from the original 32-token bucket and keep the key mask. They ran near 112 ms. Exact
trimming to the same 48 tokens enables maskless attention and a scalar RoPE offset,
reaching 109.70 ms.

The compiled plain graph contains 370 expert RMSNorm operations and 360 K/V
concatenations. MLX already fuses each GELU approximation with its up-projection
multiply. Combining the expert gated residual and adaptive RMSNorm in one kernel
moved denoise from 31.20 to 28.88 ms. The kernel rounds the gate, product, and residual
at the original points and performs normalization and modulation in float32. Fusing
VLM RMSNorm and the cast reduced prefill from 80.19 to 79.33 ms. Packing the expert heads
that share keys and mask into one query matrix reduced denoise to 30.61 ms.
Asynchronous prefill submission overlaps host denoise graph construction with GPU
prefill and reached 110.65 ms end-to-end.

Suffix-buffer updates and segmented attention increased end-to-end latency. MLX can
copy the input during a slice update when storage cannot be donated, and the segmented
path adds separate score and value matmuls. Forced fused expert SDPA took 126.23 ms
end-to-end. VLM projection fusion reached 110.63 ms and missed the bf16 mean-cosine
gate at 0.999601 against a minimum of 0.999658. [MLX dynamic slice update](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/gpu/primitives.cpp#L101)

## Correctness

All 28 tests passed on Studio with `MLX_ENABLE_TF32=0` at `8d12006`. The suite checks
dense and masked fp32 layers against the PyTorch reference at relative RMS 2e-4 and
compares each retained inference option with the plain path. The two tuned policies
also pass the 16-input bf16 gate against the PyTorch MPS trajectory.

On those 16 inputs the benchmark policy's mean relative RMS error against fp32 was
0.02673 for plain MLX, 0.02630 for tuned MLX, and 0.02690 for PyTorch MPS. The tuned
policy's mean cosine against fp32 was 0.999708, above the gate of 0.999658.

## FlashRT BF16 Metal comparison

FlashRT demonstrated fixed-shape π0.5 inference with a reusable Metal indirect command
buffer, TensorOps GEMMs, a dedicated 72-wide SigLIP attention kernel, split-KV decode
attention, and merged encoder gate/up projections. Its M5 Pro run reported a prepared
p50 of 140.79 ms with two cameras, horizon 10, ten steps, and a truncated 10-token
prompt. That run used a LIBERO checkpoint. The most relevant ideas for MLX are the
dedicated short-sequence SigLIP kernel and decode attention that parallelizes across
128-key tiles and merges FP32 partials. The latter is a different execution strategy
from materializing two logit segments and multiplying the two value matrices, which
lost in the MLX sweep. [FlashRT PR #247](https://github.com/flashrt-project/FlashRT/pull/247)

PR #253 adds bounded prompt-length replay using mutable extents and compact KV and
RoPE positions. Reusing the recorded plan across lengths is relevant for serving
inputs with variable prompts. The same PR reported 104.503 ms prepared p50 with its
exact-length INT8 SmoothQuant configuration on M5 Pro, alongside 141.535 ms for BF16
at the same shape. The Studio comparison below uses the merged BF16 build at
`b774cc11` and exact-length replay with `dynamic_prompt=False`. [FlashRT PR #253](https://github.com/flashrt-project/FlashRT/pull/253)

Both Studio backends load the same cached `pi05_base/model.safetensors`, process the same
two seed-0 views at 224×224, use the same token IDs and fixed noise, and return all 32
raw action channels to the CPU. Horizon 10 uses the prompt alone (12 tokens, 524 prefix
positions). Horizon 50 adds the discretized state (48 tokens, 560 prefix positions).
FlashRT uses its own BF16 conversion, which folds VLM norm scales into the projection
weights and pre-scales the action output projection by the Euler step. MLX uses the
existing precision policy, including its FP32 action and time heads. The exact same
checkpoint is the starting point for both conversions.
[FlashRT checkpoint conversion](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/frontends/torch/pi05_checkpoint.py)
[FlashRT MPS frontend](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/frontends/torch/pi05_mps.py)

- **End-to-end** starts with CPU RGB uint8 images, the prompt, normalized state, and
  fixed noise. It includes pixel normalization, tokenization, prompt embedding, input
  staging, all GPU work, and the raw CPU action result.
- **Prepared** starts with normalized host pixels, host prompt embeddings, and host
  noise in each backend's prepared dtypes. It includes input staging, the complete
  vision, prefill and denoising pass, and the raw CPU action result.

The adapter runs the shared tokenizer and pixel normalization before calling FlashRT's
native API for end-to-end timing. Both boundaries exclude checkpoint load, plan/graph setup, rendering, networking, and
action unnormalization. End-to-end and prepared calls produced identical outputs within
each backend before timing. On the fixed observation, FlashRT versus tuned MLX raw
action cosine was 0.999982 at horizon 10 and 0.999915 at horizon 50. Relative RMS was
0.00727 and 0.01372, respectively. The MLX test suite passed all 28 tests after factoring
the embedding-ready prefill path.

The comparison uses the same Studio described above, Apple Clang 21.0.0 and macOS SDK
27.0 for the FlashRT build, and PyTorch 2.14.1. Each result is the median of three
official run statistics with five warmups and 30 timed calls per run. The driver
rotates among the two implementations and two boundaries while holding the GPU lock,
and reruns contended cases. Both models remain loaded during the sweep. All rows were
recorded at benchmark commit `0f84159`.

| Horizon | Backend | Boundary | p50 (ms) | Run p50 range (ms) | p90 (ms) | Label |
|---:|---|---|---:|---:|---:|---|
| 10 | Tuned MLX | end-to-end | 78.97 | 78.97–78.98 | 79.10 | official |
| 10 | Tuned MLX | prepared | 78.84 | 78.75–78.89 | 78.95 | official |
| 10 | FlashRT Metal | end-to-end | 89.25 | 89.25–89.26 | 89.30 | official |
| 10 | FlashRT Metal | prepared | 88.95 | 88.94–88.95 | 88.97 | official |
| 50 | Tuned MLX | end-to-end | 83.40 | 83.37–83.49 | 83.59 | official |
| 50 | Tuned MLX | prepared | 83.24 | 83.20–83.32 | 83.35 | official |
| 50 | FlashRT Metal | end-to-end | 115.25 | 115.24–115.27 | 115.30 | official |
| 50 | FlashRT Metal | prepared | 114.88 | 114.88–114.90 | 114.91 | official |

FlashRT uses split-KV attention for these decode shapes at horizon 10 and its online
attention path at horizon 50. The rows measure the complete model under each boundary.
[FlashRT attention dispatch](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/hardware/apple_native/plan.py#L745)

### Reproduce the FlashRT comparison

From the repository root at `0f84159`, install the external checkout in the ignored scratch directory.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
mkdir -p .scratch
git clone https://github.com/flashrt-project/FlashRT.git .scratch/FlashRT
git -C .scratch/FlashRT switch --detach b774cc11bb866e1a593581ba889645b184c9f5e1
(
    cd .scratch/FlashRT
    bash scripts/apple/build_native.sh
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e '.[apple]' -e ../.. \
        'torch==2.14.1' 'mlx==0.32.4' 'numpy==2.5.4' 'sentencepiece==0.2.3' 'pillow==13.0.0'
)
flock "$HOME/.cache/openpi-mac/gpu.lock" \
    env -u MLX_ENABLE_TF32 -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION -u MTL_CAPTURE_ENABLED \
    bash -c '
        set -e
        for horizon in 10 50; do
            .scratch/FlashRT/.venv/bin/python bench/compare_flashrt.py \
                --flashrt .scratch/FlashRT --horizon "$horizon" --out ".scratch/flashrt-h$horizon.jsonl"
        done
    '
```

## FlashRT BF16 and SmoothQuant comparison

M5 Max Mac Studio, 40 GPU cores, macOS 27.2, MLX 0.32.4, PyTorch 2.14.1. OpenPI Mac `db4ee1f` and FlashRT `b774cc11`. Same pi05_base checkpoint, seed-0 synthetic RGB cameras, prompt token IDs, and noise. All cases run 10 steps, with 12 prompt tokens at horizon 10 and 48 at horizon 50. MLX uses the original tuned configuration with BF16 SigLIP GELU.

FlashRT uses exact-length Metal ICB plans. INT8 uses the all-eligible W8A8 setup with prefix-only SmoothQuant at alpha 0.5 and shape-matched synthetic seeds 1–4 for calibration. The plan records 108 quantized vision calls, 70 prefix calls and 720 decode calls. [FlashRT PR #253](https://github.com/flashrt-project/FlashRT/pull/253)

End-to-end includes preprocessing. Prepared starts from host pixels, prompt embeddings and noise. Both return raw CPU actions. The FP32 reference uses the standalone MLX model with TF32 disabled. For three cameras and horizon 50, the FP32 reference agreed with the cached PyTorch FP32 actions at 1.94e-6 relative RMS.

Each table entry summarizes three official interleaved runs under the GPU lock after five warmups and 30 timed calls each. P50 ranges show the lowest and highest run medians.

| Cameras | Horizon | Backend | Boundary | p50 (ms) | p50 range (ms) | p90 (ms) | Label |
|---:|---:|---|---|---:|---:|---:|---|
| 2 | 10 | Tuned MLX BF16 | end-to-end | 79.17 | 79.17–79.25 | 79.29 | official |
| 2 | 10 | Tuned MLX BF16 | prepared | 79.16 | 79.08–79.21 | 79.23 | official |
| 2 | 10 | FlashRT BF16 | end-to-end | 89.19 | 89.19–89.20 | 89.24 | official |
| 2 | 10 | FlashRT BF16 | prepared | 88.88 | 88.86–88.90 | 88.92 | official |
| 2 | 10 | FlashRT INT8 | end-to-end | 67.63 | 67.62–67.63 | 67.65 | official |
| 2 | 10 | FlashRT INT8 | prepared | 67.32 | 67.30–67.33 | 67.35 | official |
| 2 | 50 | Tuned MLX BF16 | end-to-end | 83.22 | 83.21–83.26 | 83.37 | official |
| 2 | 50 | Tuned MLX BF16 | prepared | 83.06 | 83.04–83.07 | 83.17 | official |
| 2 | 50 | FlashRT BF16 | end-to-end | 115.36 | 115.35–115.38 | 115.39 | official |
| 2 | 50 | FlashRT BF16 | prepared | 114.95 | 114.94–114.96 | 115.00 | official |
| 2 | 50 | FlashRT INT8 | end-to-end | 83.65 | 83.64–83.66 | 83.70 | official |
| 2 | 50 | FlashRT INT8 | prepared | 83.25 | 83.24–83.26 | 83.33 | official |
| 3 | 50 | Tuned MLX BF16 | end-to-end | 104.02 | 103.91–104.03 | 104.18 | official |
| 3 | 50 | Tuned MLX BF16 | prepared | 103.72 | 103.65–103.72 | 103.78 | official |
| 3 | 50 | FlashRT BF16 | end-to-end | 144.29 | 144.29–144.32 | 144.39 | official |
| 3 | 50 | FlashRT BF16 | prepared | 143.74 | 143.74–143.75 | 143.83 | official |
| 3 | 50 | FlashRT INT8 | end-to-end | 106.20 | 106.19–106.21 | 106.25 | official |
| 3 | 50 | FlashRT INT8 | prepared | 105.66 | 105.65–105.66 | 105.70 | official |

The driver retried four contended runs at 2/10, four at 2/50, and five at 3/50.

| Cameras | Horizon | Backend | Cosine vs MLX BF16 | Rel. RMS vs MLX BF16 | Cosine vs FP32 | Rel. RMS vs FP32 |
|---:|---:|---|---:|---:|---:|---:|
| 2 | 10 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999962 | 0.93% |
| 2 | 10 | FlashRT BF16 | 0.999982 | 0.73% | 0.999956 | 0.94% |
| 2 | 10 | FlashRT INT8 | 0.999413 | 3.67% | 0.999626 | 2.91% |
| 2 | 50 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999073 | 4.71% |
| 2 | 50 | FlashRT BF16 | 0.999915 | 1.37% | 0.999315 | 3.97% |
| 2 | 50 | FlashRT INT8 | 0.996493 | 9.13% | 0.997755 | 7.00% |
| 3 | 50 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999900 | 1.52% |
| 3 | 50 | FlashRT BF16 | 0.999850 | 1.93% | 0.999949 | 1.06% |
| 3 | 50 | FlashRT INT8 | 0.997054 | 7.86% | 0.997680 | 6.93% |

### Findings

FlashRT INT8 had 14.6% lower end-to-end latency than tuned MLX BF16 at two
cameras and horizon 10. Tuned MLX BF16 had the lowest median in both timing boundaries at
horizon 50 for both camera counts. Relative RMS is the norm of the action
difference divided by the norm of the reference, over all 32 raw action
channels of the single timed observation.

The native three-camera, horizon-50 case completed for FlashRT BF16 and INT8.
Direct Metal dispatch and ICB replay returned identical actions. Prepared and
end-to-end calls also returned identical actions within each backend. FlashRT's
shared pipeline permits both view counts and the native attention dispatch
uses the runtime count. [Shared pipeline](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/models/pi05/torch_pipeline.py#L40)
[Native vision dispatch](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/hardware/apple_native/plan.py#L692)

Both FlashRT variants used the INT8-enabled library built at
`b774cc11bb866e1a593581ba889645b184c9f5e1`. The BF16 plan uses the default
floating-point lowering. The standalone OpenPI Mac revision was
`db4ee1f80e105de19a52707c5dbff00696a02b43`.

The [raw comparison records](../results/flashrt_compare.jsonl) retain all 67 attempts.

### Reproduce the BF16 and SmoothQuant sweep

Run from the repository root on the M5 Max Mac Studio. The nested benchmark worktree
preserves the recorded OpenPI Mac source revision, and the driver remains outside
that worktree so the timing harness sees a clean tree.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
mkdir -p .scratch
scratch="$PWD/.scratch"
git worktree add --detach "$scratch/openpi-benchmark" db4ee1f80e105de19a52707c5dbff00696a02b43
cp bench/compare_flashrt_smoothquant.py "$scratch/"
git clone --filter=blob:none https://github.com/flashrt-project/FlashRT.git "$scratch/FlashRT"
git -C "$scratch/FlashRT" switch --detach b774cc11bb866e1a593581ba889645b184c9f5e1
(
    cd "$scratch/FlashRT"
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e '.[apple]' -e ../openpi-benchmark \
        'torch==2.14.1' 'mlx==0.32.4' 'numpy==2.5.4' \
        'sentencepiece==0.2.3' 'pillow==13.0.0'
    bash scripts/apple/build_native.sh .cache/apple-int8 --int8-experiment
)
```

Generate the three FP32 references and check the three-camera case. Then run the
timed sweep with the GPU lock held.

```bash
cd "$scratch/openpi-benchmark"
export PYTHONPATH="$PWD/src:$PWD/bench"
mkdir -p .scratch
for shape in 2:10 2:50 3:50; do
    cams=${shape%:*}
    horizon=${shape#*:}
    tag=c${cams}-h${horizon}
    flock "$HOME/.cache/openpi-mac/gpu.lock" env MLX_ENABLE_TF32=0 ../FlashRT/.venv/bin/python -u ../compare_flashrt_smoothquant.py \
        --flashrt ../FlashRT --cams "$cams" --horizon "$horizon" \
        --reference ".scratch/ref-$tag.npz" --out ".scratch/timing-$tag.jsonl" --mode reference
done
flock "$HOME/.cache/openpi-mac/gpu.lock" env -u MLX_ENABLE_TF32 ../FlashRT/.venv/bin/python -u ../compare_flashrt_smoothquant.py \
    --flashrt ../FlashRT --cams 3 --horizon 50 --reference .scratch/ref-c3-h50.npz \
    --out .scratch/timing-c3-h50.jsonl --mode check

flock "$HOME/.cache/openpi-mac/gpu.lock" \
    env -u MLX_ENABLE_TF32 -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION \
        -u MTL_CAPTURE_ENABLED -u PYTORCH_MPS_TRACE_SIGNPOSTS bash -c '
    set -e
    for shape in 2:10 2:50 3:50; do
        cams=${shape%:*}
        horizon=${shape#*:}
        tag=c${cams}-h${horizon}
        ../FlashRT/.venv/bin/python -u ../compare_flashrt_smoothquant.py \
            --flashrt ../FlashRT --cams "$cams" --horizon "$horizon" \
            --reference ".scratch/ref-$tag.npz" --out ".scratch/timing-$tag.jsonl"
    done
'
```

## Reproduction

Run from the repository root in a clean checkout on the Mac Studio at the table's commit. The rejected flags
remain available in the experiment commits. The helpers below hold the GPU lock for
a full sweep and write records to the ignored scratch directory.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
uv sync
uv sync --group dev
mkdir -p .scratch
sweep() {
    local name="$1"
    shift
    flock "$HOME/.cache/openpi-mac/gpu.lock" uv run python bench/ab.py \
        --lock-held --rounds=3 --official --no-fidelity --idle-before=4 \
        --out=".scratch/$name.jsonl" "$@"
}

core="--bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap"
extra="--siglip-pad-heads --expert-attention packed --fuse expert"
tuned="$core $extra --kn vlm"
libero="--cams 2 --horizon 10 --no-discrete-state-input"
```

For the retained code at `8d12006`, verify and benchmark the proposed settings.

```bash
MLX_ENABLE_TF32=0 uv run --group dev pytest tests -q
sweep final-three base="--steps 10 --cams 3" tuned="--steps 10 --cams 3 $tuned"
sweep final-two base="--steps 10 --cams 2" tuned="--steps 10 --cams 2 $tuned"
sweep final-libero-shape base="--steps 10 $libero" tuned="--steps 10 $libero $tuned"
```

Use the same settings from Python on a loaded bf16 model.

```python
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, fuse_projections, kn_layout

fuse_projections(model, parts=("expert",))
kn_layout(model, parts=("vlm",))
policy = Policy(model, cfg=PolicyConfig(
    token_bucket=0,
    fused_vlm_norm=True,
    fused_expert_residual=True,
    siglip_pad_heads=True,
    expert_attention="packed",
    evaluation="overlap",
))
```

For the first experiment groups at `ecc3abf`, use the stage and operator profiler
and the following interleaved runs.

```bash
flock "$HOME/.cache/openpi-mac/gpu.lock" uv run python bench/profile_mlx.py
sweep initial base="" fuse-expert="--fuse expert" kn="--kn expert" \
    kn-fuse="--kn expert --fuse expert" fuse-vlm="--fuse vlm" kn-vlm="--kn vlm" \
    exact-tokens="--bucket 0" eager="--no-compile"
sweep attention base="" kn="--kn expert" vision-fuse="--fuse vision" pad-heads="--siglip-pad-heads" \
    vlm-packed="--vlm-attention packed" vlm-fused="--vlm-attention fused" \
    expert-packed="--expert-attention packed" expert-fused="--expert-attention fused" \
    segmented="--expert-attention segmented" update-static="--update-kv static" \
    update-dynamic="--update-kv dynamic" vlm-norm="--fused-vlm-norm" \
    expert-norm="--fused-expert-norm" expert-residual="--fused-expert-residual" \
    overlap="--evaluation overlap" joint="--evaluation joint" bucket-16="--bucket 16" bucket-8="--bucket 8"
sweep two-cam base="--cams 2" kn="--cams 2 --kn expert" kn-fuse="--cams 2 --kn expert --fuse expert"
sweep horizon-10 base="$libero" kn="$libero --kn expert" kn-fuse="$libero --kn expert --fuse expert"
```

For the projection and combination experiments at `51979a4`, run the projection
probes and these groups.

```bash
flock "$HOME/.cache/openpi-mac/gpu.lock" uv run python bench/profile_mlx.py --expert-matmul
sweep selective base="" kn-gate-up="--kn expert --kn-projections gate_proj+up_proj" \
    kn-attention="--kn expert --kn-projections q_proj+k_proj+v_proj+o_proj" \
    kn-down="--kn expert --kn-projections down_proj" pad64="--expert-gemm-rows 64" \
    pad65="--expert-gemm-rows 65" pad96="--expert-gemm-rows 96"
norms="--fused-vlm-norm --fused-expert-residual"
sweep combined base="" core="$core" extras="$core $extra" \
    bucketed="$norms $extra --bucket 16 --evaluation overlap" \
    joint="$norms $extra --bucket 0 --evaluation joint" vlm-kn="$tuned"
sweep combined-two-cam base="--cams 2" core="--cams 2 $core" fast="--cams 2 $tuned"
sweep combined-horizon-10 base="$libero" core="$libero $core" fast="$libero $tuned" \
    core-pad32="$libero $core --expert-gemm-rows 32"
```
