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
| 3 | 50 | Plain | 3 | 112.05 | 112.02–112.06 | 112.18 | 80.21 | 31.30 | official | `66a4199` |
| 3 | 50 | Tuned | 3 | **104.08** | 103.95–104.12 | 104.16 | 77.66 | 25.90 | official | `66a4199` |
| 2 | 50 | Plain | 3 | 90.31 | 90.31–90.52 | 90.46 | 59.21 | 30.68 | official | `66a4199` |
| 2 | 50 | Tuned | 3 | **83.50** | 83.47–83.62 | 83.59 | 57.61 | 25.48 | official | `66a4199` |
| 2 | 10 | Plain | 3 | 85.01 | 84.90–85.05 | 85.17 | 57.67 | 26.89 | official | `66a4199` |
| 2 | 10 | Tuned | 3 | **79.34** | 79.20–79.35 | 79.55 | 56.66 | 22.21 | official | `66a4199` |

### Experiment sweeps

| Session | Variant | Cams/H | Runs | Median (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| initial | kn | 3/50 | 3 | 128.77 | 128.76–128.80 | 128.95 | 80.06 | 48.17 | official | `aef5310` |
| initial | fuse-vlm | 3/50 | 3 | 110.63 | 110.59–110.75 | 110.72 | 78.98 | 31.13 | official | `aef5310` |
| initial | exact-tokens | 3/50 | 3 | 109.70 | 109.68–109.89 | 109.85 | 79.09 | 30.09 | official | `aef5310` |
| initial | base | 3/50 | 3 | 111.99 | 111.89–112.02 | 112.13 | 80.17 | 31.30 | official | `aef5310` |
| initial | eager | 3/50 | 3 | 120.37 | 120.33–120.41 | 120.56 | 83.26 | 36.55 | official | `aef5310` |
| initial | fuse-expert | 3/50 | 3 | 111.59 | 111.48–111.60 | 111.71 | 80.10 | 30.94 | official | `aef5310` |
| initial | kn-fuse | 3/50 | 3 | 125.76 | 125.71–125.76 | 125.92 | 80.10 | 45.13 | official | `aef5310` |
| initial | kn-vlm | 3/50 | 3 | 111.32 | 111.27–111.42 | 111.45 | 79.60 | 31.20 | official | `aef5310` |
| attention | kn | 3/50 | 3 | 128.77 | 128.71–128.91 | 128.89 | 80.06 | 48.21 | official | `aef5310` |
| attention | vision-fuse | 3/50 | 3 | 111.92 | 111.90–111.97 | 112.06 | 80.16 | 31.22 | official | `aef5310` |
| attention | vlm-packed | 3/50 | 3 | 112.84 | 112.75–112.99 | 112.96 | 81.10 | 31.24 | official | `aef5310` |
| attention | vlm-fused | 3/50 | 3 | 112.07 | 112.01–112.16 | 112.21 | 80.37 | 31.14 | official | `aef5310` |
| attention | expert-packed | 3/50 | 3 | 111.36 | 111.28–111.40 | 111.48 | 80.18 | 30.61 | official | `aef5310` |
| attention | expert-fused | 3/50 | 3 | 126.23 | 126.15–126.26 | 126.40 | 80.16 | 45.63 | official | `aef5310` |
| attention | update-static | 3/50 | 3 | 112.75 | 112.70–112.78 | 112.89 | 80.21 | 31.99 | official | `aef5310` |
| attention | update-dynamic | 3/50 | 3 | 112.44 | 112.34–112.44 | 112.55 | 80.21 | 31.68 | official | `aef5310` |
| attention | vlm-norm | 3/50 | 3 | 111.08 | 110.99–111.14 | 111.18 | 79.33 | 31.20 | official | `aef5310` |
| attention | expert-norm | 3/50 | 3 | 110.06 | 110.00–110.09 | 110.20 | 80.19 | 29.35 | official | `aef5310` |
| attention | expert-residual | 3/50 | 3 | 109.58 | 109.51–109.64 | 109.75 | 80.18 | 28.88 | official | `aef5310` |
| attention | overlap | 3/50 | 3 | 110.65 | 110.57–110.70 | 110.82 | 80.19 | 29.91 | official | `aef5310` |
| attention | joint | 3/50 | 3 | 111.11 | 111.05–111.31 | 111.26 | — | — | official | `aef5310` |
| attention | bucket-16 | 3/50 | 3 | 111.92 | 111.88–111.95 | 112.04 | 80.23 | 31.16 | official | `aef5310` |
| attention | bucket-8 | 3/50 | 3 | 111.86 | 111.84–111.90 | 111.96 | 80.22 | 31.10 | official | `aef5310` |
| attention | base | 3/50 | 3 | 111.94 | 111.84–112.01 | 112.05 | 80.19 | 31.20 | official | `aef5310` |
| attention | pad-heads | 3/50 | 3 | 111.57 | 111.51–111.64 | 111.68 | 79.74 | 31.31 | official | `aef5310` |
| attention | segmented | 3/50 | 3 | 113.69 | 113.57–113.70 | 113.80 | 80.16 | 32.94 | official | `aef5310` |
| two-cam | base | 2/50 | 3 | 90.34 | 90.32–90.41 | 90.51 | 59.21 | 30.66 | official | `aef5310` |
| two-cam | kn-fuse | 2/50 | 3 | 104.24 | 104.22–104.31 | 104.44 | 59.17 | 44.62 | official | `aef5310` |
| two-cam | kn | 2/50 | 3 | 107.12 | 107.04–107.15 | 107.27 | 59.07 | 47.50 | official | `aef5310` |
| horizon-10 | base | 2/10 | 3 | 85.00 | 84.92–85.01 | 85.10 | 57.66 | 26.85 | official | `aef5310` |
| horizon-10 | kn-fuse | 2/10 | 3 | 101.88 | 101.78–101.90 | 102.03 | 57.82 | 43.65 | official | `aef5310` |
| horizon-10 | kn | 2/10 | 3 | 104.78 | 104.75–104.79 | 105.01 | 57.70 | 46.65 | official | `aef5310` |
| selective | kn-gate-up | 3/50 | 3 | 114.96 | 114.90–114.97 | 115.08 | 80.15 | 34.25 | official | `e83c192` |
| selective | kn-down | 3/50 | 3 | 115.53 | 115.47–115.62 | 115.68 | 80.15 | 34.82 | official | `e83c192` |
| selective | pad64 | 3/50 | 3 | 114.33 | 114.22–114.40 | 114.40 | 80.22 | 33.59 | official | `e83c192` |
| selective | pad65 | 3/50 | 3 | 132.64 | 132.62–132.67 | 132.84 | 80.20 | 51.87 | official | `e83c192` |
| selective | pad96 | 3/50 | 3 | 131.77 | 131.59–131.82 | 131.96 | 80.24 | 51.00 | official | `e83c192` |
| selective | base | 3/50 | 3 | 111.95 | 111.94–112.11 | 112.10 | 80.18 | 31.27 | official | `e83c192` |
| selective | kn-attention | 3/50 | 3 | 123.16 | 123.12–123.19 | 123.30 | 80.14 | 42.46 | official | `e83c192` |
| combined | base | 3/50 | 3 | 111.90 | 111.90–111.97 | 112.08 | 80.18 | 31.17 | official | `e83c192` |
| combined | extras | 3/50 | 3 | 104.82 | 104.65–104.86 | 104.93 | 78.41 | 25.91 | official | `e83c192` |
| combined | bucketed | 3/50 | 3 | 107.05 | 106.99–107.15 | 107.20 | 79.65 | 26.89 | official | `e83c192` |
| combined | joint | 3/50 | 3 | 105.40 | 105.34–105.51 | 105.66 | — | — | official | `e83c192` |
| combined | vlm-kn | 3/50 | 3 | 104.03 | 103.95–104.04 | 104.15 | 77.65 | 25.85 | official | `e83c192` |
| combined | core | 3/50 | 3 | 105.87 | 105.86–105.88 | 106.02 | 78.70 | 26.67 | official | `e83c192` |
| combined-two-cam | core | 2/50 | 3 | 84.47 | 84.43–84.48 | 84.58 | 57.83 | 26.22 | official | `e83c192` |
| combined-two-cam | fast | 2/50 | 3 | 83.57 | 83.44–83.57 | 83.69 | 57.59 | 25.54 | official | `e83c192` |
| combined-two-cam | base | 2/50 | 3 | 90.39 | 90.32–90.40 | 90.54 | 59.20 | 30.67 | official | `e83c192` |
| combined-horizon-10 | base | 2/10 | 3 | 84.98 | 84.95–85.01 | 85.12 | 57.64 | 26.90 | official | `e83c192` |
| combined-horizon-10 | core | 2/10 | 3 | 80.02 | 80.01–80.04 | 80.16 | 56.70 | 22.95 | official | `e83c192` |
| combined-horizon-10 | fast | 2/10 | 3 | 79.30 | 79.28–79.33 | 79.46 | 56.69 | 22.22 | official | `e83c192` |
| combined-horizon-10 | core-pad32 | 2/10 | 3 | 81.95 | 81.94–82.05 | 82.06 | 56.74 | 24.83 | official | `e83c192` |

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

All 28 tests passed on Studio with `MLX_ENABLE_TF32=0` at `66a4199`. The suite checks
dense and masked fp32 layers against the PyTorch reference at relative RMS 2e-4 and
compares each retained inference option with the plain path. The two tuned policies
also pass the 16-input bf16 gate against the PyTorch MPS trajectory.

On those 16 inputs the benchmark policy's mean relative RMS error against fp32 was
0.02673 for plain MLX, 0.02630 for tuned MLX, and 0.02690 for PyTorch MPS. The tuned
policy's mean cosine against fp32 was 0.999708, above the gate of 0.999658.

## Reproduction

Run from `mac/` in a clean Studio checkout at the table's commit. The rejected flags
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

For the retained code at `66a4199`, verify and benchmark the proposed settings.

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

For the first experiment groups at `aef5310`, use the stage and operator profiler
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

For the projection and combination experiments at `e83c192`, run the projection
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
