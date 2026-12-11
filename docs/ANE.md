# π0.5 on MLX and the Neural Engine

Measurements use an M4 Max with a 40-core GPU, 48 GB of unified memory, macOS 26.6.2,
MLX 0.32.4 and Core ML Tools 9.0. The M4 Pro confirmation remained blocked by its shared GPU lock.

The policy can send the first camera, several cameras, or every camera to Core ML. It keeps the
original camera order when it joins the projected image tokens. The MLX policy is the default.

## Design

The exporter reads the converted MLX checkpoint, restores the patch convolution's
output-input-height-width layout, and builds a batch-one Core ML program. It uses fp16,
channel-first 1×1 convolutions for linear projections, and one attention chain per head. The late
SigLIP residual reaches roughly 700. Scaling the input to LayerNorm by 1/32 keeps its variance
computation in fp16 range. On the M4 Max, Core ML's `CPU_AND_NE` compute plan assigns all 1,870
operations with a reported device to the Neural Engine.

An ANE worker serially encodes its assigned views. The calling thread submits the remaining SigLIP
batch and the language embedding on the GPU while the worker runs. The policy joins the projected
features, casts them to the model dtype, then runs the usual bidirectional Gemma prefix and action
denoising. Missing views are dropped before partitioning. The token bucket and prefix mask are
shared with the plain policy.

Full prefix attention reads valid keys from every camera and the prompt. Before vision completes,
the GPU can embed language and compute its first layer's token-local projections. Later language
hidden states depend on the images. At 64 language tokens the first Q/K/V projections total about
0.67 GFLOP. For comparison, one SigLIP view costs about 220 GFLOP and the 832-token Gemma prefix
costs about 3.2 TFLOP.

A caller that already has the next observation can submit its vision work while processing the
current chunk. The benchmark submits the next observation at the start of each GPU iteration. Its
completion interval measures sustained throughput. Request latency starts at that observation's own
submission and includes the wait for the previous chunk. This schedule requires independent
observations that are available early, such as queued camera frames.

## Engine measurements

The profile uses actual π0.5 weights. One SigLIP frame costs about 220 GFLOP. One 832-token
Gemma MLP is 167.5 GFLOP. Splitting its expansion channels partitions its gate and up projections
and the matching input columns of its down projection. The runtime sums the partial down
projections in float32 and casts back to bf16 before the residual add.

The ANE program covers 4,096 of the 16,384 channels by default. Each block's compute plan places
its three convolutions, GELU and multiply on the ANE. At each layer the GPU produces the normalized
hidden state, then runs its remaining MLP channels while Core ML processes the same input. Only
the first 17 layers need an MLP. The final layer produces keys and values.
The policy uses at most 18 Core ML programs for a single prefix shape. Prior M4 Max experiments
reached the single-process residency limit at about 128 programs.

Public Core ML takes a packed host input at each layer. The 832×2,048 fp16 activation is 3.41 MB,
so a transfer at hundreds of GB/s would take tens of microseconds. Layout conversion, synchronization
and dispatch make the observed handoff much longer. Earlier M4 Max streaming measurements reached
446 GB/s on the GPU by itself and 454 GB/s aggregate with the ANE active (431 on GPU and 23 on ANE).
Those results favor overlapping compute in prefill. The bandwidth-heavy action denoising stays on MLX.

Three official M4 Max profile rounds at `1e83bc4` each used five warmups and 30 timed calls per
case. The rates count matrix operations and divide them by elapsed time, including dispatch
and host transfers where applicable.

| Work | Engine | Median (spread), ms | p90, ms | Effective TFLOP/s |
|---|---|---:|---:|---:|
| SigLIP, one view | GPU | 23.53 (23.50–23.55) | 23.64 | 9.36 |
| SigLIP, two views | GPU | 39.97 (39.96–39.98) | 40.00 | 11.02 |
| SigLIP, three views | GPU | 55.58 (55.57–55.60) | 55.63 | 11.88 |
| SigLIP, one view | ANE | 32.01 (32.01–32.01) | 32.03 | 6.88 |
| SigLIP, three serial views | ANE | 96.25 (96.22–96.25) | 96.30 | 6.86 |
| SigLIP, one ANE view and two GPU views | GPU + ANE | 40.02 (40.02–40.03) | 40.05 | 16.50 |
| First Gemma layer's language Q/K/V | GPU | 0.78 (0.73–0.82) | 0.88 | 0.86 |
| Gemma MLP, all channels | GPU | 16.57 (15.00–16.67) | 16.73 | 10.11 |
| Gemma MLP, 4,096 channels | ANE | 6.43 (6.40–6.52) | 6.49 | 6.51 |
| Gemma MLP, 1,024 channels with shared-memory IPC | CPU SME, fp32 | 13.12 (13.09–13.16) | 13.26 | 0.80 |
| Gemma MLP, all channels | GPU + ANE | 12.21 (11.20–12.24) | 12.73 | 13.72 |
| Gemma MLP, all channels | GPU + ANE + CPU | 16.35 (16.25–16.38) | 16.70 | 10.24 |
| One activation round trip | GPU ↔ host | 1.81 (1.74–1.84) | 1.87 | |

The three-engine probe runs the first Gemma layer's actual MLP on all three engines concurrently.
A separate process executes the CPU work so it can overlap with MLX GPU scheduling. The CPU owns
6.25% of the expansion channels. Its 13.12 ms slice became the critical path after joining the
three results. The fp16 CPU probe also landed near 0.81 TFLOP/s. The policy's Gemma option uses
the two-engine split.

A CPU-only sample of an 832×2,048 by 2,048×1,024 fp32 projection reached Accelerate's
`cblas_sgemm$NEWLAPACK`. Disassembling the sampled inner loop in `libBLAS.dylib` showed SME
`fmopa` instructions accumulating into ZA tiles.

The compiled GPU Gemma prefix measured 263.27 ms in this profile. Eager Gemma with an explicit
wait at each layer measured 328.75 ms. That comparison includes the change in graph scheduling.
The full action-chunk A/B measures how much of the layer-local MLP saving survives the handoffs.

## Synchronous camera split

Three official rounds on the M4 Max used five warmups and 30 timed chunks per variant, alternating
the policies inside every iteration. Times are in milliseconds. The spread is the range of the
three per-round medians.

| Variant | Median (spread) | p90 | Prefill | Denoise | Label | Commit | Machine |
|---|---:|---:|---:|---:|---|---|---|
| GPU only | 479.41 (461.26–499.46) | 489.74 | 375.80 | 103.39 | official | `13b8ac5` | M4 Max |
| ANE, one camera | 459.23 (440.44–478.82) | 469.85 | 355.29 | 103.42 | official | `13b8ac5` | M4 Max |
| ANE, two cameras | 467.99 (449.22–484.00) | 474.51 | 365.79 | 102.15 | official | `13b8ac5` | M4 Max |

The one-camera split saved 20.18–20.82 ms in each of the three rounds. The effective GPU vision
rate increases with camera batching. One ANE frame can complete within the time needed for the
two-camera GPU batch. Two serial ANE frames take longer than either stage of that one-camera split.

## Synchronous Gemma split

The 4,096-channel Gemma blocks and one camera together saved 70.04–75.67 ms per round in
the initial comparison. The benchmark rotates all four variants inside each iteration. The same
five warmups and 30 timed chunks apply to each variant in each of the three official rounds.

| Variant | Median (spread), ms | p90 | Prefill | Denoise | Label | Commit | Machine |
|---|---:|---:|---:|---:|---|---|---|
| GPU only | 501.63 (470.22–502.33) | 507.20 | 392.63 | 107.32 | official | `7df9105` | M4 Max |
| ANE, one camera | 479.46 (451.67–480.73) | 487.44 | 370.27 | 107.49 | official | `7df9105` | M4 Max |
| ANE, Gemma MLP blocks | 441.55 (414.61–444.56) | 458.28 | 336.11 | 105.03 | official | `7df9105` | M4 Max |
| ANE, one camera and Gemma MLP blocks | 426.44 (400.18–426.66) | 439.20 | 317.34 | 106.09 | official | `7df9105` | M4 Max |

The comparison after the SigLIP GELU precision change confirmed the same ordering. One ANE
camera plus the Gemma blocks saved 68.25–76.22 ms in the three official rounds. Its median
latency fell from 498.51 ms to 422.29 ms, a 15.3% reduction. In one of those rounds its p90 was
501.25 ms versus 485.22 ms for GPU only. The two other rounds had a lower p90 with ANE.

| Variant | Median (spread), ms | p90 | Prefill | Denoise | Label | Commit | Machine |
|---|---:|---:|---:|---:|---|---|---|
| GPU only | 498.51 (472.28–499.76) | 504.73 | 390.59 | 106.79 | official | `d3fdc79` | M4 Max |
| ANE, one camera | 476.65 (452.37–477.80) | 484.62 | 368.64 | 106.95 | official | `d3fdc79` | M4 Max |
| ANE, Gemma MLP blocks | 439.99 (420.37–443.09) | 455.30 | 334.52 | 105.13 | official | `d3fdc79` | M4 Max |
| ANE, one camera and Gemma MLP blocks | 422.29 (404.03–424.18) | 440.68 | 314.33 | 105.43 | official | `d3fdc79` | M4 Max |

## Sustained completion rate

These M4 Max runs alternated policies in separate benchmark processes. Each row uses three official
runs with five warmups and 30 timed chunks. All times are in milliseconds. The spread is the range
of the three per-run medians, and the p90 is the median of the three per-run p90s.

| Variant | Completion median (spread) | Completion p90 | Prefill | Denoise | Chunks/s | Request median / p90 | Label | Commit | Machine |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| GPU only | 476.01 (417.03–476.27) | 487.81 | 373.29 | 101.42 | 2.202 | 476.01 / 487.81 | official | `d572237` | M4 Max |
| ANE, all three cameras inline | 432.47 (429.97–440.79) | 449.75 | 349.42 | 83.36 | 2.270 | 432.47 / 449.75 | official | `d572237` | M4 Max |
| ANE, three cameras one chunk ahead | 347.10 (335.58–353.63) | 421.02 | 262.12 | 86.80 | 2.796 | 691.49 / 837.78 | official | `d572237` | M4 Max |

The GPU-only run medians varied by 59 ms even with official labels. The separate
iteration-interleaved comparison shares that variation across the synchronous camera splits.
Pipeline prefill includes any time still spent waiting for the ANE when the GPU starts a chunk.

## Numerical fidelity

These measurements were made with SigLIP's GELU evaluated in float32 on the GPU, now the opt-in
`PolicyConfig(siglip_gelu_fp32=True)` (`bench/run.py --siglip-gelu-fp32`); the default keeps openpi's
activation-dtype GELU, which the LIBERO results used.

The 16-trajectory comparison uses MLX fp32 actions as the reference. The existing threshold
allows mean relative RMS up to 1.25 times the PyTorch MPS bf16 error, and mean cosine at most
0.0001 below the corresponding PyTorch value. The direct GPU/ANE comparisons also measure
relative RMS and cosine for projected vision features and final actions.

On the M4 Max, the original GPU-only path scored 0.03679 relative RMS against fp32. Evaluating
SigLIP's approximate GELU in float32 and rounding its output back to the activation dtype lowered
that error to 0.02610 in the ablation. PyTorch MPS bf16 scored 0.02690. The vision transformer
still uses bf16 weights and matrix multiplications.

| Comparison on the 16 trajectories | Mean relative RMS | Mean cosine |
|---|---:|---:|
| ANE vision features vs GPU bf16, 48 views | 0.010673 | 0.999943 |
| GPU bf16 vision features vs fp32, 48 views | 0.009197 | 0.999958 |
| ANE vision actions vs GPU bf16 | 0.023738 | 0.999797 |
| ANE vision actions vs fp32 | 0.019625 | 0.999815 |
| Gemma split actions vs GPU bf16 | 0.023475 | 0.999562 |
| Gemma split actions vs fp32 | 0.024830 | 0.999775 |
| One ANE camera and Gemma split actions vs GPU bf16 | 0.023702 | 0.999542 |
| One ANE camera and Gemma split actions vs fp32 | 0.027400 | 0.999693 |
| GPU bf16 actions vs fp32, padded prefix | 0.028071 | 0.999568 |
| GPU bf16 actions vs fp32, trimmed prompt | 0.026104 | 0.999743 |
| PyTorch MPS bf16 actions vs fp32 | 0.026901 | 0.999758 |

The Gemma comparison uses a padded 832-token prefix with a key mask. The full suite passed
15 tests on the M4 Max, including the combined Gemma and one-camera ANE path over all 16 inputs.

## Reproduction

Run these commands from `mac/` on the benchmark machine.

```sh
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
uv sync --group dev --extra ane
mkdir -p .scratch
lock="$HOME/.cache/openpi-mac/gpu.lock"
ckpt="$HOME/.cache/openpi-mac/pi05_base_mlx_bf16"

flock "$lock" uv run --extra ane python -m openpi_mac.ane.export "$ckpt" --plan
flock "$lock" .venv/bin/python bench/ane_profile.py
```

Export a separate package from the corresponding MLX weights when changing checkpoints. Set
`PolicyConfig(ane_model=...)` to use it. Set `ane_cameras=1` for the single-camera split.

```python
policy = Policy(model, cfg=PolicyConfig(ane_model=package))
pending = policy.submit_vision(next_images)
actions = policy(pending, next_prompt, next_state)
```

For the action-chunk A/B, run the following sequence at least three times. Repeat until each
variant has three official records. The recorded runs used the default seed, bf16, three
cameras, bucket 32, 10 flow steps and a 50-action horizon.

```sh
run() {
    tag="$1"
    shift
    flock "$lock" .venv/bin/python bench/run.py mlx \
        --cams 3 --steps 10 --warmup 5 --iters 30 --idle-before 7 \
        --out .scratch/ab.jsonl --tag "$tag" "$@"
}
run gpu
run ane1 --vision ane --ane-cameras 1
run ane2 --vision ane --ane-cameras 2
run ane-all --vision ane
run pipeline --vision ane --pipeline
```

The iteration-interleaved comparison rotates the GPU-only, one-camera and two-camera splits
through the same warmup and timing windows.

```sh
flock "$lock" .venv/bin/python bench/ane_ab.py --cams 3
```

Add `--wait-idle 60` to recheck the harness's contention gate for up to a minute before each round.

Export Gemma blocks and compare placement combinations at the 832-token prefix shape with these commands.

```sh
gemma="$HOME/.cache/openpi-mac/ane/pi05_base_gemma_t832"
flock "$lock" .venv/bin/python -m openpi_mac.ane.gemma "$ckpt" "$gemma" --tokens 832 --channels 4096 --plan
flock "$lock" .venv/bin/python bench/ane_ab.py --ane-gemma "$gemma" --out .scratch/gemma-ab.jsonl
flock "$lock" .venv/bin/python bench/run.py mlx --vision ane --ane-cameras 1 --ane-gemma "$gemma" \
    --out .scratch/gemma-single.jsonl
```

Set `PolicyConfig(ane_gemma=...)` to use the directory. Prefix lengths without matching Core ML
blocks run Gemma on MLX. The GPU MLPs use unfused, unquantized weights.

The third official round at `d3fdc79` was collected in a retry of that same benchmark with
`--rounds 1 --idle-before 13 --out .scratch/gemma-final-extra.jsonl`.

For parity, place the original `pi05_base/model.safetensors` and the reference files
`parity/ref_pi05_fp32.npz` and `parity/traj_pi05_bf16_mps.npz` under the cache directory. The ANE
test loads the Core ML package exported above. Set `OPENPI_MAC_ANE_MODEL` if it resides elsewhere.

```sh
flock "$lock" uv run --group dev pytest tests -q
```
