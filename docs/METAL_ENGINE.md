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
uv run --no-sync pytest tests/test_metal_engine.py tests/test_metal_engine_simd.py     # kernel parity against MLX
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
`~/.cache/openpi-mac/pi05_libero` (or `OPENPI_MAC_FP32_CHECKPOINT`) and, on GPUs with tensor units, the INT8
calibration file for its MLX control, at `.scratch/libero-calibration.safetensors` or
`OPENPI_MAC_LIBERO_CALIBRATION`.

Building needs the Metal toolchain of Xcode 26.2 or later, and running needs macOS 26.2. The build fixes that deployment target:
for an older target the tensor kernels compile without a warning and return wrong results. Fast math stays off:
fused elementwise epilogues only reproduce MLX's bf16 rounding sequence without reassociation.

### Two kernel sets

`build.sh` writes two Metal libraries, and the host picks one at run time from the GPU family:

| GPU | Library | Matrix products |
|---|---|---|
| Apple family 10 and later (M5) | `pi05.metallib` | Metal 4 tensor operations on the GPU's tensor units |
| Earlier families (tested on M4 Pro and M4 Max) | `pi05_simd.metallib` | `simdgroup_matrix` 8x8 blocks on the shader cores |

`OPENPI_MAC_METAL_KERNELS=simd` forces the second set on an M5. `bench/run.py` records the set it ran as
`kernels`. Both sets share the host, the stages and the normalization kernels. Weight layout, GEMMs and
attention dispatches differ.

## Layout

| Piece | File | Notes |
|---|---|---|
| Host | `host/engine.mm` | Buffers, pipelines with function constants, recorded programs replayed as serial or concurrent compute encoders; GPU start/end times per run |
| GEMMs | `kernels/gemm.metal`, `gemm_thin.metal`, `gemm_f32.metal` | MLX's NAX loops (vendored, MIT) with fused epilogues; float32 TF32 path for the action projections |
| Attention | `kernels/attention.metal` | MLX NAX full attention kernels; softmax phase of the action expert's attention |
| Without tensor units | `kernels/simd/`, `simd.py` | GEMM on weights packed in 32-column panels, SigLIP attention (MLX's steel kernel, vendored, MIT), two-dispatch attention for the prefix and the expert |
| Norms | `kernels/norms.metal` | Gemma RMSNorm / adaptive RMSNorm with the gated residual; LayerNorm |
| Other | `rope.metal`, `vision.metal`, `activations.h` | RoPE, patch embedding, GELU and its bf16 lookup table |
| Stages | `vision.py`, `prefill.py`, `expert.py`, `engine.py` | Record each stage into one program per (cameras, prompt length) |
| Weights | `weights.py` | Reads `model.safetensors` with NumPy; computes the adaRMS modulations of the fixed time grid |

## Results

M5 Max Mac Studio (40 GPU cores), LIBERO checkpoint, two cameras, horizon 10, ten flow steps, a 12-token
prompt, CPU uint8 images, text, state and noise in, raw CPU actions out. The MLX policy is `--tuned
--expert-attention split-kv`, BF16, run by the same harness in the same interleaved rounds.

This page compares BF16 only. The engine has no INT8 path. The rounds also timed the INT8-prefix MLX
policy, which does different arithmetic and is not compared here; its results are in the records and
[PERF.md](PERF.md).

### Latency and memory

`bench/metal_engine.sh`: three interleaved rounds of 30 timed calls after 5 warmups. Each cell is the
median over the official rounds of that round's statistic. Footprint is the peak physical footprint of the
whole process. ([Records](../results/metal_engine_timing.jsonl), contended attempts included. The table reads the rows at
`f4a420b`; earlier rows are from an earlier version of the engine.)

<!--table results/metal_engine_timing.jsonl{label=official,env.git_commit=f4a420b}
cols: - | median(result.median_ms) | median(result.p90_ms) | median(result.memory.peak_phys_footprint_gb)
cmp: vary=result.framework
-->
| Policy | Median latency (ms) | p90 (ms) | Peak footprint (GB) |
|---|---:|---:|---:|
| Metal engine, BF16<!--row:{result.framework=metal-engine}--> | 60.51 | 60.57 | 10.51 |
| MLX tuned BF16<!--row:{result.framework=mlx,result.prefill_quant=null}--> | 79.14 | 79.27 | 9.50 |

The engine's device memory, from Metal's allocation count and its own buffer accounting:

<!--table results/metal_engine_timing.jsonl{label=official,result.framework=metal-engine,env.git_commit=f4a420b}
cols: - | median(result.peak_mem_gb) | median(result.active_mem_gb) | median(result.memory.weight_gb) | median(result.memory.working_gb) | median(result.memory.kv_gb)
-->
| Policy | Peak device (GB) | Active device (GB) | Weights and tables (GB) | Working buffers (GB) | KV cache (GB) |
|---|---:|---:|---:|---:|---:|
| Metal engine, BF16<!--row:{result.framework=metal-engine}--> | 5.54 | 5.54 | 5.42 | 0.13 | 0.02 |

The engine allocates its buffers by the end of the first call for a given prompt length. The KV cache is part of the working buffers. The
token embedding table stays in a memory-mapped file read by the CPU, so the device figures exclude it.
MLX's device counters cover a different set of allocations and are not set beside these.

### Action error

Relative RMS of raw actions against the FP32 MLX policy, mean over 16 synthetic inputs (generated images,
state and noise with one fixed prompt, `src/openpi_mac/sample.py`), both against one saved
reference ([records](../results/metal_engine_accuracy.jsonl)).

<!--table results/metal_engine_accuracy.jsonl{env.git_commit=f4a420b}
cols: - | mean_rel_rms
-->
| Policy | Mean relative RMS error |
|---|---:|
| Metal engine, BF16<!--row:{engine=metal}--> | 0.0096 |
| MLX tuned BF16<!--row:{engine=mlx,prefill_quant=null}--> | 0.0105 |

### Closed loop

With `--engine metal` served by `openpi_mac.serving`, the engine solved LIBERO-10 in 460 of 500<!--rec:L:result.successes;result.episodes-->
episodes (92.0%<!--rec:L:result.successes/result.episodes*100-->, 95% Wilson interval
89.3–94.1%<!--rec:L:result.wilson95[0]*100;result.wilson95[1]*100-->; 50 trials per task, server seed 0, client
seed 7, replanning every 5 steps;
[record](../results/metal_engine_libero.jsonl) at `f4a420b`). <!--src L=results/metal_engine_libero.jsonl{env.git_commit=f4a420b}-->

After `bash scripts/libero_env.sh`:

```sh
uv run --no-sync python bench/libero_eval.py --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 \
    --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets --engine metal --suites libero_10 \
    --trials 50 --tag metal-engine-bf16 --records .scratch/metal_engine_libero.jsonl
```

## Other Macs

`bench/metal_engine.sh` ran the same workload on each Mac below: three interleaved official rounds of 30 timed calls after 5 warmups
for each policy, and scored the action error over the same 16 inputs against the FP32 reference computed on the M5 Max. The
columns are those of the tables above. Records: [timing](../results/metal_engine_timing.jsonl), contended attempts included,
[action error](../results/metal_engine_accuracy.jsonl) and [time per stage](../results/metal_engine_roofline.jsonl).

### M4 Pro

20 GPU cores. The engine ran its `simdgroup_matrix` kernels.

<!--table results/metal_engine_timing.jsonl{label=official,env.machine=Apple M4 Pro,env.git_commit=5dd8c35}
cols: - | median(result.median_ms) | median(result.p90_ms) | median(result.memory.peak_phys_footprint_gb)
cmp: vary=result.framework
-->
| Policy | Median latency (ms) | p90 (ms) | Peak footprint (GB) |
|---|---:|---:|---:|
| Metal engine, BF16<!--row:{result.framework=metal-engine}--> | 382.4 | 382.9 | 10.69 |
| MLX tuned BF16<!--row:{result.framework=mlx}--> | 430.7 | 431.0 | 9.12 |

<!--table results/metal_engine_accuracy.jsonl{env.machine=Apple M4 Pro,env.git_commit=5dd8c35}
cols: - | mean_rel_rms
-->
| Policy | Mean relative RMS error |
|---|---:|
| Metal engine, BF16<!--row:{engine=metal}--> | 0.0100 |
| MLX tuned BF16<!--row:{engine=mlx}--> | 0.0096 |

Median GPU time per stage, in one official profile of 30 runs per stage: 64.8 ms<!--rec:MP:median(result.stages.vision.gpu_ms)--> for SigLIP, 281.3 ms<!--rec:MP:median(result.stages.prefill.gpu_ms)--> for the Gemma
prefix and 35.8 ms<!--rec:MP:median(result.stages.denoise.gpu_ms)--> for the action expert.
<!--src MP=results/metal_engine_roofline.jsonl{label=official,env.machine=Apple M4 Pro,env.git_commit=5dd8c35}-->

## Speed

Every stage records into one list of dispatches per (camera count, prompt length). Each chunk encodes that
list into two new Metal command buffers. The host writes pixels, token embeddings and noise into shared buffers and reads the actions back.
Beyond reproducing MLX's kernels, the engine:

- picks its own output tiles for the prefix and SigLIP GEMMs (`ops.TUNED_TILES`). A tile changes
  which threadgroup computes an element but not its summation order, so outputs stay identical;
- pads the action expert's 10 rows to 16 so the few-row GEMMs take their aligned path with 16-row
  tiles (rows are independent; the padding rows never reach the cache or the real rows);
- runs prefix attention in 16-query blocks instead of 64;
- fuses biases, residual adds, GELU and q/k/v head padding into GEMM epilogues, and RoPE and the KV-cache
  write into the q/k/v projections of the prefix and the action expert;
- reads GELU from a table of its value for every bf16 input, filled on the GPU by the kernels' own formula
  when the first chunk is recorded;
- runs a last GEMM tile of at most 16 rows on 16-row blocks, and launches the prefix MLP's tile rows in
  groups that divide the two-camera prefix evenly, so each group shares its weight reads;
- computes the action expert's attention in two dispatches, float32 scores and then softmax times values,
  with the key blocks split over the simdgroups of a threadgroup;
- stores SigLIP's attention output without the head padding, normalizes with vector loads, and embeds 32
  patches per threadgroup so the patch weights are read fewer times;
- commits the first dispatches while the host still encodes the rest.

The output tiles, the 16-query prefix attention blocks, the short last tile, the grouped tile rows and the SigLIP head padding in this list
belong to the tensor kernels. The rest applies to both kernel sets. The `simdgroup_matrix` set also:

- stores weights as 32-column panels, so each threadgroup reads its part of the weights in order;
- computes 16 rows by 32 columns per threadgroup with a float32 accumulator and bf16 inputs;
- spreads K over several simdgroups in the action expert's few-row GEMMs, to give the GPU more parallel work;
- reads RoPE's sines and cosines from a table filled on the GPU when the first chunk is recorded;
- computes prefix attention in two dispatches like the expert's.

### Each change alone

Every change below was switched on by itself on the M5 Max at `5b61134`, where the engine without any of them is the first
row: three interleaved official rounds of 30 timed calls after 5 warmups, with the inputs and timing boundary of
the latency table above. Kept changes are always on in the current engine, and the others were removed.
([Records](../results/metal_engine_options_timing.jsonl), contended attempts included. The driver,
`bench/metal_engine_options.sh`, is in that revision.)

<!--table results/metal_engine_options_timing.jsonl{label=official}
cols: - | - | median(result.median_ms) | min(result.median_ms) | max(result.median_ms) | median(result.gpu_median_ms)
-->
| Change | Kept | Median latency (ms) | Lowest round (ms) | Highest round (ms) | Median GPU time (ms) |
|---|---|---:|---:|---:|---:|
| none (the engine at `5b61134`)<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-base}--> | – | 67.99 | 67.82 | 68.00 | 67.08 |
| GELU from a bf16 table<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-gelu_table-true}--> | yes | 64.80 | 64.79 | 64.99 | 63.90 |
| Expert attention as float32 scores, then softmax times values on 9 simdgroups<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-score_attention-9}--> | yes | 66.61 | 66.53 | 66.63 | 65.73 |
| Prefix MLP tiles: rows launched in groups of 3 and 9, and 64-column down tiles<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-mlp_tiles-true}--> | yes | 67.19 | 66.98 | 67.24 | 66.29 |
| Last GEMM tile of at most 16 rows on 16-row blocks<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-short_tail-true}--> | yes | 67.47 | 67.36 | 67.55 | 66.58 |
| First 30 dispatches committed while the host encodes the rest<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-first_commit-30}--> | yes | 67.70 | 67.47 | 67.85 | 67.22 |
| SigLIP layer norm with vector loads and stores<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-vector_norm-true}--> | yes | 67.73 | 67.62 | 67.81 | 66.84 |
| SigLIP attention stores its output without head padding<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-fused_unpad-true}--> | yes | 67.76 | 67.75 | 67.86 | 66.88 |
| Prefix q, k, v, RoPE and KV-cache write in one GEMM<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-prefix_qkv-true}--> | yes | 67.79 | 67.76 | 67.96 | 66.91 |
| Patch embedding with 32 patches per threadgroup<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-patch_rows-32}--> | yes | 67.80 | 67.72 | 68.05 | 66.89 |
| First flow step on a second queue, following prefix layers 8 and 15<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-first_step-8-15}--> | no | 67.86 | 67.75 | 68.00 | 67.31 |
| Host polls for completion instead of sleeping<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-poll-true}--> | no | 67.92 | 67.77 | 67.96 | 67.08 |
| Concurrent encoder with explicit barriers<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-concurrent-true}--> | no | 69.27 | 69.13 | 69.33 | 67.83 |
| Adaptive norm and gated residual inside the expert's projections<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-fused_norm-true}--> | no | 71.31 | 71.25 | 71.42 | 70.48 |
| SigLIP on one command queue per camera<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-camera_queues-true}--> | no | 71.64 | 71.55 | 71.77 | 71.12 |
| Split-KV attention reduced inside the split kernel<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-fused_reduce-true}--> | no | 72.78 | 72.74 | 72.80 | 71.91 |
| Next 4.2 MB<!--spec:results/metal_engine_options_timing.jsonl--> of expert weights read into the system cache during attention<!--row:{name=metal_engine_pi05_bf16_s10_c2_ab-prefetch_mb-4-2}--> | no | 74.59 | 74.51 | 74.65 | 73.61 |

Each change is recorded at the one setting named. Where a change's rounds overlap the first row's, three rounds do not resolve it by itself. The latency table
above has all kept changes together.

Other ideas:

- **Overlapping camera two's vision with camera one's prefix.** Prefix attention is bidirectional over both
  cameras and the text, so it cannot start before both cameras are encoded. The per-camera queues and the early
  first flow step in the table are the overlaps that were tried instead.
- **Indirect command buffers.** Not built. The engine call takes 0.26 ms<!--rec:H:median(result.engine_median_ms)-median(result.gpu_median_ms)--> beyond its GPU time (difference of the
  medians). <!--src H=results/metal_engine_timing.jsonl{label=official,env.git_commit=f4a420b,result.framework=metal-engine}-->
- **SigLIP on the Neural Engine, concurrent with the GPU** (`bench/ane_vision.py`). One camera in fp16 Core ML, allowed
  the CPU and the Neural Engine, has a median of 27.23 ms<!--rec:N:median(result.ane_1_camera.median_ms)--> ([records](../results/metal_engine_ane_vision.jsonl)). The
  prefix would wait for it longer than for the whole SigLIP stage in the table below. <!--src N=results/metal_engine_ane_vision.jsonl{label=official,env.git_commit=2fdfc71}-->
- **Text rows on the CPU's matrix unit** (`bench/cpu_tail.py`). For one prefix layer, Accelerate's float32 products of the
  12 text rows have a median of 5.52 ms<!--rec:P:result.cpu_text_rows_gate_up.median_ms--> for the gate and up weights and 3.30 ms<!--rec:P:result.cpu_text_rows_down.median_ms--> for the down
  weights ([records](../results/metal_engine_cpu_tail.jsonl)). The GPU would wait for them in each of 17 layers, for longer than the whole prefix stage
  takes in the table below. <!--src P=results/metal_engine_cpu_tail.jsonl{label=official}-->

### Time per stage

`bench/roofline.py` sets each stage's GPU time against a reference: its arithmetic at the best GEMM rate measured on the
machine, or its weight reads at the best measured bandwidth, whichever takes longer. The bandwidth is measured on data
larger than the caches. An expert projection repeated alone can run below its reference, probably because its weights
stay in the system cache; the records hold those times as well. Each cell is the median of three official profiles, each with 30
runs per stage ([records](../results/metal_engine_roofline.jsonl); the `floor` fields are the reference).

<!--src RF=results/metal_engine_roofline.jsonl{label=official,env.git_commit=2fdfc71}-->

| Stage | GPU time (ms) | Reference time (ms) | Reference set by |
|---|---:|---:|---|
| SigLIP, two cameras | 9.42<!--rec:RF:median(result.stages.vision.gpu_ms)--> | 7.00<!--rec:RF:median(result.stages.vision.compute_floor_ms)--> | compute |
| Gemma prefix | 35.15<!--rec:RF:median(result.stages.prefill.gpu_ms)--> | 31.81<!--rec:RF:median(result.stages.prefill.compute_floor_ms)--> | compute |
| Action expert, ten steps | 15.38<!--rec:RF:median(result.stages.denoise.gpu_ms)--> | 11.19<!--rec:RF:median(result.stages.denoise.memory_floor_ms)--> | memory |

## Numerics

The GEMM kernels follow MLX 0.32.5's thin / split-K / regular NAX routing (`ops.matmul`), with the
engine's own output tiles where listed above. At horizon 10 the SigLIP attention kernel is MLX's choice; the prefix
and the action expert differ, below. `tests/test_metal_engine.py` compares the GEMM, attention, normalization, RoPE and
action-head kernels with the MLX operations they replace, and requires bit-exact outputs with these
exceptions:

- the action expert's few-row GEMMs, alone and fused with GELU or RoPE: nearly all elements bit-exact, within the
  test's tolerances (partial sums are added in another order);
- the action expert's attention. Its error against a float64 reference may be at most 1.02<!--spec:tests/test_metal_engine.py--> times
  MLX's in the test;
- prefix attention and the patch convolution, held to a tolerance.

No test compares a whole chunk with MLX; the action-error table is the end-to-end check. Fusions round where
the separate MLX operations round: GELU(gate)·up in the gate/up epilogue, residual adds in the output
projections, q/k/v + RoPE + KV-cache write in the fused projections of the prefix and the expert, bias in the SigLIP linears.

Known differences from MLX:

- Prefix attention (head dim 256, no mask): MLX runs it unfused (bf16 scores, softmax, matmul); the
  engine runs the fused NAX kernel, which keeps scores in float32. On random inputs of the model's shape
  the test requires the engine to be at least as close to a float32 reference as MLX is.
- Expert attention: MLX splits the keys over threadgroups and merges their partial outputs in a second
  kernel. The engine merges other key groups inside one threadgroup, so sums round in another order.
- MLX runs float32 matmuls in TF32 on the tensor units (`MLX_ENABLE_TF32` defaults to 1). The action
  projections are float32 linears, and the engine reproduces that path.
- The adaRMS modulations are computed at load time in float64 and rounded to float32 (MLX computes
  them in float32).
- The SigLIP patch embedding is a float32 convolution summed in a different order than MLX's.
- Above horizon 16 MLX's split-KV option falls back to packed attention; the engine keeps its own expert
  attention. That path has no latency or action-error record (`bench/run.py` defaults to horizon 50, so pass `--horizon 10`).

### Without tensor units

`tests/test_metal_engine_simd.py` makes the same checks for the second kernel set. On an M5 it runs them with MLX set
to take its route for an M4 Pro. The GEMMs follow the steel GEMM that MLX 0.32.5 runs on Pro and Max GPUs, including
its split of K into partitions, and the prefix and SigLIP GEMMs are bit-exact there. MLX picks other tiles or split limits on
base and Ultra GPUs, so some SigLIP products differ in rare elements, within the test's tolerance. The adaRMS modulations and the patch
embedding differ from MLX as listed above. The other exceptions:

- the expert's few-row GEMMs, held to the same tolerance, because MLX sends them to a matrix-vector kernel with another summation order;
- prefix and expert attention, which keep scores in float32. The test bounds their error against a float64 reference.

On these GPUs MLX has no split-KV or TF32 kernel for this model. Its `split-kv` setting runs the action expert's attention unfused
with bf16 scores, and the action projections are plain float32 products in both. `--tuned` leaves SigLIP's heads 72 wide there,
because the 96-wide padding serves only MLX's tensor-unit attention kernel.
