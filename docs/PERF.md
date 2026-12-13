# π0.5 inference performance

## M5 Max Mac Studio

The [latency records](../results/mlx_m5_max.jsonl) were captured on a 128 GiB M5 Max Mac Studio running macOS 27.2, Python 3.12.13 and MLX 0.32.4. The [provenance table](../results/README.md) maps the recorded source revision to standalone commit `8d12006`. Both variants used compiled MLX with bf16 transformer weights, fp32 action and time projections, bf16 SigLIP GELU and ten Euler updates.

Each invocation of the MLX policy starts at CPU uint8 RGB images, task text, normalized state and fixed noise, and finishes with the full raw action chunk on the CPU. Tokenization, pixel scaling and device synchronization are timed. Image capture, server queueing, websocket transport and output unnormalization are outside the boundary. Each run warmed up five times and timed 30 calls. The table reports the median of the three qualifying run medians, with their range. The round records also include rejected attempts and the original telemetry.

**Hypothesis.** Removing padded text and reducing the cost of expert normalization and attention might shorten a policy call while preserving the action trajectory. The investigation changed individual options before combining them. It used deterministic synthetic observations for development. Closed-loop LIBERO is a separate evaluation.

| Cameras | Horizon | Valid text tokens | Plain median (run range), ms |
|---:|---:|---:|---:|
| 2 | 10 | 12 | 85.01 (84.90–85.05) |
| 2 | 50 | 48 | 90.31 (90.31–90.52) |
| 3 | 50 | 48 | 112.05 (112.02–112.06) |

These are baseline timings for the synthetic `pi05_base` workload. The original tuned bf16 sweep and plain bf16 LIBERO trials have separate records. The calibrated INT8 investigation below adds matched full-checkpoint action-error measurements and a closed-loop LIBERO-10 run for the grouped horizon-10 configuration. The historical raw attempts retain variants, rejected rounds and telemetry. [Final timing records](../results/mlx_m5_max.jsonl) · [Suite records](../results/libero.jsonl)

### Negative results

On the same three-camera, horizon-50, ten-step bf16 workload, storing all expert projections in KN layout increased the median, as did padding expert GEMMs to 65 rows. Splitting attention into segments and updating a suffix KV buffer also failed to improve the plain baseline. The individual-option sweeps include the losing variants, interleaved baselines and contended attempts. Historical options that were subsequently removed can be run at the standalone revision on each record. [All experiment attempts](../results/mlx_m5_max_experiments.jsonl) · [Historical driver and commands](https://github.com/noahjohnson0/openpi-mac/blob/34c1fab/docs/PERF.md)

## Compiled BF16 prefill with three cameras

The fixed workload uses the public `pi05_base` checkpoint and a deterministic
synthetic LoRA merged before inference. It uses three 224 × 224 images,
a 14-dimensional state, horizon 20, 68 valid text tokens, and ten flow
steps. The tuned control encodes the three images as a single SigLIP batch
and computes the prefix K/V once for all denoise steps.

The end-to-end boundary starts with CPU images, text, normalized state and
fixed noise, and ends with the raw CPU action chunk. On the M5 Max Mac
Studio, MLX and mlx-metal 0.32.4 ran three official interleaved rounds
with five warmups and 30 timed calls per run at `23cd5cc`. The table
uses the median and range of the run medians. The p90 and prefill
columns are medians of the corresponding run statistics.
[Raw timing records](../results/prefill_bf16_m5_timing.jsonl)

| Configuration | End-to-end p50 (range), ms | End-to-end p90, ms | Prefill p50, ms |
|---|---:|---:|---:|
| Tuned control | 103.96 (103.93–103.98) | 104.07 | 79.36 |
| Fuse Gemma prefix projections | 103.54 (103.50–103.65) | 103.70 | 78.79 |
| Force fused Gemma SDPA | 105.22 (105.09–105.25) | 105.38 | 80.54 |
| Compile vision independently | 104.10 (104.03–104.12) | 104.26 | 79.43 |
| Store Gemma prefix weights in NK layout | 104.54 (104.52–104.57) | 104.72 | 79.74 |
| Use native-width SigLIP heads | 104.11 (104.04–104.12) | 104.24 | 79.48 |

The tested fusion combines Q/K/V and gate/up projections and keeps the same
BF16 matmul policy. It is the only fixed-shape variant whose end-to-end
range fell below the tuned control's range. The serving option is
`--tuned --fuse vlm+expert`. The timing record also retains the attempts
rejected by the idle-system gate.

The full-checkpoint suite at `9bac30b` passed the FP32 layerwise check,
the 16-input BF16 comparison against PyTorch, and the split-prefill
comparison against the plain BF16 policy. It ran on the M5 Max with
`MLX_ENABLE_TF32=0`. [Full test report](../results/prefill_bf16_m5_parity.xml)

### Stage profile and changing text lengths

Each stage has its own evaluated device-input boundary. Batched SigLIP
includes the multimodal projector. Token embedding includes language
scaling. Gemma takes prepared image and text embeddings and returns
prefix K/V. Each row summarizes three official runs.
[Stage records](../results/prefill_bf16_m5_stages.jsonl)

| Mac Studio stage | p50 (run range), ms | p90, ms |
|---|---:|---:|
| SigLIP, three images together | 17.58 (17.58–17.60) | 17.71 |
| Token embedding | 0.18 (0.16–0.19) | 0.23 |
| Gemma prefix | 61.81 (61.80–61.86) | 61.96 |
| Whole prefill | 79.25 (79.20–79.30) | 79.40 |
| SigLIP, three serial images | 24.26 (24.24–24.30) | 24.73 |

The varying-state profile warms one state shape and then evaluates 30
state seeds per run. The fixture had ten exact text lengths, which fit into
one stored shape with `--bucket 32`. Splitting compilation reuses the
vision trace across those text lengths. Bucketing gives the lowest p90
on this sequence, with a higher median than the exact-length control.
Each row summarizes three official runs. The records retain the valid
and stored token lengths for every request and all contended attempts.
[Varying-state records](../results/prefill_bf16_m5_shapes.jsonl) ·
[Trace test](../tests/test_serving.py)

| Mac Studio varying-state prefill | Stored text shapes | p50 (run range), ms | p90 (run range), ms |
|---|---:|---:|---:|
| Tuned control | 10 | 79.55 (79.51–79.60) | 83.56 (83.53–105.97) |
| Compile vision independently | 10 | 79.49 (79.46–79.53) | 80.90 (80.86–80.94) |
| Bucket text to a multiple of 32 | 1 | 80.41 (80.41–80.43) | 80.53 (80.52–80.55) |

### Full-checkpoint action error

The action comparison uses 16 fixed inputs and all 32 raw output channels.
The FP32 reference disables TF32 and uses the same generated adapter. The
tuned BF16 comparison uses the converted checkpoint and the same schedule.
Independent compilation matched the tuned raw actions across the fixture.
Forced fused SDPA and native-width SigLIP exceeded the existing 2.2% BF16
relative RMS tolerance on at least one input. Projection fusion and both
bucket settings were within the 2.2% relative RMS and 0.9997 cosine
thresholds on every input. [Per-input action errors](../results/prefill_bf16_m5_accuracy.jsonl)

| Configuration | Mean relative RMS vs FP32 | Max relative RMS vs tuned BF16 | Min cosine vs tuned BF16 |
|---|---:|---:|---:|
| Tuned control | 1.73% | 0.00% | 1.000000 |
| Compile vision independently | 1.73% | 0.00% | 1.000000 |
| Bucket text to a multiple of 16 | 1.72% | 0.36% | 0.999994 |
| Bucket text to a multiple of 32 | 1.72% | 0.38% | 0.999995 |
| Force fused Gemma SDPA | 1.56% | 2.47% | 0.999716 |
| Store Gemma prefix weights in NK layout | 1.73% | 0.00% | 1.000000 |
| Use native-width SigLIP heads | 1.60% | 3.71% | 0.999328 |
| Fuse Gemma prefix projections | 1.89% | 1.43% | 0.999906 |

The M4 Pro attempts encountered a GPU already at 98–99% utilization and
carry contended labels. [M4 Pro diagnostic attempts](../results/prefill_bf16_m4_diagnostics.jsonl)

### Reproduce the fixed-shape sweep

Run in Bash from the repository root with the converted checkpoint and
tokenizer in the model cache. The fixture generator creates a synthetic
adapter. Each command acquires one GPU lock. The A/B driver uses
`--lock-held` when called under `flock`.

```bash
git switch --detach 23cd5cc
uv sync --locked --python 3.12 --group dev
export PYTHONPATH="$PWD/src:$PWD/bench"
unset MLX_ENABLE_TF32
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
lock="$cache/gpu.lock"
mkdir -p .scratch/fixture
flock "$lock" .venv/bin/python -c \
    'from pathlib import Path; from rtc_verify import synthesize; synthesize(Path(".scratch/fixture"))'
adapter=".scratch/fixture/adapter.safetensors"
printf -v common '%q ' --adapter "$adapter" --cams 3 --horizon 20 --state-dim 14 --discrete-state-input --seed 0
printf -v core '%q ' --fuse expert --fused-vlm-norm --fused-expert-residual \
    --expert-attention packed --siglip-bf16-gelu --evaluation overlap
flock "$lock" .venv/bin/python -u bench/ab.py --lock-held --rounds 3 --official \
    --max-retries 36 --idle-before 5 --no-fidelity --out .scratch/prefill_timing.jsonl \
    "tuned=$common --tuned" "fused-sdpa=$common --tuned --fused-prefix-attention" \
    "split-prefill=$common --tuned --split-prefill" "nk-layout=$common$core --bucket 0 --siglip-pad-heads" \
    "native-vision=$common$core --kn vlm --bucket 0" "fused-vlm=$common --tuned --fuse vlm+expert"
```

Profile the same prepared inputs with the tuned settings and then
change the input geometry. Use the same fixture generator and GPU lock.
For the serial SigLIP comparison, add `--serial-vision --stage siglip`.
For the varying-state comparison, repeat the last command with
`--split-prefill` and with `--bucket 32` in separate invocations and give
each variant a distinct tag.

```bash
flock "$lock" .venv/bin/python -u bench/prefill_profile.py --tuned \
    --adapter "$adapter" --round 1 --tag batched --idle-before 8 --out .scratch/prefill_stages.jsonl
flock "$lock" .venv/bin/python -u bench/prefill_profile.py --tuned \
    --adapter "$adapter" --stage prefill --vary-state --round 1 --tag tuned --idle-before 8 \
    --out .scratch/prefill_shapes.jsonl
```

The action scorer uses the original FP32 checkpoint as its reference
and the converted BF16 checkpoint as its candidate. The reference and
candidate both merge the generated adapter. Repeat the scoring command
with the corresponding inference flags for each option. Use
`--tuned --bucket 16` and `--tuned --bucket 32` for the bucket comparisons.

```bash
git switch --detach 9bac30b
geometry=(--checkpoint "$cache/pi05_base" --adapter "$adapter" \
          --cams 3 --horizon 20 --state-dim 14 --discrete-state-input --seeds 16)
flock "$lock" env MLX_ENABLE_TF32=0 .venv/bin/python -u bench/policy_accuracy.py "${geometry[@]}" \
    --save-reference --out .scratch/prefill_fp32.npz
flock "$lock" env -u MLX_ENABLE_TF32 .venv/bin/python -u bench/policy_accuracy.py "${geometry[@]}" \
    --reference .scratch/prefill_fp32.npz --candidate-checkpoint "$cache/pi05_base_mlx_bf16" \
    --tuned --compare-tuned-bf16 --out .scratch/prefill_accuracy.jsonl
```

## Shipped inference settings

The server, rollout runner and MLX benchmark share the [same option parser and policy construction](../src/openpi_mac/inference_options.py). To reproduce the historical plain computation, pass `--siglip-bf16-gelu`. The current default evaluates this activation in fp32. For the tuned computation, add the following options to the same command.

```bash
--bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap \
    --siglip-pad-heads --expert-attention packed --fuse expert --kn vlm
```

A bucket size of zero trims to the exact number of valid tokens. The plain setting rounds to a bucket of 32. Packed expert attention groups heads sharing a key/value head. Overlap submits prefill before constructing denoising work. The projection options fuse the expert projections and transpose VLM linear weights. [Runtime](../src/openpi_mac/mlx_pi/runtime.py)

## Numerical checks

The weight-free CPU tests compare the actual client wire protocol, resize, task text and discrete-state tokenization, robot transforms, and dummy-model action chunks with padded and trimmed inputs. Full-checkpoint tests compare vision, prefix K/V, expert layers, first velocity and actions against a reference dump. Their fp32 relative RMS threshold is 0.0002 per group with TF32 disabled. This is a test threshold. Historical dumps used the vendored PyTorch implementation, which has an exact denoising time grid. The upstream comparator below uses the pinned PyTorch implementation on the same prepared observations. [Serving tests](../tests/test_serving.py) · [Parity tests](../tests/test_parity.py) · [Reference generator](../scripts/dump_reference.py)

**Direct upstream CPU check.** On an Apple M5 with a 10-core GPU and 16 GiB of memory, both implementations ran on CPU in fp32. A deterministic small model used two valid camera views, one masked view, four valid text tokens in six positions, horizon 10 and ten flow steps. Against pinned upstream PyTorch the relative RMS over the whole raw action chunk was **5.71 × 10⁻⁷**, with maximum absolute error **2.26 × 10⁻⁶**. The record includes the generated weight digest and seeds. This measures the small model on shared prepared inputs. Full-checkpoint fp32 parity requires a separate run. [Raw measurement](../results/upstream_fixture.jsonl) · [Fixture](../tests/test_upstream_model.py)

## INT8 fidelity investigation

The all-projection experiment found its largest vision errors in the SigLIP down projections. The retained policy keeps SigLIP in BF16 and quantizes the Gemma prefix. Layer, projection and calibration ablations remain available with their measured source revisions. [Diagnostic records](../results/mlx_int8_bisect.jsonl) · [Historical methods](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/PERF.md#int8-fidelity-investigation)

### Retained inference configuration

SigLIP and the action expert stay in BF16. At horizon 10, the Gemma prefix
uses calibrated row-wise W8A8 projections. The 17 down projections accumulate
four 4096-channel INT8 blocks, with independent per-token and per-output
scales in each block. Larger horizons use BF16 down projections because the
grouped policy increased action error there. The explicit
`--prefill-quant metal-int8-selective` option keeps down projections in BF16
at any horizon. Both options leave the ordinary BF16 policy as the default.

The server uses the same inference settings as the H10 benchmark. After
creating the LIBERO calibration and MLX 0.32.5 environment below, run it from the
repository root with the LIBERO checkpoint.

```bash
.scratch/venv-0325/bin/python -m openpi_mac.serving.server --config pi05_libero \
    --checkpoint "$HOME/.cache/openpi-mac/pi05_libero_mlx_bf16" \
    --norm-stats "$HOME/.cache/openpi-mac/pi05_libero_jax/assets" --steps 10 \
    --tuned --expert-attention split-kv --prefill-quant metal-int8 \
    --prefill-calibration .scratch/libero-calibration.safetensors
```

### Action fidelity of the corrected configuration

| Checkpoint and observations | Policy | Cosine vs BF16 | Rel. RMS vs BF16 | Cosine vs FP32 | Rel. RMS vs FP32 |
|---|---|---:|---:|---:|---:|
| pi05_base, fixed 2 cameras / H10 | Grouped down | 0.999701 | 2.51% | 0.999811 | 1.96% |
| pi05_base, fixed 2 cameras / H10 | BF16 down | 0.999896 | 1.45% | 0.999938 | 1.13% |
| pi05_base, 36 real observations | Grouped down | 0.999668 | 2.65% | 0.999605 | 2.81% |
| pi05_base, 33 reserved real observations | Grouped down | 0.999583 | 2.90% | 0.999583 | 2.89% |
| pi05_libero, 36 real observations | Grouped down | 0.999990 | 0.46% | 0.999987 | 0.52% |
| pi05_libero, 33 reserved real observations | Grouped down | 0.999991 | 0.44% | 0.999987 | 0.51% |
| pi05_base, fixed 2 cameras / H50 | BF16 down | 0.999688 | 2.68% | 0.999458 | 3.40% |
| pi05_base, fixed 3 cameras / H50 | BF16 down | 0.999763 | 2.19% | 0.999803 | 2.02% |

Grouped down projections were 10.22% and 5.32% from FP32 in the two
horizon-50 fixtures. The retained horizon-50 policy uses the BF16 down
path shown in the table. The fixed-input rows compare all 32 action channels.
The real-observation rows compare the seven channels used by LIBERO. The
grouped path's largest single-chunk error on `pi05_libero` was 1.01% against
FP32 across both real-image sets. On the reserved `pi05_base` set the
largest individual error was 50.85%, with a minimum cosine of 0.947783.
That chunk was episode 473, frame 0. Its FP32 action RMS was 0.03858 and the
largest channel error was 0.05305. The BF16-down option reduced the error on
that chunk to 11.11%. Its largest channel error was 0.01420. Tuned BF16's
largest relative RMS error across the reserved set was 10.48%.
[Raw accuracy records](../results/mlx_int8_accuracy.jsonl)

### Closed-loop acceptance

At the earlier revision the grouped horizon-10 configuration completed LIBERO-10 at **460/500 (92.0%)**.
Its 95% Wilson interval was 89.29–94.07%. The historical BF16 score
was 456/500 (91.2%), with a 95% Wilson interval of 88.39–93.38%. These are descriptive intervals for the fixed task set. The run used ten tasks with
50 trials each, the `pi05_libero` checkpoint, and revision `31e5462`.
The merged serving path at `08edb4c` completed **473/500 (94.6%)** with a
95% Wilson interval of 92.26–96.26%. Its inference and benchmark source
matches the merge on `main` at `1854f40`. The rerun used the same calibration
digest, checkpoint and evaluation protocol. The archived task rates from
the original run recover its integer success counts.
Prompt lengths use the matching task strings and tokenizer in the plain run.
The calibration digest matches the retained file and the grouped accuracy records.
[INT8 records](../results/libero_int8.jsonl) and [BF16 records](../results/libero.jsonl).

### Corrected configuration timing

The corrected H10 path measured **66.92 ms end to end** and **66.79 ms
prepared** at the synthetic two-camera shape on the M5 Max Mac Studio.
The end-to-end median is 16.1% lower than the tuned MLX BF16 control
from this sweep. The H50 rows use BF16 Gemma down projections and
packed expert attention. They measure fixed-shape latency. The earlier H50
action-error rows used split-KV. Closed-loop acceptance applies to the H10 LIBERO configuration.

Each row summarizes three official runs with five warmups and 30 timed calls.
The sweep interleaved configurations within each round under the GPU lock.
The host recorded Spotlight indexing as disabled. The harness retained contended attempts. Only official records at `e1e7206` contribute to the table.
Published revision `e1e7206` has the same executable files used for the sweep. The rollout command archived at that revision uses portable paths.
[Post-fix timing records](../results/mlx_int8_corrected.jsonl)

| Cameras | Horizon | Policy | Boundary | p50 (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---:|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 2 | 10 | Tuned BF16 | end-to-end | 79.80 | 79.79–79.80 | 79.97 | 56.85 | 22.54 | official | `e1e7206` |
| 2 | 10 | BF16 with split-KV | end-to-end | 79.23 | 79.08–79.29 | 79.34 | 56.89 | 21.95 | official | `e1e7206` |
| 2 | 10 | Corrected INT8 prefill with packed expert | end-to-end | 67.73 | 67.68–67.74 | 67.82 | 44.63 | 22.66 | official | `e1e7206` |
| 2 | 10 | Corrected INT8 | end-to-end | 66.92 | 66.90–66.96 | 66.99 | 44.65 | 21.85 | official | `e1e7206` |
| 2 | 10 | INT8 with BF16 down projections and split-KV | end-to-end | 69.91 | 69.89–70.00 | 70.04 | 47.70 | 21.80 | official | `e1e7206` |
| 2 | 10 | Tuned BF16 | prepared | 79.54 | 79.54–79.62 | 79.71 | 56.89 | 22.45 | official | `e1e7206` |
| 2 | 10 | Corrected INT8 | prepared | 66.79 | 66.74–66.86 | 66.85 | 44.69 | 21.90 | official | `e1e7206` |
| 2 | 50 | Tuned BF16 | end-to-end | 84.67 | 84.57–84.78 | 84.78 | 58.13 | 26.10 | official | `e1e7206` |
| 2 | 50 | Corrected INT8 | end-to-end | 75.28 | 75.25–75.31 | 75.39 | 48.72 | 26.11 | official | `e1e7206` |
| 2 | 50 | Tuned BF16 | prepared | 84.04 | 84.03–84.11 | 84.21 | 57.94 | 25.90 | official | `e1e7206` |
| 2 | 50 | Corrected INT8 | prepared | 74.97 | 74.86–75.00 | 75.08 | 48.59 | 26.13 | official | `e1e7206` |
| 3 | 50 | Tuned BF16 | end-to-end | 106.26 | 106.24–106.34 | 106.37 | 79.27 | 26.51 | official | `e1e7206` |
| 3 | 50 | Corrected INT8 | end-to-end | 94.03 | 94.02–94.10 | 94.18 | 67.11 | 26.44 | official | `e1e7206` |
| 3 | 50 | Tuned BF16 | prepared | 106.03 | 106.03–106.08 | 106.14 | 79.40 | 26.45 | official | `e1e7206` |
| 3 | 50 | Corrected INT8 | prepared | 93.62 | 93.58–93.69 | 93.71 | 67.03 | 26.41 | official | `e1e7206` |

### Calibration setup

Run from the repository root on the M5 Max Mac Studio. The lock applies to
calibration, scoring, timing, tests, and simulation.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
mkdir -p .scratch
lock="$HOME/.cache/openpi-mac/gpu.lock"
cache="$HOME/.cache/openpi-mac"
scratch="$PWD/.scratch"
data="$scratch/libero-data"
stats="$cache/pi05_libero_jax/assets/physical-intelligence/libero/norm_stats.json"
cal_ids=(394 415 469 519 547 577 616 643 687 721 747 780)
test_ids=(392 401 445 497 544 565 611 641 678 707 751 786)
reserved_ids=(421 473 524 552 585 629 664 692 734 765 802)
episodes=()
for id in "${cal_ids[@]}" "${test_ids[@]}" "${reserved_ids[@]}"; do
    path=$(printf 'data/chunk-000/episode_%06d.parquet' "$id")
    episodes+=("$path")
done
uvx --from huggingface-hub hf download physical-intelligence/libero meta/tasks.jsonl "${episodes[@]}" \
    --repo-type dataset --revision a4336d589d589045d1c56423ffdf3b88a0e19b1f --local-dir "$data"

uv sync --locked --group dev --extra torch --extra bench
UV_PROJECT_ENVIRONMENT="$scratch/venv-0325" uv sync --locked --group dev --extra torch --extra bench
uv pip install --python "$scratch/venv-0325/bin/python" mlx==0.32.5
release="$scratch/venv-0325/bin/python"
stable="$PWD/.venv/bin/python"

# For LIBERO serving alone, run this loop with just libero. The base sweep also
# requires pi05_base_mlx_bf16 from the Reproduction section.
for checkpoint in base libero; do
    flock "$lock" "$release" bench/prefill_accuracy.py calibrate \
        --checkpoint "$cache/pi05_${checkpoint}_mlx_bf16" --dataset "$data" --stats "$stats" \
        --episodes "${cal_ids[@]}" --out "$scratch/$checkpoint-calibration.safetensors"
done
```

### Reproduce the fidelity investigation

At `31e5462`, regenerate the FP32 real-observation references and score the fixed
configuration. The calibration and selection episodes remain separate from the
second, reserved set.

```bash
git switch --detach 31e5462
git submodule update --init third_party/openpi
reserved=(421 473 524 552 585 629 664 692 734 765 802)
for checkpoint in base libero; do
    for split in heldout reserved; do
        ids=("${test_ids[@]}")
        if [[ "$split" == reserved ]]; then ids=("${reserved[@]}"); fi
        reference="$scratch/$checkpoint-$split-fp32.npz"
        flock "$lock" env MLX_ENABLE_TF32=0 "$release" bench/prefill_accuracy.py reference \
            --checkpoint "$cache/pi05_$checkpoint" --dataset "$data" --stats "$stats" \
            --episodes "${ids[@]}" --out "$reference"
        flock "$lock" "$release" bench/prefill_accuracy.py check \
            --name "$checkpoint-$split-grouped" --checkpoint "$cache/pi05_${checkpoint}_mlx_bf16" \
            --dataset "$data" --stats "$stats" --episodes "${ids[@]}" --reference "$reference" \
            --out "$scratch/int8-grouped-accuracy.jsonl" --split-kv --prefill-quant metal-int8 \
            --prefill-calibration "$scratch/$checkpoint-calibration.safetensors"
    done
done
```

### Correctness and timing commands for the retained configuration

Use a checkout of `e1e7206` for the historical sweep. It records the checkpoint, seed, token
counts, GPU core count, Spotlight state, and package versions.

```bash
git switch --detach e1e7206
mdutil -s /
launchctl print-disabled "gui/$(id -u)" | grep spotlightknowledged
flock "$lock" env MLX_ENABLE_TF32=0 uv run --group dev pytest tests -q
flock "$lock" env MLX_ENABLE_TF32=0 "$release" -m pytest tests -q

base="$cache/pi05_base_mlx_bf16"
flags="--checkpoint $base --seed 0 --steps 10 --bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap --siglip-pad-heads --siglip-bf16-gelu --fuse expert --kn vlm"
smooth="--prefill-calibration $scratch/base-calibration.safetensors"
for shape in 2:10 2:50 3:50; do
    cams=${shape%:*}
    horizon=${shape#*:}
    tag=c${cams}-h${horizon}
    matched="$flags --cams $cams --horizon $horizon"
    expert=packed
    extra=()
    if [[ "$horizon" == 10 ]]; then
        matched="$matched --no-discrete-state-input"
        expert=split-kv
        extra=("split-kv=$matched --expert-attention split-kv" \
               "prefill=$matched --expert-attention packed --prefill-quant metal-int8 $smooth" \
               "selective=$matched --expert-attention split-kv --prefill-quant metal-int8-selective $smooth")
    fi
    flock "$lock" "$release" -u bench/ab.py --lock-held --official --rounds 3 --no-fidelity --idle-before 4 \
        --out "$scratch/corrected-timing-$tag.jsonl" \
        "bf16=$matched --expert-attention packed" \
        "int8=$matched --expert-attention $expert --prefill-quant metal-int8 $smooth" \
        "bf16-prepared=$matched --expert-attention packed --boundary prepared" \
        "int8-prepared=$matched --expert-attention $expert --prefill-quant metal-int8 $smooth --boundary prepared" "${extra[@]}"

done
```

Use the LIBERO checkpoint's calibration for simulation. The per-suite protocol
uses ten tasks, 50 trials each, client seed 7, server seed 0, five actions per
replan, and ten flow steps.
Replay the merged-path run at `08edb4c` with `--tag shipped_int8`
and the same inference options below.

```bash
git switch --detach 31e5462
SKIP_VERIFY=1 bash scripts/libero_env.sh
flock "$lock" env -u LIBERO_MAX_TASKS -u LIBERO_TASK_IDS -u LIBERO_VIDEO_FULL -u MLX_ENABLE_TF32 \
    "$release" -u bench/libero_eval.py \
    --checkpoint "$cache/pi05_libero_mlx_bf16" --norm-stats "$cache/pi05_libero_jax/assets" \
    --suites libero_10 --trials 50 --steps 10 --seed 0 --parallel 1 --port 18642 \
    --tuned --expert-attention split-kv --prefill-quant metal-int8 \
    --prefill-calibration "$scratch/libero-calibration.safetensors" \
    --out "$scratch/libero-int8-fixed" --records "$scratch/libero-int8-fixed.jsonl" --tag mlx_grouped_int8
```

## Historical experiments

The original all-projection W8A8 configuration, operator microbenchmarks, early BF16 sweeps and earlier FlashRT comparisons are archived by workload and source revision. They include rejected attempts and kernels superseded by the shipped configurations. In particular, the original W8A8 vision path increased action error, and full-expert KN layout and row padding lost against their interleaved controls. The retained comparison below uses one sweep for all backends. [Record index](../results/README.md) · [Original experiments and reproduction commands](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/PERF.md#initial-all-projection-w8a8-experiment)

## Matched corrected INT8 and FlashRT Metal sweep

All four policies ran in the same locked sweep on the 40-core M5 Max Mac Studio at
`3dbaf51`, with MLX and mlx-metal 0.32.5. The table uses 10 flow steps, five warmups
and 30 timed calls per run. Within each shape, the driver rotates the four backends
and both timing boundaries over three rounds. Each cell shows the median of the
three official run medians, the range of those medians, and the median p90, all
in milliseconds. Rejected attempts are in the same record file.
[Timing and action-error records](../results/flashrt_int8_matched.jsonl)

All backends start from the same hashed `pi05_base` checkpoint and seed-zero
images, token IDs, and noise. End-to-end time includes pixel normalization,
tokenization, embeddings, input staging, the synchronized GPU forward pass,
and raw CPU actions. Prepared time starts with normalized host pixels, host
language embeddings, state and noise. The prepared MLX call submits prefix work
asynchronously and synchronizes on the resulting actions. The packed tuned BF16
control uses the same setting at all three shapes. Corrected MLX INT8 uses
grouped Gemma down projections and split-KV attention at horizon 10. At horizon
50 it uses BF16 down projections and packed attention. Both FlashRT modes use the same native build. The INT8 mode uses shape-matched synthetic calibration. [FlashRT build and calibration driver](../bench/compare_flashrt_smoothquant.py)

| Cams | Horizon | Backend | End-to-end p50 (range), p90 | Prepared p50 (range), p90 |
|---:|---:|---|---:|---:|
| 2 | 10 | Tuned MLX BF16 | 79.83 (79.79–79.84), 79.94 | 78.35 (78.26–78.42), 78.56 |
| 2 | 10 | Corrected MLX INT8 | 67.07 (67.02–67.08), 67.12 | 65.38 (65.38–65.43), 65.46 |
| 2 | 10 | FlashRT BF16 | 89.76 (89.76–89.76), 89.79 | 89.46 (89.45–89.46), 89.49 |
| 2 | 10 | FlashRT INT8 | 67.40 (67.40–67.40), 67.45 | 67.11 (67.09–67.11), 67.15 |
| 2 | 50 | Tuned MLX BF16 | 84.50 (84.49–84.58), 84.66 | 83.17 (83.12–83.28), 83.34 |
| 2 | 50 | Corrected MLX INT8 | 75.17 (75.14–75.19), 75.28 | 73.69 (73.65–73.71), 73.84 |
| 2 | 50 | FlashRT BF16 | 115.31 (115.30–115.32), 115.38 | 114.92 (114.92–114.93), 114.98 |
| 2 | 50 | FlashRT INT8 | 83.53 (83.53–83.55), 83.57 | 83.14 (83.13–83.15), 83.20 |
| 3 | 50 | Tuned MLX BF16 | 106.33 (106.29–106.37), 106.52 | 104.60 (104.53–104.80), 104.77 |
| 3 | 50 | Corrected MLX INT8 | 93.92 (93.90–93.97), 94.07 | 92.12 (92.10–92.21), 92.31 |
| 3 | 50 | FlashRT BF16 | 144.53 (144.53–144.54), 144.61 | 143.98 (143.98–143.98), 144.10 |
| 3 | 50 | FlashRT INT8 | 106.32 (106.31–106.34), 106.39 | 105.79 (105.78–105.79), 105.84 |

Corrected MLX INT8 had the lowest median in both boundaries at all three shapes.
At two cameras and horizon 10, its end-to-end median was 0.33 ms lower than
FlashRT INT8 and its prepared median was 1.73 ms lower. The two INT8 run
ranges were disjoint within each boundary at that shape. The sweep retained 72 official runs and
28 contended attempts.

The driver checks that the end-to-end and prepared paths return exactly the
same actions within each policy before timing. The errors below use those
timed configurations over all 32 raw action channels and the seed-zero FP32
reference with TF32 disabled. Closed-loop acceptance applies to the separate
horizon-10 `pi05_libero` configuration.
[Closed-loop acceptance](#closed-loop-acceptance)

| Cams | Horizon | Backend | Cosine vs BF16 | Rel. RMS vs BF16 | Cosine vs FP32 | Rel. RMS vs FP32 |
|---:|---:|---|---:|---:|---:|---:|
| 2 | 10 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999962 | 0.93% |
| 2 | 10 | Corrected MLX INT8 | 0.999701 | 2.51% | 0.999811 | 1.96% |
| 2 | 10 | FlashRT BF16 | 0.999982 | 0.73% | 0.999956 | 0.94% |
| 2 | 10 | FlashRT INT8 | 0.999413 | 3.67% | 0.999626 | 2.91% |
| 2 | 50 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999073 | 4.71% |
| 2 | 50 | Corrected MLX INT8 | 0.999688 | 2.68% | 0.999458 | 3.40% |
| 2 | 50 | FlashRT BF16 | 0.999915 | 1.37% | 0.999315 | 3.97% |
| 2 | 50 | FlashRT INT8 | 0.996493 | 9.13% | 0.997755 | 7.00% |
| 3 | 50 | Tuned MLX BF16 | 1.000000 | 0.00% | 0.999900 | 1.52% |
| 3 | 50 | Corrected MLX INT8 | 0.999763 | 2.19% | 0.999802 | 2.02% |
| 3 | 50 | FlashRT BF16 | 0.999850 | 1.93% | 0.999949 | 1.06% |
| 3 | 50 | FlashRT INT8 | 0.997054 | 7.86% | 0.997680 | 6.93% |

### Reproduce the matched sweep

Use the base checkpoint, tokenizer and base calibration from
[calibration setup](#calibration-setup). The official run used the
INT8-enabled FlashRT build at `b774cc11bb866e1a593581ba889645b184c9f5e1`.

```bash
git switch --detach 3dbaf51
uv sync --locked --python 3.12 --group dev --extra bench --extra torch
uv pip install --python .venv/bin/python mlx==0.32.5
mkdir -p .scratch/pr2-matched
git clone --filter=blob:none https://github.com/flashrt-project/FlashRT.git .scratch/FlashRT
git -C .scratch/FlashRT switch --detach b774cc11bb866e1a593581ba889645b184c9f5e1
(cd .scratch/FlashRT && bash scripts/apple/build_native.sh .cache/apple-int8 --int8-experiment)
export PYTHONPATH="$PWD/src:$PWD/.scratch/FlashRT"
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" \
  env -u MLX_ENABLE_TF32 -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION \
      -u MTL_CAPTURE_ENABLED -u PYTORCH_MPS_TRACE_SIGNPOSTS bash -c '
    set -e
    out=.scratch/pr2-matched
    for shape in 2:10 2:50 3:50; do
        cams=${shape%:*}
        horizon=${shape#*:}
        args=(--flashrt .scratch/FlashRT --cams "$cams" --horizon "$horizon"
              --reference "$out/ref-$cams-$horizon.npz" --out "$out/timing.jsonl"
              --mlx-calibration .scratch/base-calibration.safetensors --max-retries 48)
        MLX_ENABLE_TF32=0 .venv/bin/python -u bench/compare_flashrt_smoothquant.py "${args[@]}" --mode reference
        .venv/bin/python -u bench/compare_flashrt_smoothquant.py "${args[@]}"
    done'
```

## Flow steps and inference kernel experiments

Development runs varied the number of flow steps, image-token retention, Hadamard down projections and expert kernels. Shortening the flow schedule reduced latency and increased action error. The Hadamard and alternative expert experiments retain their unsuccessful variants. The final interleaved sweep used explicit flags before the server acquired its preset. [Individual timing and accuracy records](../results/README.md) · [Final development sweep](../results/speed_next_final_timing.jsonl) · [Fixed-input accuracy](../results/speed_next_final_accuracy.jsonl) · [Original experiment commands](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/PERF.md#flow-steps-and-inference-kernel-experiments)

### Closed-loop qualification

Each row uses 500 LIBERO-10 episodes, with 50 trials per task and a fresh
run of the same checkpoint, calibration, initial states and seeds. A
candidate qualifies when its 95% Wilson interval overlaps the ten-step
control's interval. Fixture timing and relative RMS are reported separately
above. The control uses the same tuned configuration as the unmodified
path in the sweeps. The control and the candidates resolve to the same
simulator environment with Python 3.8.20, MuJoCo 3.2.3, RoboSuite 1.4.1,
PyTorch 1.11.0, NumPy 1.22.4, Numba 0.58.1 and openpi-client 0.1.0.
[Control record](../results/libero_int8.jsonl) · [Candidate records](../results/speed_next_rollouts.jsonl)

| Variant | Successes | Success rate | 95% Wilson interval | Qualification | Measured revision |
|---|---:|---:|---:|---|---|
| 10-step control | 473/500 | 94.6% | 92.26–96.26% | Control | `08edb4c` |
| 5 flow steps | 459/500 | 91.8% | 89.06–93.90% | Overlaps control | `f6f1ae8` |
| 2 flow steps | 457/500 | 91.4% | 88.62–93.55% | Overlaps control | `f6f1ae8` |
| 1 flow step | 463/500 | 92.6% | 89.97–94.58% | Overlaps control | `f6f1ae8` |
| 75% image tokens | 463/500 | 92.6% | 89.97–94.58% | Overlaps control | `f6f1ae8` |
| oMLX affine8 | 465/500 | 93.0% | 90.42–94.92% | Overlaps control | `f6f1ae8` |
| 1 step + 75% image tokens + oMLX affine8 | 464/500 | 92.8% | 90.19–94.75% | Overlaps control | `f6f1ae8` |

Per-task outcomes still vary. The two-moka-pot task completed 35/50, 28/50, 28/50 and 30/50 episodes at 10, 5, 2 and 1 steps, respectively.



### Opt-in fast preset

The preset uses one flow step, 75% image token retention and the oMLX affine8
expert with tuned MLX, split-K/V expert attention and calibrated grouped INT8
Gemma prefill. On the M5 Max Mac Studio, the matched median end-to-end latency
fell from **66.88 to 41.30 ms (−38.2%)** using the shipped `--fast` flag. Both policies used the same two-camera,
horizon-10 `pi05_libero` input. The control used ten steps, full image retention
and BF16 expert projections. The boundary starts with CPU inputs and ends
with raw CPU actions. [Interleaved timing records](../results/fast_head_timing.jsonl)

The explicit preset flags completed **464/500 LIBERO-10 episodes** with a 95% Wilson interval
of **90.19–94.75%**, overlapping the control's **92.26–96.26%** interval
(473/500). The success-rate point estimate was **−1.8 percentage points**.
These episodes informed selection among six candidates. Interval overlap was the screening rule. An independent rollout on unused initial states would be needed to estimate success after selection.
[Fast preset rollout](../results/speed_next_rollouts.jsonl) · [Control rollout](../results/libero_int8.jsonl)

The preset changes the numerical behavior of the policy. Mean relative RMS
action error was **80.59% against 10-step FP32** across the 16 synthetic
fixtures. The rollout interval describes success on the fixed task set.
[Action-error records](../results/speed_next_final_accuracy.jsonl) · [Rollout protocol and results](#closed-loop-qualification)

On an M5-class Mac, create `.scratch/libero-calibration.safetensors` using
[calibration setup](#calibration-setup). Use the converted checkpoint and
normalization assets from the [README](../README.md#run-it). The commands below
use the measured MLX and oMLX versions.
[Timing environment](../results/speed_next_final_timing.jsonl) · [Pinned oMLX source](https://github.com/jundot/omlx/tree/954f00a449c81aef5a8e2d01d867cace93af6324)

```bash
uv sync --locked --python 3.12 --group dev --extra torch --extra bench
uv pip install --python .venv/bin/python mlx==0.32.5
mkdir -p .scratch
git clone --filter=blob:none https://github.com/jundot/omlx.git .scratch/omlx
git -C .scratch/omlx switch --detach 954f00a449c81aef5a8e2d01d867cace93af6324
export OPENPI_MAC_OMLX_SOURCE="$PWD/.scratch/omlx"
export PYTHONPATH="$OPENPI_MAC_OMLX_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"

.venv/bin/python -m openpi_mac.serving.server --config pi05_libero \
    --checkpoint "$cache/pi05_libero_mlx_bf16" --norm-stats "$cache/pi05_libero_jax/assets" \
    --seed 0 --fast --prefill-calibration .scratch/libero-calibration.safetensors
```

Stop the server before running the idle-machine comparison. With the
[LIBERO client environment](#reproduction) available, replay the matched pair,
fixture comparison and preset rollout using the same flag.

```bash
bash bench/speed_next.sh candidate .scratch/speed-next-preset --fast
```

#### Shipped-path verification

Use the same assets and pinned oMLX source as above. The validation revision
`0f7803c` contains the executable shipped path. The Mac Studio comparison
interleaves the matched control and `--fast` under the GPU lock. The parity
driver compares the raw policy and the actual WebSocket server with the
explicit winning flags at `f6f1ae8` on the same fixed inputs. The raw boundary
uses explicit noise from each fixture. The WebSocket boundary uses the same
seeded server noise sequence and includes action denormalization.

The table reports medians across three official runs per configuration,
with five warmups and 30 timed calls per run. Two contended attempts were
retained in the record. [Head timing records](../results/fast_head_timing.jsonl)

| Configuration | End-to-end p50 (range), ms | p90, ms | Prefill p50, ms | Denoise p50, ms |
|---|---:|---:|---:|---:|
| Tuned INT8 control | 66.88 (66.78–66.91) | 66.98 | 44.64 | 21.81 |
| `--fast` | 41.30 (41.26–41.35) | 41.40 | 39.02 | 1.92 |

Raw actions were bitwise identical across all 16 inputs. The maximum absolute
WebSocket action difference was **1.35 × 10⁻⁷**, with aggregate relative RMS
of **2.41 × 10⁻⁷**. The recorded WebSocket response dtype is float64 at the
reference and float32 on the shipped path, where the normalization stats
are loaded in float32. [Raw and WebSocket parity records](../results/fast_head_parity.jsonl)

```bash
git switch --detach 0f7803c
lock="$cache/gpu.lock"
calibration=".scratch/libero-calibration.safetensors"
export PYTHONPATH="$PWD/src:$OPENPI_MAC_OMLX_SOURCE"
export OPENPI_MAC_OMLX_REVISION="$(git -C "$OPENPI_MAC_OMLX_SOURCE" rev-parse HEAD)"
export OPENPI_MAC_BENCH_HOST_NOTE="Mac Studio"
unset MLX_ENABLE_TF32
printf -v common '%q ' --checkpoint "$cache/pi05_libero_mlx_bf16" --cams 2 --horizon 10 \
    --no-discrete-state-input --seed 0 --boundary end-to-end --prefill-calibration "$calibration"
flock "$lock" .venv/bin/python -u bench/fast_parity.py --reference f6f1ae8 --prefill-calibration "$calibration" \
    --omlx-source "$OPENPI_MAC_OMLX_SOURCE" --out .scratch/fast_head_parity.jsonl
flock "$lock" .venv/bin/python -u bench/ab.py --lock-held --official --rounds 3 --max-retries 48 \
    --no-fidelity --idle-before 4 --out .scratch/fast_head_timing.jsonl \
    "head-control=$common --tuned --expert-attention split-kv --prefill-quant metal-int8" \
    "head-fast=$common --fast"
```

### Run the individual comparisons

Use the base and LIBERO calibration files from
[calibration setup](#calibration-setup). Run each phase on an idle Mac Studio.
The phases acquire the GPU lock. To add the oMLX variant, put its pinned source
checkout under `.scratch` and set `OPENPI_MAC_OMLX_SOURCE`.

```bash
uv sync --locked --python 3.12 --group dev --extra torch --extra bench
uv pip install --python .venv/bin/python mlx==0.32.5
git clone --filter=blob:none https://github.com/jundot/omlx.git .scratch/omlx
git -C .scratch/omlx switch --detach 954f00a449c81aef5a8e2d01d867cace93af6324
export OPENPI_MAC_OMLX_SOURCE="$PWD/.scratch/omlx"
for study in prune down expert gates; do
    bash bench/speed_next.sh "$study"
done
```

The closed-loop follow-up uses the merged 473/500 result as the ten-step
control. After the step gates, it checks 75% retention and oMLX independently.
MXFP8 weights are the fallback expert configuration if oMLX falls outside the
acceptance interval. It interleaves the control, qualifying settings and
their combinations. It evaluates combinations that beat the best single
setting, in ascending median latency order, until one passes the same
closed-loop gate.

```bash
bash bench/speed_next_followup.sh .scratch/speed-next results/libero_int8.jsonl
```

Use the individual timing and action-error records to choose the settings
for the combined candidate. Run `bash bench/speed_next.sh candidate
.scratch/speed-next-combined` with those inference flags appended. It
interleaves the combined policy with the 10-step INT8 control, scores both
against the same saved FP32 reference, and runs all 500 LIBERO-10 episodes
on the combined policy. Re-run the selected combination with the same
pinned oMLX source.

```bash
bash bench/speed_next.sh candidate .scratch/speed-next-winner \
    --steps 1 --image-keep-ratio 0.75 --expert-linear omlx-affine8
```

## Reproduction

Run these commands at the repository root in Bash. Install the lock utility with `brew install flock` on macOS. The [README](../README.md#run-it) creates the LIBERO assets and the CPU conversion environment. Set the cache root once per shell.

```bash
export OPENPI_MAC_HOME="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
cache="$OPENPI_MAC_HOME"
mkdir -p "$cache" .scratch
historical=(--siglip-bf16-gelu)
tuned=(--bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap
       --siglip-pad-heads --expert-attention packed --fuse expert --kn vlm)
```

**Latency.** Use the PyTorch-format `lerobot/pi05_base` checkpoint at `$cache/pi05_base/model.safetensors` and the tokenizer from the quickstart. The following download pins a public weight revision for new runs. The historical latency records identify the checkpoint by name and have no weight digest. Each command below uses the current driver on a clean checkout. An official run requires known pre-run CPU, GPU and power readings and post-run CPU readings. Machines without these readings can still produce exploratory records.

```bash
mkdir -p "$cache/pi05_base"
curl --fail --location --retry 3 --continue-at - --output "$cache/pi05_base/model.safetensors" \
    https://huggingface.co/lerobot/pi05_base/resolve/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0/model.safetensors
uv run python -m openpi_mac.mlx_pi.convert "$cache/pi05_base" "$cache/pi05_base_mlx_bf16"
for shape in '2 10' '2 50' '3 50'; do
    read -r cams horizon <<< "$shape"
    base="--cams $cams --horizon $horizon --steps 10 ${historical[*]}"
    if [[ $horizon == 10 ]]; then base="$base --no-discrete-state-input"; fi
    uv run python bench/ab.py --official --rounds 3 --no-fidelity --idle-before 4 \
        --out ".scratch/latency-c$cams-h$horizon.jsonl" "plain=$base" "tuned=$base ${tuned[*]}"
done
```

**Action error and latency for the candidate used in rollouts.** Use the same full-precision source checkpoint for both policies. The candidate casts transformer weights to bf16 at load. The reference runs plain fp32 MLX. Keep TF32 disabled across the accuracy, timing and rollout runs so the candidate uses the same precision throughout. Every sample records its seed, actual text length and error over the raw action chunk. Time the plain/tuned pair on the same fine-tune and the same device before associating a latency with a rollout score. Use a clean checkout. Keep tuning inputs separate from the evaluation episodes.

```bash
flock "$cache/gpu.lock" env MLX_ENABLE_TF32=0 uv run python bench/policy_accuracy.py \
    --checkpoint "$cache/pi05_libero" --cams 2 --horizon 10 --no-discrete-state-input --steps 10 \
    --seeds 16 "${historical[@]}" "${tuned[@]}" --out .scratch/tuned-libero-error.jsonl
common="--checkpoint '$cache/pi05_libero' --cams 2 --horizon 10 --no-discrete-state-input --steps 10 ${historical[*]}"
MLX_ENABLE_TF32=0 uv run python bench/ab.py --official --rounds 3 --no-fidelity --idle-before 4 \
    --out .scratch/libero-paired-latency.jsonl "plain=$common" "tuned=$common ${tuned[*]}"
```

**Closed-loop success.** Use a dedicated GPU window for a full run. The runner starts the policy server, invokes the macOS wrapper, verifies episode counts, and appends suite results to `results/libero.jsonl`. The historical run used four suites in parallel. The command evaluates the tuned candidate. To reproduce the historical plain protocol, omit the tuned flags and the TF32 override, and use the converted bf16 checkpoint from the quickstart. For the current default, omit both flag arrays.

```bash
bash scripts/libero_env.sh
flock "$cache/gpu.lock" env MLX_ENABLE_TF32=0 uv run python bench/libero_eval.py --config pi05_libero \
    --checkpoint "$cache/pi05_libero" --norm-stats "$cache/pi05_libero_jax/assets" \
    --trials 50 --parallel 4 --seed 0 --steps 10 "${historical[@]}" "${tuned[@]}" --tag tuned
```

**Direct upstream fp32 model comparison.** The CPU conversion environment from the quickstart includes pinned openpi’s JAX dependencies and patched Transformers. Generate a three-camera, horizon-50, ten-step reference on the base checkpoint. The report compares MLX with the recorded PyTorch activations and raw actions. These are numerical measurements with no inference timing boundary.

```bash
PYTHONPATH="src:third_party/openpi/src:third_party/openpi/packages/openpi-client/src" JAX_PLATFORMS=cpu \
    .scratch/venv-openpi-jax/bin/python scripts/dump_reference.py --upstream --device cpu --dtype float32 \
    --ckpt "$cache/pi05_base" --out "$cache/parity/upstream-base.npz"
flock "$cache/gpu.lock" env MLX_ENABLE_TF32=0 uv run python scripts/parity_report.py \
    "$cache/pi05_base" "$cache/parity/upstream-base.npz" --dtype float32 --out .scratch/upstream-base.jsonl
```


**Reproduce the small direct CPU comparison.** In the converter environment created by the quickstart, install MLX and pytest alongside the pinned upstream packages and run the deterministic fixture.

```bash
uv pip install --python .scratch/venv-openpi-jax/bin/python mlx==0.32.4 pytest==8.4.2
PYTHONPATH="src:third_party/openpi/src:third_party/openpi/packages/openpi-client/src" \
    MLX_ENABLE_TF32=0 JAX_PLATFORMS=cpu OPENPI_MAC_TEST_DEVICE=cpu \
    .scratch/venv-openpi-jax/bin/python -m pytest -qs tests/test_upstream_model.py
```
