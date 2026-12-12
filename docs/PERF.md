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

The first all-projection INT8 experiment produced 42.23% action relative RMS
against FP32 on the two-camera, horizon-10 `pi05_base` fixture. This experiment
smoothed SigLIP and Gemma using real LIBERO calibration. Its closed-loop run
was stopped when the fidelity issue was investigated. The partial rollout is
excluded from the LIBERO results.

The bisection reused the fixture's archived pixels, token IDs, and noise.
It compared each projection on the BF16 activation that entered it, then
ran the full policy with individual blocks, component scopes, and projection
families quantized. It recorded hidden activations after every SigLIP and
Gemma layer and the K/V tensors for every Gemma layer.
[Raw layer and projection records](../results/mlx_int8_bisect.jsonl)

| Quantized projections in the original all-projection implementation | Action rel. RMS vs FP32 |
|---|---:|
| BF16 control with split-KV | 0.96% |
| Both components, SmoothQuant alpha 0.5 | 42.23% |
| Both components, per-row INT8 without smoothing | 6.70% |
| SigLIP only, SmoothQuant | 24.01% |
| SigLIP only, without smoothing | 2.16% |
| Gemma only, SmoothQuant | 2.77% |
| Gemma only, without smoothing | 8.53% |
| SigLIP Q/K/V only, SmoothQuant | 1.65% |
| SigLIP attention output only, SmoothQuant | 1.91% |
| SigLIP MLP expansion only, SmoothQuant | 2.43% |
| SigLIP MLP down only, SmoothQuant | 31.52% |
| Gemma Q/K/V only, SmoothQuant | 0.79% |
| Gemma attention output only, SmoothQuant | 0.68% |
| Gemma gate/up only, SmoothQuant | 3.35% |
| Gemma down only, SmoothQuant | 7.09% |
| First SigLIP block only, SmoothQuant | 14.00% |
| Both components, SmoothQuant alpha 0.25 | 3.05% |
| Both components, SmoothQuant alpha 0.75 | 56.53% |

The first SigLIP MLP down projection was the earliest large deviation. On the
same incoming BF16 activation, its relative RMS was 4.05% with row-wise INT8 and
23.68% with smoothing. Channel 1889 was zero throughout calibration and reached
0.170898 on the fixture. The logged 170,898 ratio uses a diagnostic denominator
floor of 1e-6. The exact-zero channel uses an identity smoothing factor. It
shows that the fixture activated channels missing from the demonstrations.
The fraction of input codes equal to zero rose from 58.99% to 73.11% with
smoothing. The fraction of inputs outside the representable row range was
0.00% in both cases. The error came from quantization resolution across channels
with different activation distributions.

| Quantization at the first SigLIP down projection | Per-token scale local error | Per-tensor scale local error |
|---|---:|---:|
| Without smoothing | 4.05% | 10.22% |
| SmoothQuant alpha 0.5 | 23.68% | 54.22% |

The original schedule accumulated 12.98% relative RMS at the first SigLIP
residual and 26.04% at the second. The projector was 16.26% from BF16, and the
last Gemma K/V outputs were 53.09% and 61.21% from BF16. Calibration on four
other synthetic seeds with the same shape reduced the original schedule's
action error to 1.38%. That control establishes the distribution effect.
The retained configuration uses only real LIBERO calibration.

FlashRT PR #253 applies per-token signed activation quantization and per-output
channel weight scales, and smooths the prefix by default. The archived FlashRT
benchmark used four shape-matched synthetic calibration seeds. FlashRT's
checkpoint converter folds the intrinsic Gemma RMSNorm gain into the immediate
Q/K/V and gate/up weights in FP32. Our SmoothQuant path scales activations at
the quantizer and applies the reciprocal transform to the same projection's
weights. SigLIP, the action expert, and its adaptive RMSNorm modulation use
their existing BF16 paths in the retained configuration. A local Gemma Q test
gave 1.08% with the folded norm and 1.08% with the ordinary norm, rounded to
two decimals. The fold accounts for different rounding at the projection input
and does not reproduce the vision error.
[FlashRT PR #253](https://github.com/flashrt-project/FlashRT/pull/253)
[FlashRT INT8 lowering](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/hardware/apple_native/int8.py)
[FlashRT RMSNorm folding](https://github.com/flashrt-project/FlashRT/blob/b774cc11bb866e1a593581ba889645b184c9f5e1/flash_rt/frontends/torch/pi05_checkpoint.py#L129)

The fixed benchmark uses 12 real prompt tokens and 512 image tokens. Calibration
uses exact token length. The quantizer reduces across input features within
each row, and feature padding is zero. Integer-reference tests exercised
non-square 4304- and 16,384-wide projections with transposed input and weight
storage and a maximal-magnitude accumulator. The ungrouped GEMM matched BF16
rounding of the INT32 reference exactly. A full-width dot product can reach
264,257,536, below signed INT32's limit. The grouped GEMM accumulates each
block's signed products in INT32 and sums the rescaled FP32 contributions
before one BF16 rounding.

| Coverage on `pi05_base` | Fixed H10 rel. RMS vs FP32 | 36 real observations rel. RMS vs FP32 |
|---|---:|---:|
| Original all-projection SmoothQuant | 42.23% | 5.10% |
| FlashRT-style vision and prefix scope, without RMS folding | 3.24% | — |
| Vision row-wise INT8 with BF16 down/projector, Gemma SmoothQuant | 2.12% | 5.70% |
| BF16 vision, Gemma INT8 | 2.77% | 4.00% |
| BF16 vision and Gemma down, remaining Gemma INT8 | 1.13% | 2.02% |
| BF16 vision and Gemma down, fused Gemma projections | 2.79% | 3.35% |

The second held-out set uses 33 observations from episodes 421, 473, 524,
552, 585, 629, 664, 692, 734, 765, and 802. Those episodes were outside the
calibration and coverage-selection sets.

### Retained inference configuration

SigLIP and the action expert stay in BF16. At horizon 10, the Gemma prefix
uses calibrated row-wise W8A8 projections. The 17 down projections accumulate
four 4096-channel INT8 blocks, with independent per-token and per-output
scales in each block. Larger horizons use BF16 down projections because the
grouped policy increased action error there. The explicit
`--prefill-quant metal-int8-selective` option keeps down projections in BF16
at any horizon. Both options leave the ordinary BF16 policy as the default.

The server uses the same inference settings as the H10 benchmark. After
creating the calibration and MLX 0.32.5 environment below, run it from the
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

The grouped horizon-10 configuration passed LIBERO-10 at **460/500 (92.0%)**.
Its 95% Wilson interval was 89.29–94.07%. The historical BF16 score
was 456/500 (91.2%), with a 95% Wilson interval of 88.39–93.38%. The tested
INT8 score lies inside that acceptance interval. The run used ten tasks with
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
The environment records show macOS indexing disabled and
`spotlightknowledged` disabled through launchctl. The service was stopped
before the complete sweep because it had been using a full CPU core while
indexing was disabled. The harness recorded both settings and retried
contended attempts. Only official records at `e1e7206` contribute to the table.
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

The parity suite passed with 35 tests on MLX 0.32.4 and 0.32.5. Two optional
ANE tests were skipped.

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

for checkpoint in base libero; do
    flock "$lock" "$release" bench/prefill_accuracy.py calibrate \
        --checkpoint "$cache/pi05_${checkpoint}_mlx_bf16" --dataset "$data" --stats "$stats" \
        --episodes "${cal_ids[@]}" --out "$scratch/$checkpoint-calibration.safetensors"
done
```

### Reproduce the fidelity investigation

Use the base and LIBERO calibration files from the setup above.
The FP32 references use TF32 disabled. Checkout the indicated experiment
revision before running each control, then return to the retained revision.

```bash
git worktree add --detach "$scratch/int8-investigation" a79a8b4
cd "$scratch/int8-investigation"
export PYTHONPATH="$PWD/src"
base="$cache/pi05_base_mlx_bf16"
amax="$scratch/base-calibration.safetensors"
ref="$scratch/fixed-c2-h10-fp32.npz"

flock "$lock" "$release" bench/prefill_bisect.py --checkpoint "$base" \
    --calibration "$amax" --reference "$ref" --out "$scratch/prefill-bisect.jsonl"

git switch --detach 5125292
for shape in 2:10 2:50 3:50; do
    cams=${shape%:*}
    horizon=${shape#*:}
    flock "$lock" "$release" bench/prefill_bisect.py --recovery --cams "$cams" --horizon "$horizon" \
        --checkpoint "$base" --calibration "$amax" --reference "$scratch/fixed-c${cams}-h${horizon}-fp32.npz" \
        --out "$scratch/prefill-recovery.jsonl"
done

git switch --detach a4e8be3
flock "$lock" "$release" bench/prefill_bisect.py --coverage --checkpoint "$base" \
    --calibration "$amax" --dataset "$data" --stats "$stats" \
    --reference "$scratch/base-heldout-fp32.npz" --fixed-reference "$ref" --out "$scratch/prefill-coverage.jsonl"

git switch --detach 009d9df
flock "$lock" "$release" bench/prefill_bisect.py --controls --checkpoint "$base" \
    --calibration "$amax" --reference "$ref" --out "$scratch/prefill-control.jsonl"
```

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

The timing worktree is `e1e7206`. It records the checkpoint, seed, token
counts, GPU core count, Spotlight state, and package versions.

```bash
git switch --detach e1e7206
mdutil -s /
launchctl print-disabled "gui/$(id -u)" | grep spotlightknowledged
export OPENPI_MAC_BENCH_HOST_NOTE='spotlightknowledged was stopped and disabled via launchctl while indexing was disabled.'
flock "$lock" env MLX_ENABLE_TF32=0 uv run --group dev pytest tests -q
flock "$lock" env MLX_ENABLE_TF32=0 "$release" -m pytest tests -q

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
    flock "$lock" "$release" bench/prefill_accuracy.py check --checkpoint "$base" \
        --name "$tag-corrected" --synthetic --cams "$cams" --horizon "$horizon" \
        --reference "$scratch/fixed-$tag-fp32.npz" --out "$scratch/int8-corrected-accuracy.jsonl" \
        --split-kv --prefill-quant metal-int8 $smooth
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

## Initial all-projection W8A8 experiment

The Metal INT8 prefill path uses signed eight-bit weights and activations for
SigLIP and Gemma prefix linears. It calibrates each linear input channel using
maxima from demonstrations, rescales the weights offline with SmoothQuant
(alpha 0.5), and quantizes each token row dynamically. Metal `matmul2d` accumulates
the signed products in INT32 and applies the two scales in FP32 before returning
the output to BF16. Embeddings, normalization, RoPE, attention, and the action
expert retain their existing precision policies. The flow solver runs all ten
steps. FlashRT uses the same general row-wise quantization approach in its
native Metal pipeline. [FlashRT PR #253](https://github.com/flashrt-project/FlashRT/pull/253)

Calibration used the first, middle, and last observations from each of 12 real
LIBERO demonstrations. The held-out action check used those time points from
12 separate episodes, with per-observation noise shared across every backend.
The calibration episode IDs were 394, 415, 469, 519, 547, 577, 616, 643, 687, 721,
747, and 780. The held-out IDs were 392, 401, 445, 497, 544, 565, 611, 641, 678,
707, 751, and 786. Calibrate each checkpoint separately. The synthetic timing
and fixed-observation fidelity tests use `pi05_base`. The held-out and closed-loop
tests use `pi05_libero`. [LIBERO dataset revision](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f)

FoldQuantVLA combines channel scaling and block Hadamard rotation for lower-bit
VLA inference and reports separate held-out and closed-loop results. The
Metal path here uses channel scaling with eight-bit weights and activations.
[FoldQuantVLA](https://arxiv.org/abs/2609.24433)

The timing fixture matches the FlashRT sweep. It uses the same pi05_base checkpoint,
seed-0 images and noise, tokens, camera counts, and horizons. The end-to-end
boundary starts with RGB images and a prompt, and the prepared boundary starts
with host pixels, prompt embeddings, and noise. Both end at CPU actions. The
benchmark asserts equality between its two boundaries before timing. Each
reported case has three official interleaved runs under the GPU lock with five
warmups and 30 timed calls per run. Spreads are the extrema of the run medians.

### Operator results

On MLX 0.32.5 at two cameras, isolated D72 SigLIP SDPA and manual D96 padding
both measured 0.20 ms. The built-in D72-to-D96 rule defaults to query and key
lengths of at least 512 in unmasked attention. SigLIP runs at 256 per camera and
the tuned configuration pads explicitly. Gemma D256 needs a causal or array
mask to select the automatic head-dimension-split NAX route at the tested prefix
lengths. MLX 0.32.5 adds the 512-token BF16 condition when the product of batch size
and query head count is at least eight. The exact-token, maskless tuned prefill
uses the unfused route. [MLX 0.32.5 SDPA dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp#L1718)

The split-KV expert layout presents query rows as GQA heads with one token per
head. MLX's native split dispatch accepts up to 128 stacked query rows with at
least 128 keys. H10 has 80 rows. The H50 experiment partitioned 400 rows into
four batches sharing the same keys and increased denoise latency. The retained
path uses packed attention outside the native row range. The time-MLP and
every adaRMS modulation already depend solely on the fixed flow grid, and the
policy materializes them once at construction. [MLX split SDPA](https://github.com/ml-explore/mlx/pull/4723)

MLX 0.32.5 shipped before the affine INT8 NAX merge. The December MLX main build
chooses that kernel in `quantized_matmul` automatically for eligible shapes and
exposes `MLX_ENABLE_INT8_QMM=0` for an A/B. Neither tested build exposes the
`quantize_input` keyword from the initial PR description. We also measured
MXFP8 and a split-K BF16 thin GEMM using Metal tensor units. The BF16 prototype
partitions K across independent threadgroups and sums the partial outputs on
the GPU in FP32. [MLX affine INT8 NAX](https://github.com/ml-explore/mlx/pull/4802)
[oMLX tensor-unit skinny GEMM](https://github.com/jundot/omlx/blob/main/omlx/custom_kernels/nax_skinny_qmm.py)

### Matched LIBERO-shape timing

The combined path reduced end-to-end latency from 79.78 to 59.71 ms on MLX
0.32.5. About 19.7 ms came from prefill and about 0.5 ms from expert attention.
FlashRT INT8 previously measured 67.63 ms end to end and 67.32 ms prepared on
the same fixture. The two MLX boundaries were 11.7% and 11.8% faster,
respectively. The speed measurements use the base checkpoint at the LIBERO
shape. The simulator check below uses the LIBERO checkpoint.

| Variant | Boundary | p50 (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---|---|---:|---:|---:|---:|---:|---|---|
| Tuned BF16 | end-to-end | 79.78 | 79.78–79.85 | 79.92 | 56.86 | 22.51 | official | `0b7ef77` |
| Split-KV BF16 | end-to-end | 79.30 | 79.22–79.30 | 79.49 | 56.87 | 22.01 | official | `0b7ef77` |
| W8A8 prefill | end-to-end | 60.20 | 60.19–60.29 | 60.29 | 37.18 | 22.61 | official | `0b7ef77` |
| W8A8 prefill and split-KV | end-to-end | **59.71** | 59.61–59.89 | 59.76 | 37.21 | 22.09 | official | `0b7ef77` |
| Tuned BF16 | prepared | 79.69 | 79.64–79.73 | 79.84 | 56.95 | 22.54 | official | `0b7ef77` |
| W8A8 prefill and split-KV | prepared | **59.36** | 59.32–59.43 | 59.47 | 37.19 | 22.00 | official | `0b7ef77` |
| FlashRT INT8 | end-to-end | 67.63 | 67.62–67.63 | 67.65 | — | — | official | `db4ee1f` |
| FlashRT INT8 | prepared | 67.32 | 67.30–67.33 | 67.35 | — | — | official | `db4ee1f` |

For masked Gemma attention at H10, the all-valid array mask changed the
two-camera tuned baseline from 79.85 to 81.24 ms. Adding expert split-KV gave
80.67 ms. Split-KV alone gave 79.18 ms in that sweep. The mask path increased
prefill time even though it enabled the fused D256 dispatch.

| Variant | p50 (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Tuned BF16 | 79.85 | 79.80–79.95 | 80.06 | 56.85 | 22.59 | official | `1d436df` |
| Split-KV | 79.18 | 79.16–79.24 | 79.32 | 56.86 | 21.94 | official | `1d436df` |
| Dense Gemma array mask | 81.24 | 81.21–81.25 | 81.38 | 58.21 | 22.62 | official | `1d436df` |
| Array mask and split-KV | 80.67 | 80.53–80.68 | 80.75 | 58.24 | 21.96 | official | `1d436df` |

### Held-out LIBERO actions

The comparison covers all 10 action rows and the seven channels consumed by
LIBERO for each of 36 held-out observations. Cosine and relative RMS are
computed over the concatenated action values. FP32 uses the unquantized
source checkpoint with TF32 disabled.

| Variant | Cosine vs BF16 | Rel. RMS vs BF16 | Cosine vs FP32 | Rel. RMS vs FP32 |
|---|---:|---:|---:|---:|
| Tuned BF16 | 1.000000 | 0.00% | 0.999996 | 0.29% |
| Uncalibrated W8A8 prefill | 0.999930 | 1.18% | 0.999925 | 1.22% |
| Calibrated W8A8 prefill | 0.999976 | 0.70% | 0.999973 | 0.75% |
| Calibrated W8A8 prefill and split-KV | 0.999976 | 0.70% | 0.999973 | 0.75% |

The combined path's worst individual chunk errors were 1.54% relative RMS
against BF16 and 1.58% against FP32. The calibration reduced aggregate error
against FP32 from 1.22% to 0.75%. [Raw action error records](../results/mlx_int8_accuracy.jsonl)

### Other prefill and denoise candidates

The affine INT8 NAX route on MLX main improved its own affine control from
78.61 to 72.41 ms end to end. Calibrated Metal INT8 prefill was 60.24 ms in
the same sweep. MXFP8 increased prefill time to 73.21 ms. The custom BF16
split-K skinny GEMM increased denoise time from 22.55 to 26.76 ms. Command-buffer
limits of 20 and 128 ops both increased latency. BF16 was fastest on 0.32.4 in
the version sweep, and the project dependency pin stays there. The combined
INT8 benchmark explicitly uses 0.32.5 for its native split-KV route.

| Variant | MLX | p50 (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---|---|---:|---:|---:|---:|---:|---|---|
| Tuned BF16 | 0.32.4 | 79.20 | 79.19–79.30 | 79.40 | 56.72 | 22.16 | official | `0b7ef77` |
| Tuned BF16 | 0.32.5 | 79.82 | 79.78–79.88 | 79.93 | 56.87 | 22.55 | official | `0b7ef77` |
| Tuned BF16 | main | 80.95 | 80.90–81.03 | 81.09 | 57.69 | 22.89 | official | `0b7ef77` |
| Affine W8 | 0.32.5 | 77.91 | 77.85–77.97 | 77.98 | 54.95 | 22.57 | official | `0b7ef77` |
| Affine W8, automatic INT8 NAX | main | 72.41 | 72.40–72.51 | 72.47 | 49.16 | 22.88 | official | `0b7ef77` |
| Affine W8, INT8 NAX disabled | main | 78.61 | 78.57–78.62 | 78.70 | 55.20 | 22.99 | official | `0b7ef77` |
| MXFP8 | 0.32.5 | 96.29 | 96.19–96.43 | 96.39 | 73.21 | 22.66 | official | `0b7ef77` |
| BF16 skinny tensor GEMM | 0.32.5 | 84.07 | 83.99–84.08 | 84.23 | 56.89 | 26.76 | official | `0b7ef77` |
| 20 ops per buffer | 0.32.5 | 80.19 | 80.19–80.20 | 80.32 | 56.97 | 22.82 | official | `0b7ef77` |
| 128 ops per buffer | 0.32.5 | 79.94 | 79.87–79.99 | 80.10 | 56.91 | 22.64 | official | `0b7ef77` |
| Metal INT8, uncalibrated | 0.32.5 | 59.75 | 59.72–59.88 | 59.92 | 36.78 | 22.60 | official | `0b7ef77` |
| Metal INT8, calibrated | 0.32.5 | 60.24 | 60.20–60.35 | 60.30 | 37.16 | 22.66 | official | `0b7ef77` |

### Horizon 50 and fixed-observation fidelity

At horizon 50, W8A8 prefill with the original packed expert was faster than
the combined path for both camera counts. The split experiment added 0.51 ms
end to end with two cameras and 0.83 ms with three. Each row used MLX 0.32.5.

| Cameras | Variant | Boundary | p50 (ms) | Spread (ms) | p90 (ms) | Prefill (ms) | Denoise (ms) | Label | Commit |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 2 | Tuned BF16 | end-to-end | 84.62 | 84.54–84.65 | 84.75 | 58.15 | 25.99 | official | `0b7ef77` |
| 2 | Split-KV BF16 | end-to-end | 85.10 | 85.08–85.12 | 85.19 | 58.16 | 26.47 | official | `0b7ef77` |
| 2 | W8A8 prefill | end-to-end | 65.36 | 65.26–65.36 | 65.43 | 38.84 | 26.04 | official | `0b7ef77` |
| 2 | W8A8 prefill and split-KV | end-to-end | 65.87 | 65.83–65.95 | 65.96 | 38.84 | 26.57 | official | `0b7ef77` |
| 2 | Tuned BF16 | prepared | 84.02 | 83.95–84.12 | 84.14 | 57.97 | 25.83 | official | `0b7ef77` |
| 2 | W8A8 prefill and split-KV | prepared | 65.45 | 65.42–65.52 | 65.53 | 38.85 | 26.43 | official | `0b7ef77` |
| 3 | Tuned BF16 | end-to-end | 106.18 | 106.18–106.28 | 106.33 | 79.28 | 26.44 | official | `0b7ef77` |
| 3 | Split-KV BF16 | end-to-end | 107.04 | 107.01–107.11 | 107.17 | 79.29 | 27.23 | official | `0b7ef77` |
| 3 | W8A8 prefill | end-to-end | 83.20 | 83.20–83.36 | 83.31 | 56.21 | 26.50 | official | `0b7ef77` |
| 3 | W8A8 prefill and split-KV | end-to-end | 84.03 | 83.99–84.10 | 84.12 | 56.22 | 27.29 | official | `0b7ef77` |
| 3 | Tuned BF16 | prepared | 106.05 | 106.00–106.14 | 106.18 | 79.38 | 26.49 | official | `0b7ef77` |
| 3 | W8A8 prefill and split-KV | prepared | 83.67 | 83.64–83.69 | 83.78 | 56.23 | 27.24 | official | `0b7ef77` |

The combined path's error on the seed-0 `pi05_base` fixture was much larger
than on held-out `pi05_libero` observations. These metrics include all 32 raw
channels. FlashRT's earlier comparison used synthetic observations for its
SmoothQuant calibration, whereas the MLX calibration used real demonstrations.
The `pi05_base` latency comparison measures the same inputs and timing boundaries
with different action fidelity. The closed-loop qualification applies to the
`pi05_libero` checkpoint and protocol.

| Cameras / horizon | Cosine vs tuned BF16 | Rel. RMS vs tuned BF16 | Cosine vs FP32 | Rel. RMS vs FP32 | FlashRT INT8 rel. RMS vs FP32 |
|---|---:|---:|---:|---:|---:|
| 2 / 10 | 0.944607 | 41.25% | 0.942038 | 42.23% | 2.91% |
| 2 / 50 | 0.966527 | 26.19% | 0.975605 | 22.41% | 7.00% |
| 3 / 50 | 0.993204 | 11.72% | 0.993429 | 11.60% | 6.93% |

[Raw MLX performance records](../results/mlx_int8.jsonl),
[operator timings](../results/mlx_int8_profile.jsonl), and
[action error records](../results/mlx_int8_accuracy.jsonl).

### Closed-loop LIBERO-10

The historical BF16 run succeeded in 456 of 500 episodes (91.2%). Its 95%
Wilson interval is 88.39–93.38%. The INT8 gate uses ten tasks, 50 trials per
task, client seed 7, server seed 0, five executed actions per replan, and ten
flow steps. The initial all-projection validation run was stopped during the fidelity investigation.

### Reproduce the initial all-projection experiment

Use the calibration setup from the retained configuration above. The
initial path applies SmoothQuant to both components and runs from
`0b7ef77`. Use the current accuracy script with the historical package source
to replay the explicit episode list.

```bash
driver="$PWD/bench/prefill_accuracy.py"
git worktree add --detach "$scratch/int8-timing" 0b7ef77
cd "$scratch/int8-timing"
export PYTHONPATH="$PWD/src"
flock "$lock" env MLX_ENABLE_TF32=0 "$release" "$driver" reference \
    --checkpoint "$cache/pi05_libero" --dataset "$data" --stats "$stats" \
    --episodes "${test_ids[@]}" --out "$scratch/libero-heldout-fp32.npz"
for variant in plain calibrated combined; do
    options=(--prefill-quant metal-int8)
    if [[ "$variant" != plain ]]; then
        options+=(--prefill-calibration "$scratch/libero-calibration.safetensors")
    fi
    if [[ "$variant" == combined ]]; then
        options+=(--split-kv)
    fi
    flock "$lock" "$release" "$driver" check --name "libero-$variant" \
        --checkpoint "$cache/pi05_libero_mlx_bf16" --dataset "$data" --stats "$stats" \
        --episodes "${test_ids[@]}" --reference "$scratch/libero-heldout-fp32.npz" \
        --out "$scratch/int8-accuracy.jsonl" "${options[@]}"
done
```

The standalone MLX main build for the affine and version controls was
`245dac1470d9179e0de202fb14455556cbe539b4`. Its wheel reports
`0.33.0.dev20261211+245dac14`. The checkout uses the macOS 27.0 SDK with Xcode
27.0. Configure `DEVELOPER_DIR` for that installation before building.

```bash
git clone --filter=blob:none https://github.com/ml-explore/mlx.git "$scratch/mlx"
git -C "$scratch/mlx" switch --detach 245dac1470d9179e0de202fb14455556cbe539b4
MACOSX_DEPLOYMENT_TARGET=27.0 CMAKE_BUILD_PARALLEL_LEVEL=4 \
    uv build --wheel --out-dir "$scratch/wheels" "$scratch/mlx"
UV_PROJECT_ENVIRONMENT="$scratch/venv-main" uv sync --locked --group dev --extra torch --extra bench
main="$scratch/venv-main/bin/python"
uv pip uninstall --python "$main" mlx-metal
uv pip install --python "$main" "$scratch"/wheels/mlx-*.whl
```

In the clean `0b7ef77` worktree, run the initial timing matrix.

```bash
sweep() {
    local name="$1"
    shift
    flock "$lock" "$release" -u bench/ab.py --lock-held --official --rounds 3 \
        --no-fidelity --idle-before 4 --out "$scratch/$name.jsonl" "$@"
}

flags="--steps 10 --bucket 0 --fused-vlm-norm --fused-expert-residual --evaluation overlap --siglip-pad-heads --siglip-bf16-gelu --fuse expert --kn vlm"
calibration="$scratch/base-calibration.safetensors"
smooth="--prefill-quant metal-int8 --prefill-calibration $calibration"
h10="$flags --cams 2 --horizon 10 --no-discrete-state-input"
for shape in 2:10 2:50 3:50; do
    cams=${shape%:*}
    horizon=${shape#*:}
    matched="$flags --cams $cams --horizon $horizon"
    [[ "$horizon" != 10 ]] || matched="$matched --no-discrete-state-input"
    sweep "metal-headline-c${cams}-h${horizon}" \
        "bf16=$matched --expert-attention packed" \
        "denoise=$matched --expert-attention split-kv" \
        "prefill=$matched --expert-attention packed $smooth" \
        "combined=$matched --expert-attention split-kv $smooth" \
        "bf16-prepared=$matched --expert-attention packed --boundary prepared" \
        "combined-prepared=$matched --expert-attention split-kv --boundary prepared $smooth"
done

sweep int8-dispatch-c2-h10 \
    --case-python bf16-0324="$stable" --case-python bf16-main="$main" \
    --case-python affine-main="$main" --case-python affine-main-fp="$main" \
    --case-env affine-main-fp=MLX_ENABLE_INT8_QMM=0 --case-env ops20=MLX_MAX_OPS_PER_BUFFER=20 \
    --case-env ops128=MLX_MAX_OPS_PER_BUFFER=128 \
    "bf16-0324=$h10 --expert-attention packed" "bf16-0325=$h10 --expert-attention packed" \
    "bf16-main=$h10 --expert-attention packed" \
    "affine-0325=$h10 --expert-attention packed --prefill-quant affine8 --prefill-calibration $calibration" \
    "affine-main=$h10 --expert-attention packed --prefill-quant affine8 --prefill-calibration $calibration" \
    "affine-main-fp=$h10 --expert-attention packed --prefill-quant affine8 --prefill-calibration $calibration" \
    "mxfp8=$h10 --expert-attention packed --prefill-quant mxfp8 --prefill-calibration $calibration" \
    "skinny=$h10 --expert-attention packed --expert-tensor-matmul" \
    "ops20=$h10 --expert-attention packed" "ops128=$h10 --expert-attention packed" \
    "metal-plain=$h10 --expert-attention packed --prefill-quant metal-int8" \
    "metal-smooth=$h10 --expert-attention packed $smooth"
```

For the original attention sweep, use the same environment and flags at
`1d436df`.

```bash
git switch --detach 1d436df
flock "$lock" "$release" bench/profile_mlx.py --cams 2
sweep attention-c2-h10 \
    "base=$h10 --expert-attention packed" "split-kv=$h10 --expert-attention split-kv" \
    "vlm-mask=$h10 --expert-attention packed --vlm-array-mask" \
    "both=$h10 --expert-attention split-kv --vlm-array-mask"
```

For the fixed-shape FP32 reference and action comparison, return to `0b7ef77`
so that the horizon-50 split experiment is reproduced as recorded.

```bash
git switch --detach 0b7ef77
for shape in 2:10 2:50 3:50; do
    cams=${shape%:*}
    horizon=${shape#*:}
    tag=c${cams}-h${horizon}
    ref="$scratch/fixed-$tag-fp32.npz"
    flock "$lock" env MLX_ENABLE_TF32=0 "$release" bench/prefill_accuracy.py reference \
        --checkpoint "$cache/pi05_base" --synthetic --cams "$cams" --horizon "$horizon" --out "$ref"
    flock "$lock" "$release" bench/prefill_accuracy.py check --checkpoint "$cache/pi05_base_mlx_bf16" \
        --name "fixed-$tag-combined" --synthetic --cams "$cams" --horizon "$horizon" \
        --reference "$ref" --out "$scratch/int8-accuracy.jsonl" --split-kv $smooth

    plain="--steps 10 --siglip-bf16-gelu --cams $cams --horizon $horizon"
    [[ "$horizon" != 10 ]] || plain="$plain --no-discrete-state-input"
    sweep "bf16-headline-$tag" --case-python plain="$stable" --case-python tuned="$stable" \
        "plain=$plain" "tuned=$plain $flags --expert-attention packed"
done
```


## Historical BF16 sweeps

### Method

The M5 Max Mac Studio has a 40-core GPU and 128 GiB of unified memory. It runs macOS
27.2 (26B118), Python 3.12.13, MLX 0.32.4, and NumPy 2.5.4. The runs use the π0.5 base
checkpoint, its bf16 precision policy, fixed seed-0 inputs and noise, and 10 Euler steps.
The main workload has three 224×224 cameras and an action horizon of 50. The two-camera
runs use the same checkpoint. The horizon-10 test also leaves state out of the prompt,
matching the LIBERO input shape with synthetic images and base weights.

Each run uses `bench/run.py` with five warmups and 30 timed calls. Each sweep holds the
GPU lock through three interleaved rounds with a rotating order and four seconds of idle time
before each run. The harness checks GPU utilization, CPU load from other processes, AC
power, and Low Power Mode before each run. It checks CPU load again afterward. Contended
attempts were retried and the tables use only official records from clean commits. Latencies
are medians of the three run statistics. Spread is the minimum and maximum of the three
end-to-end medians. The joint graph exposes total model time through a single evaluation
boundary.

### Results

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

### Profile and interpretation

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

### Correctness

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
at the same shape. The Mac Studio comparison below uses the merged BF16 build at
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
and reruns contended cases. Both models remain loaded during the sweep. The original
benchmark revision `a64aa94` maps to standalone `0f84159`.
[Raw runs](../results/flashrt_bf16.jsonl)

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
git show f20112d:bench/compare_flashrt_smoothquant.py > "$scratch/compare_flashrt_smoothquant.py"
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
50 it uses BF16 down projections and packed attention. Both FlashRT modes use
the same build and SmoothQuant protocol as the earlier comparison.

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

The flow-step pilot used the `pi05_libero` fine-tune and its grouped INT8
calibration on the M5 Max Mac Studio with MLX and mlx-metal 0.32.5.
The two-camera, horizon-10 fixture uses the fixed seed-zero observation, and
the 16-input action-error check compares the raw 32-channel chunks with
10-step FP32. The timing rows summarize three official medians with five
warmups and 30 timed calls each at `a681db8`. The error pilot used TF32 off for
both policies. The timing sweep used the default precision environment.
See the closed-loop qualification table for the completed gates.
[Timing attempts](../results/flow_steps_timing.jsonl) · [Action errors](../results/flow_steps_accuracy.jsonl)

| Flow steps | End-to-end p50 (range), ms | p90, ms | Prefill p50, ms | Denoise p50, ms | Seed-zero relative RMS vs FP32 | Mean relative RMS, 16 inputs |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 67.07 (66.92–67.07) | 67.12 | 44.64 | 22.01 | 1.76% | 2.08% |
| 5 | 56.05 (56.05–56.07) | 56.13 | 44.57 | 11.10 | 4.56% | 6.87% |
| 2 | 49.56 (49.55–49.57) | 49.61 | 44.55 | 4.63 | 19.21% | 33.50% |
| 1 | 47.35 (47.33–47.38) | 47.42 | 44.53 | 2.46 | 94.54% | 80.15% |

A one-trial setup check completed. A full control was interrupted during the
PR review. The replay starts each schedule from the first task with client
seed 7 and server seed 0. A shorter schedule qualifies for LIBERO-10 only if
its 95% Wilson interval overlaps the 10-step control's interval.
[Setup check](../results/flow_steps_smoke.jsonl)

Reproduce the pilot on `a681db8` with the same MLX release. The comparison
keeps the model, calibration, input seed and inference options fixed.

```bash
git switch --detach a681db8
cache="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
lock="$cache/gpu.lock"
mkdir -p .scratch/next-steps
tuned=(--tuned --expert-attention split-kv --prefill-quant metal-int8 \
       --prefill-calibration .scratch/libero-calibration.safetensors)
printf -v common '%q ' --checkpoint "$cache/pi05_libero_mlx_bf16" --cams 2 --horizon 10 \
    --no-discrete-state-input --seed 0 "${tuned[@]}"
flock "$lock" env -u MLX_ENABLE_TF32 .venv/bin/python -u bench/ab.py --lock-held \
    --official --max-retries 64 --rounds 3 --no-fidelity --idle-before 4 \
    --out .scratch/next-steps/timing.jsonl "steps10=$common --steps 10" \
    "steps5=$common --steps 5" "steps2=$common --steps 2" "steps1=$common --steps 1"
for steps in 10 5 2 1; do
    flock "$lock" env MLX_ENABLE_TF32=0 .venv/bin/python -u bench/policy_accuracy.py \
        --checkpoint "$cache/pi05_libero" --cams 2 --horizon 10 --no-discrete-state-input \
        --steps "$steps" --reference-steps 10 --seeds 16 "${tuned[@]}" \
        --out .scratch/next-steps/accuracy.jsonl
done
```

### Individual levers

- Post-SigLIP pruning ranks image tokens per view using the last layer's
  mean-query attention distribution. It retains the original positions for
  those tokens, all text positions and the expert's position offset. The
  sweep compares 75%, 50%, and 25% retention with the full prefix.
  [JPT-Pruner](https://arxiv.org/abs/2612.05108)
- Hadamard projections apply the same normalized block transform to weights
  and activations after any SmoothQuant scaling. The down-projection sweep
  keeps grouped W8A8 fixed at horizon 10 and tests the rotated W8A8 down
  projections against BF16 down at horizon 50. The expert experiment
  replaces its attention and MLP projections, leaving adaRMS and action
  heads at the original precision. [FoldQuantVLA](https://arxiv.org/abs/2609.24433)
- MLX 0.32.5 exposes activation quantization through
  `Linear.to_quantized(quantize_input=True)` for MXFP8 and NVFP4. The
  expert sweep compares MXFP8 weights with and without MXFP8 activations.
  The BF16 alternatives are split-K TensorOps and grouping horizon-50
  queries into 2–15 rows for MLX's `gemv_wide` dispatch. The optional
  oMLX variant uses its 8-bit affine-weight kernel for 9–48 rows.
  [MLX v0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) · [MLX Metal GEMM dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp) · [oMLX skinny QMM](https://github.com/jundot/omlx/blob/954f00a449c81aef5a8e2d01d867cace93af6324/omlx/custom_kernels/nax_skinny_qmm.py)

### Measured lever comparisons

The Mac Studio ran MLX and mlx-metal 0.32.5 at `f6f1ae8`. Each comparison has three
interleaved official runs per configuration, five warmups and 30 timed calls.
The tables report the median of those runs and the range of their medians.
The raw files retain the 51 official and 15 contended runs. Seed zero is the
timing fixture. Action errors compare with the saved 10-step FP32 reference.
The 2/10 cases use `pi05_libero`. The 3/50 cases use `pi05_base` and their own controls.

**Image tokens.** At 75% retention, median prefill fell from 44.66 to 39.39 ms.
This configuration is the pruning candidate for the closed-loop gate. The
50% and 25% configurations produced relative RMS errors above 57% on a
fixture in the 16-input set.
[Pruning timing](../results/pruning_timing.jsonl) · [Pruning action errors](../results/pruning_accuracy.jsonl)

| Cameras/horizon | Variant | End-to-end p50 (range), ms | p90, ms | Prefill p50, ms | Denoise p50, ms | Seed-zero relative RMS | Mean over 16 | Worst of 16 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2/10 | INT8 control | 66.91 (66.82–66.92) | 66.95 | 44.66 | 21.84 | 1.80% | 2.10% | 3.71% |
| 2/10 | Keep 75% | 61.33 (61.20–61.46) | 61.39 | 39.39 | 21.49 | 7.06% | 2.94% | 7.06% |
| 2/10 | Keep 50% | 52.86 (52.79–53.01) | 52.98 | 31.26 | 21.16 | 10.72% | 8.79% | 57.86% |
| 2/10 | Keep 25% | 47.89 (47.84–48.03) | 48.12 | 26.65 | 20.82 | 19.09% | 11.73% | 58.86% |

**Hadamard down projections.** The horizon-10 comparison adds rotation to
the existing grouped INT8 down projections. Mean fixture error fell from
2.10% to 1.38% and median latency rose by 1.25 ms. At horizon 50, switched
down projections produced overlapping run ranges around 94 ms and higher
mean fixture error.
[Hadamard timing](../results/hadamard_down_timing.jsonl) · [Hadamard action errors](../results/hadamard_down_accuracy.jsonl)

| Cameras/horizon | Variant | End-to-end p50 (range), ms | p90, ms | Prefill p50, ms | Denoise p50, ms | Seed-zero relative RMS | Mean over 16 | Worst of 16 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2/10 | INT8 control | 66.88 (66.88–66.93) | 66.97 | 44.66 | 21.82 | 1.80% | 2.10% | 3.71% |
| 2/10 | Hadamard down | 68.13 (68.09–68.22) | 68.19 | 45.90 | 21.81 | 2.81% | 1.38% | 2.81% |
| 3/50 | INT8 control | 94.10 (94.07–94.13) | 94.21 | 67.12 | 26.50 | 2.02% | 5.26% | 10.82% |
| 3/50 | Hadamard down | 94.09 (94.08–94.14) | 94.24 | 67.23 | 26.40 | 2.20% | 5.61% | 15.44% |

**Expert kernels.** At horizon 10, the oMLX affine8 kernel reduced median
denoise from 21.78 to 16.80 ms with a 2.11% mean fixture error. It is the
expert candidate for the closed-loop gate. MXFP8 weights also reduced median
latency. Adding MXFP8 activation quantization put the median back near the
control. Hadamard W8A8 and split-K TensorOps increased horizon-10 latency.
Wide GEMV and split-K TensorOps increased horizon-50 latency.
[Expert timing](../results/expert_kernels_timing.jsonl) · [Expert action errors](../results/expert_kernels_accuracy.jsonl)

| Cameras/horizon | Variant | End-to-end p50 (range), ms | p90, ms | Prefill p50, ms | Denoise p50, ms | Seed-zero relative RMS | Mean over 16 | Worst of 16 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2/10 | INT8 control | 66.82 (66.81–66.93) | 66.88 | 44.64 | 21.78 | 1.80% | 2.10% | 3.71% |
| 2/10 | MXFP8 weights | 64.82 (64.80–64.82) | 64.92 | 44.39 | 20.01 | 1.41% | 2.09% | 3.45% |
| 2/10 | MXFP8 weights and activations | 67.03 (67.00–67.07) | 67.14 | 44.39 | 22.23 | 1.43% | 2.31% | 3.97% |
| 2/10 | Hadamard W8A8 | 74.83 (74.77–74.84) | 74.90 | 44.49 | 29.89 | 2.02% | 2.16% | 3.77% |
| 2/10 | Split-K TensorOps | 72.12 (72.08–72.21) | 72.20 | 44.65 | 27.09 | 1.78% | 2.10% | 3.70% |
| 2/10 | oMLX affine8 | 61.58 (61.56–61.59) | 61.64 | 44.37 | 16.80 | 1.78% | 2.11% | 3.82% |
| 3/50 | INT8 control | 94.04 (93.92–94.17) | 94.12 | 67.11 | 26.43 | 2.02% | 5.26% | 10.82% |
| 3/50 | Wide GEMV | 128.72 (128.68–128.73) | 128.84 | 67.20 | 60.97 | 1.97% | 5.25% | 11.13% |
| 3/50 | Split-K TensorOps | 106.40 (106.30–106.53) | 106.51 | 67.14 | 38.70 | 2.03% | 5.26% | 11.04% |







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

### Flow-step fixture replay

These scores replay the timed candidate precision settings against an independently saved
10-step FP32 reference with TF32 disabled.
[Matching fixture records](../results/flow_steps_matched_accuracy.jsonl)

| Steps | Seed-zero relative RMS | Mean relative RMS over 16 inputs |
|---:|---:|---:|
| 10 | 1.80% | 2.10% |
| 5 | 4.57% | 6.89% |
| 2 | 19.12% | 33.44% |
| 1 | 94.34% | 80.05% |

### Final matched comparison

The control, accepted individual settings and candidate combinations were interleaved in
the same three rounds on the two-camera, horizon-10 `pi05_libero` input.
The harness retained 48 official runs and 47 contended attempts.
[Timing attempts](../results/speed_next_final_timing.jsonl) · [Action errors](../results/speed_next_final_accuracy.jsonl) · [Closed-loop results](../results/speed_next_rollouts.jsonl)

| Steps | Image tokens kept | Expert | E2E p50 (range), ms | p90, ms | Seed-zero relative RMS | Mean over 16 | LIBERO-10 |
|---:|---:|---|---:|---:|---:|---:|---|
| 10 | 100% | BF16 | 66.80 (66.78–66.86) | 66.86 | 1.80% | 2.10% | 473/500 |
| 1 | 75% | oMLX affine8 | 41.32 (41.27–41.33) | 41.41 | 98.18% | 80.59% | 464/500 |
| 1 | 75% | BF16 | 42.08 (42.04–42.08) | 42.16 | 98.05% | 80.58% | Screened |
| 2 | 75% | oMLX affine8 | 42.95 (42.90–43.04) | 43.00 | 19.38% | 33.99% | Screened |
| 2 | 75% | BF16 | 44.21 (44.18–44.24) | 44.29 | 19.27% | 33.95% | Screened |
| 1 | 100% | oMLX affine8 | 46.59 (46.56–46.61) | 46.65 | 94.44% | 80.08% | Screened |
| 1 | 100% | BF16 | 47.39 (47.35–47.40) | 47.45 | 94.34% | 80.05% | 463/500 |
| 5 | 75% | oMLX affine8 | 47.92 (47.92–47.96) | 48.03 | 5.81% | 8.21% | Screened |
| 2 | 100% | oMLX affine8 | 48.30 (48.25–48.34) | 48.41 | 19.35% | 33.43% | Screened |
| 2 | 100% | BF16 | 49.53 (49.52–49.54) | 49.62 | 19.12% | 33.44% | 457/500 |
| 5 | 75% | BF16 | 50.64 (50.63–50.77) | 50.77 | 5.69% | 8.38% | Screened |
| 5 | 100% | oMLX affine8 | 53.30 (53.30–53.33) | 53.39 | 4.55% | 5.80% | Screened |
| 5 | 100% | BF16 | 56.03 (56.02–56.04) | 56.12 | 4.57% | 6.89% | 459/500 |
| 10 | 75% | oMLX affine8 | 56.12 (56.07–56.16) | 56.19 | 7.10% | 2.86% | Screened |
| 10 | 75% | BF16 | 61.36 (61.31–61.48) | 61.46 | 7.06% | 2.94% | 463/500 |
| 10 | 100% | oMLX affine8 | 61.68 (61.66–61.69) | 61.74 | 1.78% | 2.11% | 465/500 |

### Opt-in fast preset

The preset uses one flow step, 75% image token retention and the oMLX affine8
expert with tuned MLX, split-K/V expert attention and calibrated grouped INT8
Gemma prefill. On the M5 Max Mac Studio, the matched median end-to-end latency
fell from **66.80 to 41.32 ms (−38.1%)**. Both policies used the same two-camera,
horizon-10 `pi05_libero` input. The control used ten steps, full image retention
and BF16 expert projections. The boundary starts with CPU inputs and ends
with raw CPU actions. [Interleaved timing records](../results/speed_next_final_timing.jsonl)

The preset completed **464/500 LIBERO-10 episodes** with a 95% Wilson interval
of **90.19–94.75%**, overlapping the control's **92.26–96.26%** interval
(473/500). The success-rate point estimate was **−1.8 percentage points**.
The preset qualifies under the specified interval-overlap rule.
Six candidates were gated against the same ten-step control.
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
