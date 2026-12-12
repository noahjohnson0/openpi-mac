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

These are baseline timings for the synthetic `pi05_base` workload. The tuned runs remain experimental. The repository has no closed-loop score for that setting or shape-matched full-checkpoint fp32 error covering all rows. The raw attempts include the exact variants, rejected rounds and recorded telemetry. The fine-tuned LIBERO score belongs to plain inference. [Final timing records](../results/mlx_m5_max.jsonl) · [Suite records](../results/libero.jsonl)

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
