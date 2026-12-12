# Experimental Neural Engine inference

The MLX policy can send selected camera views through an fp16 Core ML SigLIP model. The GPU encodes the remaining views and the runtime rejoins the features in camera order. A separate fixed-shape export can offload part of the Gemma prefix MLP. Core ML runs with `CPU_AND_NE`. Its compute-plan report gives planner assignments and estimated cost. This repository currently has no per-round ANE timing records supporting a speedup. [Vision runtime](../src/openpi_mac/ane/runtime.py) · [Gemma runtime](../src/openpi_mac/ane/gemma.py)

The vision exporter scales LayerNorm inputs by 1/32 to protect fp16 variance from overflow. The rounded epsilon in original activation units is 0.0001220703125, compared with 0.000001 in MLX. The difference matters most for tokens with very small channel variance. The end-to-end tests compare image features and action error on fixed trajectories when weights, reference dumps and exports are installed. [Exporter](../src/openpi_mac/ane/export.py) · [Parity tests](../tests/test_parity.py)

## Export and measure

Use macOS 15 or later on Apple Silicon. Install `flock` with `brew install flock`. Start from the converted bf16 base checkpoint described in [the benchmark setup](PERF.md#reproduction). Choose fresh export destinations. The exporter publishes complete packages and records component weight fingerprints. The compiler caches by package contents. An existing export without fingerprints needs to be regenerated.

```bash
export OPENPI_MAC_HOME="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
cache="$OPENPI_MAC_HOME"
ckpt="$cache/pi05_base_mlx_bf16"
vision="$cache/ane/base-vision-v2.mlpackage"
gemma="$cache/ane/base-gemma-t832-v2"
mkdir -p "$cache/ane" .scratch
uv sync --locked --extra ane
uv run --extra ane python -m openpi_mac.ane.export "$ckpt" --out "$vision" --plan
uv run --extra ane python -m openpi_mac.ane.gemma "$ckpt" "$gemma" --tokens 832 --channels 4096 --plan
flock "$cache/gpu.lock" uv run --extra ane python bench/ane_ab.py --ane-model "$vision" \
    --ane-gemma "$gemma" --cams 3 --rounds 3 --out .scratch/ane-ab.jsonl
```

This compares GPU and split policies on the same Mac using bf16 MLX, fp16 Core ML, three camera views, horizon 50, ten flow steps and the default token bucket. The driver rotates the variants each iteration, warms each five times and measures 30 calls. Its timer includes preparation and synchronization through the raw CPU chunk. It requires three qualifying rounds. Record the machine, software versions, all attempts and output metrics before reporting a latency change. [Interleaved driver](../bench/ane_ab.py)

The server accepts `--vision ane --ane-model PATH --ane-cameras 1` for vision and `--ane-gemma DIRECTORY` for a compatible Gemma split. Export both from the checkpoint being served. The Gemma program expects the exported prefix length, including vision tokens and padded text. The runtime logs a GPU fallback on a mismatch. Lower-level callers can pre-submit vision for a future observation. That measures pipelined throughput with a queued observation, a different boundary from a synchronous policy request. [MLX runtime](../src/openpi_mac/mlx_pi/runtime.py)
