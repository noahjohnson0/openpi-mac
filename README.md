# openpi-mac

An unofficial Apple Silicon port of Physical Intelligence’s π0.5. The MLX server accepts the pinned openpi client’s LIBERO and DROID observation formats. The repository also includes a PyTorch MPS implementation.

## Results

**LIBERO success was 1,935/2,000 (96.75%)** on an M5 Max Mac Studio with PI’s `pi05_libero` checkpoint. Spatial scored 494/500, Object 493/500, Goal 492/500 and LIBERO-10 456/500. The plain bf16 policy used bf16 SigLIP GELU, two cameras, horizon 10 and ten flow steps. Each suite included ten tasks with 50 trials each, replanning every five simulator steps. Client seed was 7 and server seed was 0. These are completed simulated episodes. PI separately reports 96.85%, with hardware and inference precision unspecified in its table. [Suite records](results/libero.jsonl) · [Upstream protocol and scores](third_party/openpi/examples/libero/README.md)

![LIBERO-10 simulation using the MLX policy](media/libero10_rollouts.gif)

The video uses openpi’s LIBERO entry point through the macOS offscreen rendering wrapper. DROID coverage is a weight-free schema and action-shape test. [Wrapper](scripts/libero_main_mac.py) · [Serving tests](tests/test_serving.py)

**Latency per action chunk** on an M5 Max Mac Studio, using `pi05_base`, bf16 with bf16 SigLIP GELU and ten flow steps. Each cell is the median of three qualifying run medians, with five warmups and 30 timed calls per run. Timing starts with synthetic CPU images, task text, normalized state and fixed noise, and ends with all 32 raw action channels on the CPU. Transport and robot-unit transforms are outside the timer. The tuned policy has a latency measurement at the LIBERO shape. Its closed-loop success rate is unmeasured. [Round records](results/mlx_m5_max.jsonl) · [Exact flags and method](docs/PERF.md)

| Cameras | Horizon | Plain | Tuned |
|---:|---:|---:|---:|
| 2 | 10 | 85.01 ms | 79.34 ms |
| 2 | 50 | 90.31 ms | 83.50 ms |
| 3 | 50 | 112.05 ms | 104.08 ms |

## Run it

On an Apple Silicon Mac with Git, curl and uv, fetch the LIBERO checkpoint (including its normalization assets) and tokenizer, then convert and serve. The JAX conversion uses a separate CPU Python environment and needs space for the original and both converted checkpoints.

```bash
git clone --recursive https://github.com/noahjohnson0/openpi-mac
cd openpi-mac
uv sync --locked --python 3.12
export OPENPI_MAC_HOME="${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}"
uv run python scripts/fetch_openpi_assets.py checkpoints/pi05_libero "$OPENPI_MAC_HOME/pi05_libero_jax"
uv run python scripts/fetch_openpi_assets.py --object --bucket big_vision paligemma_tokenizer.model "$OPENPI_MAC_HOME"
bash scripts/convert_openpi_jax.sh "$OPENPI_MAC_HOME/pi05_libero_jax" pi05_libero "$OPENPI_MAC_HOME/pi05_libero"
uv run python -m openpi_mac.mlx_pi.convert "$OPENPI_MAC_HOME/pi05_libero" "$OPENPI_MAC_HOME/pi05_libero_mlx_bf16"
uv run python -m openpi_mac.serving.server --config pi05_libero --checkpoint "$OPENPI_MAC_HOME/pi05_libero_mlx_bf16" \
    --norm-stats "$OPENPI_MAC_HOME/pi05_libero_jax/assets" --siglip-bf16-gelu --seed 0
```

The server binds to localhost on port 8000. Omit `--siglip-bf16-gelu` for the current plain default with fp32 GELU. Run CPU tests with `OPENPI_MAC_TEST_DEVICE=cpu uv run --group dev pytest`. [Rollout and parity commands](docs/PERF.md#reproduction) · [Experimental Neural Engine path](docs/ANE.md)
