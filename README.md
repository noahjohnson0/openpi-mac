# openpi-mac

An unofficial Apple Silicon port of Physical Intelligence’s π0.5. The MLX server accepts the pinned openpi client’s LIBERO and DROID observation formats. The repository also includes a PyTorch MPS implementation.

## Results

**The plain MLX policy completed 1,935 of 2,000 LIBERO episodes successfully (96.75%).** It served PI’s `pi05_libero` on a 40-GPU-core M5 Max Mac Studio with 128 GiB of memory. The bf16 policy used bf16 SigLIP GELU, two camera views, horizon 10 and ten flow steps. Each suite covered ten tasks with 50 trials each. The client replanned every five simulator steps, with client seed 7 and server seed 0. The intervals below are two-sided 95% Wilson intervals over episodes. The pooled interval describes these trials on the fixed task set. [Per-task counts, token lengths and environment](results/libero.jsonl)

| Suite | Successful episodes | 95% Wilson interval |
|---|---:|---:|
| Spatial | 494/500 | 97.41–99.45% |
| Object | 493/500 | 97.14–99.32% |
| Goal | 492/500 | 96.87–99.19% |
| LIBERO-10 | 456/500 | 88.39–93.38% |
| **Pooled** | **1,935/2,000** | **95.88–97.44%** |

![LIBERO-10 simulation using the MLX policy](media/libero10_rollouts.gif)

The video uses openpi’s LIBERO entry point through the macOS offscreen renderer. DROID has a weight-free observation and action-shape test. [Wrapper](scripts/libero_main_mac.py) · [Serving tests](tests/test_serving.py)

The M5 Max latency study used the base checkpoint and synthetic observations. Its tuned configuration still needs a matched fp32 action-error measurement and a closed-loop LIBERO evaluation on the fine-tuned checkpoint. The experimental options, timing boundaries and negative results are documented alongside the records. [Performance study](docs/PERF.md) · [All final timing attempts](results/mlx_m5_max.jsonl)

[Watch the LIBERO rollout video](https://github.com/user-attachments/assets/be23d540-ef22-438c-aa0a-10612fbc27d5)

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
