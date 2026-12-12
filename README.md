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

https://github.com/user-attachments/assets/be23d540-ef22-438c-aa0a-10612fbc27d5

The video uses openpi’s LIBERO entry point through the macOS offscreen renderer. DROID has a weight-free observation and action-shape test. [Wrapper](scripts/libero_main_mac.py) · [Serving tests](tests/test_serving.py)

**The merged Gemma INT8 serving path completed 473 of 500 LIBERO-10 episodes (94.6%, 95% Wilson interval 92.26–96.26%).** The earlier INT8 run completed 460 of 500 (92.0%, 95% Wilson interval 89.29–94.07%). At the same two-camera, horizon-10 shape on synthetic `pi05_base` inputs, the median was **66.92 ms end to end** across three official runs on the same Mac Studio, compared with **79.80 ms** for tuned MLX bf16 in the interleaved sweep. The fixed input had **1.96% relative RMS action error** against fp32. On 33 reserved observations using the `pi05_libero` checkpoint, aggregate error was **0.51%**. [Rollout record](results/libero_int8.jsonl) · [Timing records](results/mlx_int8_corrected.jsonl) · [Action-error records](results/mlx_int8_accuracy.jsonl)

**Opt-in fast preset.** On the M5 Max Mac Studio, median end-to-end latency fell from **66.80 to 41.32 ms (−38.1%)** in a matched sweep on two-camera, horizon-10 `pi05_libero` inputs. The preset uses one flow step, 75% image token retention and an oMLX affine8 expert. [Matched timing records](results/speed_next_final_timing.jsonl)

The preset completed **464/500 LIBERO-10 episodes**. Its 95% Wilson interval of **90.19–94.75%** overlaps the tuned INT8 control's **92.26–96.26%** interval (473/500). [Fast rollout](results/speed_next_rollouts.jsonl) · [Control rollout](results/libero_int8.jsonl)

The preset changes the numerical behavior of the policy. Its **mean relative RMS action error was 80.59% against 10-step FP32** across the 16 synthetic fixtures. Enable it with `--fast` after setting up calibration and the oMLX kernel. [Action-error records](results/speed_next_final_accuracy.jsonl) · [Fast preset setup](docs/PERF.md#opt-in-fast-preset)

The full study covers the calibrated INT8 serving options, both timing boundaries, same-machine FlashRT results and the historical MLX bf16 experiments. [INT8 investigation](docs/PERF.md#int8-fidelity-investigation) · [Performance study](docs/PERF.md) · [Measurement index](results/README.md)

The MLX server supports inference-time Real-Time Chunking and a towel-folding schema for compatible checkpoints and adapters. The LIBERO client offers fixed-delay, measured-delay and paper-aligned schedules. [RTC protocol, raw records, and serving examples](docs/REALTIME.md)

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

To train a robot-specific adapter from LeRobot demonstrations, install the training extra and use the same robot transform for normalization, training and serving. [MLX LoRA training and towel smoke test](docs/TRAINING.md)
