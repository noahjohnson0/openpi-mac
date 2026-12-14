# openpi-mac

An unofficial macOS port of Physical Intelligence’s π0.5. It aims for LIBERO success rates that match the reference implementation and for inference fast enough to drive real-robot cloth folding on Apple Silicon. No real robot has run it yet. The measured backend is MLX with custom Metal kernels; a PyTorch MPS path is included but has no current measurements. The MLX server accepts the pinned openpi client’s LIBERO and DROID observation formats.

## Results

<!--src bf=results/libero.jsonl{protocol.trials_per_task=50}-->
**The bf16 MLX backend completed 1,935 of 2,000<!--rec:bf:sum(result.successes);sum(result.episodes)--> LIBERO episodes successfully (96.75%<!--rec:bf:sum(result.successes)/sum(result.episodes)*100-->)** at revision `11eb1d3`. It served PI’s `pi05_libero` on a 40-GPU-core M5 Max Mac Studio with 128 GiB of memory. The bf16 policy used bf16 SigLIP GELU, two camera views, horizon 10 and ten flow steps. Each suite covered ten tasks with 50 trials each. The client replanned every five simulator steps, with client seed 7 and server seed 0. The intervals below are two-sided 95% Wilson intervals over episodes. The pooled interval describes these trials on the fixed task set. The current default, with fp32 SigLIP GELU, has no LIBERO run yet. [Per-task counts, token lengths and environment](results/libero.jsonl)

<!--table bf
cols: - | sum(result.successes), sum(result.episodes) | wilson_lo(sum(result.successes), sum(result.episodes))*100, wilson_hi(sum(result.successes), sum(result.episodes))*100
-->

| Suite | Successful episodes | 95% Wilson interval |
|---|---:|---:|
| Spatial | 494/500 | 97.41–99.45% <!--row:{result.suite=libero_spatial}--> |
| Object | 493/500 | 97.14–99.32% <!--row:{result.suite=libero_object}--> |
| Goal | 492/500 | 96.87–99.19% <!--row:{result.suite=libero_goal}--> |
| LIBERO-10 | 456/500 | 88.39–93.38% <!--row:{result.suite=libero_10}--> |
| **Pooled** | **1,935/2,000** | **95.88–97.44%** <!--row:{}--> |

![LIBERO-10 simulation rollouts](media/libero10_rollouts.gif)

The video uses openpi’s LIBERO entry point through the macOS offscreen renderer. DROID has a weight-free observation and action-shape test. [Wrapper](scripts/libero_main_mac.py) · [Serving tests](tests/test_serving.py)

<!--src int8=results/libero_int8.jsonl{name=libero_libero_10_shipped_int8}-->
<!--src int8a=results/libero_int8.jsonl{name=libero_libero_10_mlx_grouped_int8}-->
<!--src acc=results/mlx_int8_accuracy.jsonl{name=libero-reserved-grouped}-->
**Calibrated Gemma INT8 completed 933 of 1,000<!--rec:int8a.result.successes+int8.result.successes;int8a.result.episodes+int8.result.episodes--> LIBERO-10 episodes over two runs of the same configuration** on the M5 Max Mac Studio: 460 of 500<!--rec:int8a:result.successes;result.episodes--> (92.0%<!--rec:int8a:result.successes/result.episodes*100-->, 95% Wilson interval 89.29–94.07%<!--rec:int8a:result.wilson95[0]*100;result.wilson95[1]*100-->) at `31e5462`, and 473 of 500<!--rec:int8:result.successes;result.episodes--> (94.6%<!--rec:int8:result.successes/result.episodes*100-->, 95% Wilson interval 92.26–96.26%<!--rec:int8:result.wilson95[0]*100;result.wilson95[1]*100-->) at serving revision `08edb4c`. On 33<!--rec:acc:count(sample_ids)--> reserved observations from the same fine-tune, aggregate relative RMS error over the seven robot action channels was **0.51%<!--rec:acc:vs_fp32.aggregate.rel_rms*100--> against fp32**. INT8 prefill needs an M5-class GPU (Metal tensor API). [Rollout records](results/libero_int8.jsonl) · [Action-error records](results/mlx_int8_accuracy.jsonl)

<!--src ctl=results/fast_head_timing.jsonl{label=official,result.num_steps=10}-->
<!--src fast=results/fast_head_timing.jsonl{label=official,result.num_steps=1}-->
**Opt-in fast preset (experimental).** On the M5 Max Mac Studio, the shipped `--fast` flag reduced median policy latency from **66.88<!--rec:ctl:median(result.median_ms)--> to 41.30 ms<!--rec:fast:median(result.median_ms)--> (−38.2%<!--rec:pct(median(fast.result.median_ms), median(ctl.result.median_ms))-->)**<!--cmp:ctl,fast vary=result.num_steps,result.steps,result.prefix_tokens,result.image_tokens,result.image_keep_ratio,result.expert_linear--> against the calibrated ten-step INT8 control. Both used the same two-camera, horizon-10 `pi05_libero` fixture. Timing starts with CPU inputs and ends with raw CPU actions, before WebSocket serialization. The preset uses one flow step, 75%<!--rec:fast:result.image_keep_ratio*100--> image token retention and an oMLX affine8 expert. It needs an M5-class GPU (Metal tensor API) and the pinned oMLX checkout. [Shipped-flag timing records](results/fast_head_timing.jsonl)

<!--src fastacc=results/speed_next_final_accuracy.jsonl{steps=1,inference_argv.21=0.75,inference_argv.23=omlx-affine8}-->
<!--src fastroll=results/speed_next_rollouts.jsonl{name=libero_libero_10_combo-steps1-prune-expert}-->
The preset changes the numerical behavior of the policy. Its **mean relative RMS action error was 80.59%<!--rec:fastacc:mean_rel_rms*100--> against 10-step FP32** across the 16<!--rec:fastacc:count(samples)--> synthetic fixtures. [Action-error records](results/speed_next_final_accuracy.jsonl) · [Fast preset setup](docs/PERF.md#opt-in-fast-preset)

The explicit flags behind the preset completed **464/500<!--rec:fastroll:result.successes;result.episodes--> LIBERO-10 episodes** (95% Wilson interval 90.19–94.75%<!--rec:fastroll:result.wilson95[0]*100;result.wilson95[1]*100-->). The preset was chosen using LIBERO-10 rollouts on these same 500 episodes, so this score is not an independent estimate of its success rate. A separate fixed-input replay verified the shipped flag against the explicit flags through both the raw policy and the WebSocket server. [Fast rollout](results/speed_next_rollouts.jsonl) · [Parity records](results/fast_head_parity.jsonl)

The full study covers the calibrated INT8 serving options, both timing boundaries, same-machine FlashRT results and the historical MLX bf16 experiments. [INT8 investigation](docs/PERF.md#int8-fidelity-investigation) · [Performance study](docs/PERF.md) · [Measurement index](results/README.md)

The MLX server supports inference-time Real-Time Chunking and a towel-folding schema for compatible checkpoints and adapters. The LIBERO client offers fixed-delay, measured-delay and paper-aligned schedules. RTC is Physical Intelligence's published method, implemented here. LIBERO measurements of it on an M5 Max Mac Studio are in the protocol document. [RTC protocol, raw records, and serving examples](docs/REALTIME.md)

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
