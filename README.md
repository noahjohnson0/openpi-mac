# openpi-mac: π0.5 on Apple Silicon

Physical Intelligence's [π0.5](https://www.physicalintelligence.company/blog/pi05), rewritten in MLX and served from a
Mac to openpi's own clients. Unofficial; not affiliated with Physical Intelligence. openpi is pinned unmodified as
`third_party/openpi`.

![π0.5 on a Mac Studio completing four LIBERO-10 tasks](media/libero10_rollouts.gif)

*PI's `pi05_libero` checkpoint on a Mac Studio (M5 Max), driven by openpi's unmodified LIBERO client. Simulated real
time; the simulator waits while each chunk is computed. 17 of 18 episodes recorded for this video succeeded.*

- **PI's accuracy, on a Mac.** 2,000 LIBERO episodes: **96.75%** mean success vs PI's published **96.85%**. Every
  per-suite PI number lies inside our 95% interval.
- **Fastest bf16 π0.5 on a Mac that we know of.** **79 ms** per action chunk at LIBERO's input shape on an M5 Max, against
  89 ms for [FlashRT](https://github.com/flashrt-project/FlashRT)'s hand-written Metal pipeline on the same machine
  (115 vs 83 ms at horizon 50). openpi's own PyTorch model takes 698 ms on an M4 Max (MPS) and 123 ms on an
  RTX 4070 SUPER with `torch.compile`.
- **GPU and Neural Engine together.** On an M4 Max, offloading part of the vision encoder and Gemma's MLP to the
  Neural Engine cuts latency 15% (498 → 422 ms).
- **Drop-in for openpi.** Byte-compatible websocket server with openpi's transforms (`pi05_libero`, `pi05_droid`);
  fp32 parity with openpi's PyTorch model at ~1e-6; bf16 error matches PyTorch's.

## LIBERO

openpi's protocol unchanged: 10 tasks × 50 trials per suite, replan every 5 steps, seed 7, 10 flow steps, bf16.

| suite | success | 95% interval | PI |
|---|---|---|---|
| Spatial | 494/500 (98.8%) | 97.4–99.4 | 98.8% |
| Object | 493/500 (98.6%) | 97.1–99.3 | 98.2% |
| Goal | 492/500 (98.4%) | 96.9–99.2 | 98.0% |
| LIBERO-10 | 456/500 (91.2%) | 88.4–93.4 | 92.4% |
| **mean** | **96.75%** | | **96.85%** |

Records: `results/libero.jsonl` (run with SigLIP's GELU in bf16, now `--siglip-bf16-gelu`).

## Latency (M5 Max, bf16, 10 flow steps)

Median of three official runs (idle machine verified by the harness), each 30 timed chunks.

| input | plain | tuned | FlashRT, same Mac |
|---|---|---|---|
| 2 cameras, horizon 10 (LIBERO) | 84.9 ms | **79.3 ms** | 89.2 ms |
| 2 cameras, horizon 50 | 90.2 ms | **83.5 ms** | 115.4 ms |
| 3 cameras, horizon 50 | 112.0 ms | **104.1 ms** | 144.3 ms |

FlashRT BF16 build `b774cc11` used the same checkpoint, images, tokens, and noise at the
end-to-end boundary. FlashRT INT8 SmoothQuant measured 67.6 ms at the LIBERO shape.
[MLX BF16 records](results/bf16_headline.jsonl) and [FlashRT comparisons](results/flashrt_compare.jsonl).

The opt-in Gemma INT8 policy measured **66.92 ms** end to end at the same
two-camera, horizon-10 shape. It passed LIBERO-10 at **460/500 (92.0%)**.
The calibration, action fidelity, and exact serving options are in
[the INT8 investigation](docs/PERF.md#int8-fidelity-investigation).
[INT8 timing](results/mlx_int8_corrected.jsonl) and [LIBERO results](results/libero_int8.jsonl).
"Tuned" is opt-in and passes the same accuracy test. Every experiment, including the ones that lost:
[docs/PERF.md](docs/PERF.md). Neural Engine: [docs/ANE.md](docs/ANE.md).

## Run it

```bash
git clone --recursive https://github.com/noahjohnson0/openpi-mac && cd openpi-mac && uv sync
uv run python -m openpi_mac.mlx_pi.convert ~/.cache/openpi-mac/pi05_base ~/.cache/openpi-mac/pi05_base_mlx_bf16
uv run python -m openpi_mac.serving.server --config pi05_libero --port 8000 \
    --checkpoint ~/.cache/openpi-mac/pi05_libero_mlx_bf16 --norm-stats ~/.cache/openpi-mac/pi05_libero_jax/assets
```

Weights: a PyTorch-format π0.5 checkpoint (`model.safetensors` from openpi's converter or `lerobot/pi05_base`) and
`paligemma_tokenizer.model` under `~/.cache/openpi-mac/`; `scripts/convert_openpi_jax.sh` converts PI's JAX
checkpoints. LIBERO: `bash scripts/libero_env.sh`, then `bench/libero_eval.py`. Tests: `uv run --group dev pytest`.

Related: [FlashRT](https://github.com/flashrt-project/FlashRT) (Metal π0.5), [LeRobot](https://github.com/huggingface/lerobot)
(π0.5 on MPS), real-time chunking ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
