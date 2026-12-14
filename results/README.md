# Measurement provenance

| Record | What it supports |
|---|---|
| [towel_lora_m4.jsonl](towel_lora_m4.jsonl) | Training smoke on a three-camera LeRobot export. Includes every update, validation losses, and contention snapshots. Cache paths use `$OPENPI_MAC_HOME`. |
| [train_4090.jsonl](train_4090.jsonl) | Official openpi JAX π0.5 LoRA training speed on one rented RTX 4090 on the towel export, at batch 8 and 32. Raw data; no comparison with the Mac runs is published. Includes every update, `nvidia-smi` samples, package versions, contention snapshots and the [host manifest](hosts/rtx4090.json). Speed only. |
| [cuda_4090_inference.jsonl](cuda_4090_inference.jsonl) | Official openpi JAX π0.5 LIBERO inference latency on rented RTX 4090s, in two- and three-slot image layouts. Raw data; no comparison with the Mac runs is published. Rows at `3f31831` ran on a second machine with `XLA_PYTHON_CLIENT_PREALLOCATE=false` and record JAX's own peak and active memory. They are labelled contended because `nvidia-smi` listed a compute process that the script could not match to its own process IDs, so they are no evidence of speed. Includes every latency, `nvidia-smi` samples, package versions, contention snapshots and the host manifests ([first](hosts/rtx4090_inference.json), [second](hosts/rtx4090_inference_memory.json)). |
| [libero.jsonl](libero.jsonl) | Closed-loop success of the historical plain bf16 LIBERO policy, including per-task counts and suite Wilson intervals. The first row is a smoke test. |
| [mlx_m5_max.jsonl](mlx_m5_max.jsonl) | All attempts from the final M5 Max Mac Studio plain/tuned latency experiments. Each shape and variant has three rows labelled official by the historical harness. |
| [mlx_m5_max_experiments.jsonl](mlx_m5_max_experiments.jsonl) | Exploratory single-option sweeps and subsequent combinations, including unsuccessful options, the interrupted first sweep and rejected rounds. |
| [bench.jsonl](bench.jsonl) | Two earlier contended plain measurements with identifiable code. They are excluded from latency estimates. |
| [upstream_fixture.jsonl](upstream_fixture.jsonl) | Direct CPU action-error measurement on a deterministic small model versus the pinned upstream PyTorch implementation. |
| [bf16_headline.jsonl](bf16_headline.jsonl) | Additional three-shape MLX bf16 control sweep, including rejected attempts. |
| [flashrt_bf16.jsonl](flashrt_bf16.jsonl) | Original two-camera BF16 Metal comparison at horizons 10 and 50. The benchmark code maps from `a64aa94` to standalone `0f84159`. |
| [flashrt_int8_matched.jsonl](flashrt_int8_matched.jsonl) | Single official sweep interleaving corrected MLX INT8, tuned MLX bf16, and FlashRT BF16 and INT8 at all three shapes. Includes action errors and rejected timing attempts. |
| [flashrt_compare.jsonl](flashrt_compare.jsonl) | Matched BF16 and INT8 FlashRT comparisons using shared inputs, both timing boundaries and raw-action error. |
| [libero_int8.jsonl](libero_int8.jsonl) | Corrected grouped INT8 LIBERO-10 run with totals, task rates and full inference options. |
| [mlx_int8_accuracy.jsonl](mlx_int8_accuracy.jsonl) | Raw-action accuracy for fixed fixtures and separate held-out and reserved observation sets, including per-sample errors for retained configurations. |
| [mlx_int8_bisect.jsonl](mlx_int8_bisect.jsonl) | Layer, projection and calibration ablations used to isolate the all-projection W8A8 accuracy failure. |
| [mlx_int8_corrected.jsonl](mlx_int8_corrected.jsonl) | Interleaved timing of corrected INT8 and tuned bf16 across three shapes and both timing boundaries. Includes contended attempts and Spotlight state. |
| [mlx_int8.jsonl](mlx_int8.jsonl) | Initial W8A8, MLX-version, kernel and runtime ablations, including rejected configurations. |
| [mlx_int8_profile.jsonl](mlx_int8_profile.jsonl) | Operator microbenchmarks for the initial INT8 study. The header contains the source revision for the following rows. |
| [flow_steps_timing.jsonl](flow_steps_timing.jsonl) | Interleaved timing for the flow-step pilot, including contended attempts. |
| [flow_steps_accuracy.jsonl](flow_steps_accuracy.jsonl) | Flow-step pilot action errors with TF32 disabled for both policies. |
| [flow_steps_matched_accuracy.jsonl](flow_steps_matched_accuracy.jsonl) | Flow-step action errors using the timing precision against a saved FP32 reference. |
| [flow_steps_smoke.jsonl](flow_steps_smoke.jsonl) | Flow-step setup check and initial rollout progress. |
| [pruning_timing.jsonl](pruning_timing.jsonl) | Interleaved image token retention sweep, including contended attempts. |
| [pruning_accuracy.jsonl](pruning_accuracy.jsonl) | Relative action errors from the same image token retention configurations. |
| [hadamard_down_timing.jsonl](hadamard_down_timing.jsonl) | Interleaved Gemma down-projection rotation timings at both horizons. |
| [hadamard_down_accuracy.jsonl](hadamard_down_accuracy.jsonl) | Action errors for the Gemma down-projection rotation sweep. |
| [expert_kernels_timing.jsonl](expert_kernels_timing.jsonl) | Interleaved action expert projection timings, including screened and contended attempts. |
| [expert_kernels_accuracy.jsonl](expert_kernels_accuracy.jsonl) | Action errors for the expert projection sweep. |
| [speed_next_final_timing.jsonl](speed_next_final_timing.jsonl) | Official interleaved timing and contended attempts for the fast preset, tuned INT8 control and screened combinations. |
| [speed_next_final_accuracy.jsonl](speed_next_final_accuracy.jsonl) | Relative RMS action error against the shared FP32 fixture for each timed combination. |
| [speed_next_rollouts.jsonl](speed_next_rollouts.jsonl) | LIBERO-10 rollout counts and Wilson intervals for the fast preset and individual changes, paired with the control in `libero_int8.jsonl`. |
| [fast_head_timing.jsonl](fast_head_timing.jsonl) | Interleaved timing of the shipped `--fast` path and matched control on the Mac Studio. |
| [fast_head_parity.jsonl](fast_head_parity.jsonl) | Raw and WebSocket action comparisons of `--fast` against the timed source revision, including input seeds and action digests. |
| [rtc-current/realtime_runs.jsonl](rtc-current/realtime_runs.jsonl) | RTC parity, fixed-delay and measured-delay rollouts on the M5 Max Mac Studio, one reported attempt per run. [Summary](rtc-current/realtime_libero.csv) |
| [rtc-current/realtime_runs_superseded.jsonl](rtc-current/realtime_runs_superseded.jsonl) | Every earlier attempt of those runs, each naming the attempt that replaced it. |
| [rtc-current/realtime_inference.jsonl](rtc-current/realtime_inference.jsonl) | Paired BF16 policy timings for plain and RTC sampling. |
| [rtc-current/realtime_environment.jsonl](rtc-current/realtime_environment.jsonl) | Environment, package inventories and asset digests of each attempt. |
| [realtime_runs.jsonl](rtc-historical/realtime_runs.jsonl) | Historical RTC parity, fixed-delay, measured-delay and literature rollouts with per-episode records. [Mac overview](rtc-historical/realtime_libero.csv) · [Literature overview](rtc-historical/realtime_literature.csv) |
| [realtime_inference.jsonl](rtc-historical/realtime_inference.jsonl) | Historical paired BF16 policy timings for plain and RTC sampling. |
| [realtime_environment.jsonl](rtc-historical/realtime_environment.jsonl) | Hardware identities, recovered package inventories and checkpoint digests for the historical RTC archive. |
| [rtc_native_metal_test.xml](rtc_native_metal_test.xml) | Native Metal INT8 calibrated RTC test on M5 Max at `348248e`. The test report uses the chip class as the hostname. |
| [rtc_validation.jsonl](rtc_validation.jsonl) | Standalone functional checks for the towel adapter, native Metal INT8 RTC, and tuned LIBERO. See the [RTC claim-to-record index](../docs/REALTIME.md#claim-to-record-index). |
| [metal_engine_timing.jsonl](metal_engine_timing.jsonl) | Interleaved timing of the standalone Metal engine, the tuned BF16 MLX policy and the tuned INT8-prefix MLX control at two cameras and horizon 10, including contended attempts, at several engine versions. Rows at `b4fcd44` and `f4a420b` are from the M5 Max, and those at `b95144d` add the kernel set to the record. In the M4 Max and M4 Pro rows at `b95144d` the MLX policy padded the SigLIP heads, which only helps on GPUs with tensor units, so no comparison uses them. The M4 Pro rows at `5dd8c35` replace them. Engine rows record the Metal library digest. See [the engine page](../docs/METAL_ENGINE.md). |
| [metal_engine_accuracy.jsonl](metal_engine_accuracy.jsonl) | Raw-action error of the same policies against one saved FP32 reference over 16 fixed inputs, at several engine versions. Rows at `413b84c` and `f4a420b` are from the M5 Max. `b95144d` and `5dd8c35` include other Macs, named in `env.machine`. |
| [metal_engine_libero.jsonl](metal_engine_libero.jsonl) | LIBERO-10 closed loop (50 trials per task, server seed 0, client seed 7) with `--engine metal`, BF16, per-task counts, one run at each of two engine versions (`54120d0` and `f4a420b`). The first run's serialized protocol and server arguments are MLX parser defaults, several of which the engine does not use: token bucket, evaluation mode, ANE model, smooth alpha, fp32 SigLIP GELU and the absent expert-attention option. The second run's arguments name bf16 GELU and split-KV attention; its evaluation mode, ANE model and smooth alpha are still unused defaults. The engine computes SigLIP GELU in bf16 with split-KV expert attention. The first run's `libero_commit` holds the openpi commit. The records do not hold the Metal library digest. |
| [metal_engine_options_timing.jsonl](metal_engine_options_timing.jsonl) | Interleaved timing at `5b61134` of each Metal engine change switched on alone (`result.engine_options`) beside the engine without any, kept and dropped changes, including contended attempts. |
| [metal_engine_roofline.jsonl](metal_engine_roofline.jsonl) | GPU time of each engine stage and operation, and the machine's measured GEMM rate and memory bandwidth, from `bench/roofline.py`: one profile at `5b61134` with no changes on, three at `f4a420b`, and those at `2fdfc71`, whose engine is the same as at `f4a420b`. The row at `b95144d` is from the M5 Max, and those at `5dd8c35` are from other Macs, named in `env.machine`. The four earlier profiles are labelled contended because they used 20 repetitions and, at `f4a420b`, other processes were busy afterwards. |
| [metal_engine_ane_vision.jsonl](metal_engine_ane_vision.jsonl) | SigLIP for one camera on the Neural Engine beside the engine's GPU stage for one and two cameras (`bench/ane_vision.py`), including contended attempts. Rows at `f4a420b` ran with MLX 0.32.4 and no digest of the Core ML export. Rows at `2fdfc71` checked the export against the checkpoint, and their memory figures include the MLX model loaded for that check. |
| [metal_engine_cpu_tail.jsonl](metal_engine_cpu_tail.jsonl) | One prefix layer's MLP projections: the text rows in Accelerate on the CPU beside all rows on the GPU (`bench/cpu_tail.py`), including contended attempts. |

The latency experiments used the 40-GPU-core M5 Max Mac Studio with 128 GiB of memory. The historical run methods specify macOS 27.2, Python 3.12.13, MLX 0.32.4, NumPy 2.5.4, a fixed seed of zero and the converted bf16 base checkpoint. The historical harness recorded power and contention snapshots. Its original labels are preserved, including its treatment of unavailable power readings. The source checkout identifies the checkpoint by name. The historical runs did not calculate a weight digest. The new driver hashes the weights. Process identifiers and names were removed from all recovered snapshots. [Original method and workloads](https://github.com/noahjohnson0/openpi-mac/blob/34c1fab/docs/PERF.md) · [Current timing and accuracy commands](../docs/PERF.md#reproduction)

Historical records now use reachable standalone revisions in `env.git_commit`. The `original_layout_commit` field preserves the corresponding revision from the former layout. Camera, horizon, precision, seeds, image size and timing boundary were recovered from the recorded flags, the benchmark source at that revision and its documented method. Valid text lengths were recomputed from the exact recorded task descriptions or fixed input and the public tokenizer. Attempt numbers follow original file order within a variant. Each final latency cell uses the median of the qualifying run medians.

| Former layout | Standalone | Experiment |
|---|---|---|
| `66a4199` | `8d12006` | Final MLX policy A/B |
| `aef5310` | `ecc3abf` | Individual inference options |
| `e83c192` | `51979a4` | Selective projections, row padding and combined policies |
| `8eb7ae5` | `985cbd9` | Interrupted initial experiment |
| `d40bcbb` | `11eb1d3` | LIBERO suites |
| `d169483` | `a265983` | Earlier plain timing |

The rollout client used upstream’s LIBERO entry point through the macOS rendering wrapper. Its command roots are portable placeholders for the checkout, cache and interpreters. Per-task success counts are reconstructed from the recorded task rates and trials, then summed and checked against the suite total. Wilson intervals use `bench/libero_eval.py:wilson95`. Latencies taken during concurrent simulation carry a different load and timing boundary from the idle policy benchmark. [Client dependency pins and rendering setup](../scripts/libero_env.sh)

## Excluded historical data

The former MPS sweep lacks a source revision and one action file was overwritten by a different camera configuration. The CUDA runs lack a source revision; [cuda_4090_inference.jsonl](cuda_4090_inference.jsonl) holds the current CUDA runs. Several older MLX and fidelity runs used a dirty tree or cite an unresolvable revision. A separate bf16 fidelity summary has a sample count and metrics but lacks the executing commit and run telemetry. Those data are retained in Git history at `1a9f936:results/` and excluded from the active evidence set. The surviving historical action arrays there are lossless NumPy conversions. The earlier clean revision corresponding to former `90a67c8` is `711b63b`; that mapping cannot reconstruct the uncommitted changes.

Published revision `e1e7206` has the same executable files used for the corrected timing sweep. The rollout command archived at that revision uses portable paths.
