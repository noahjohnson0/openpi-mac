# Measurement provenance

`mlx_m5_max.jsonl` contains all attempts from the three final interleaved A/B sweeps on an M5 Max Mac Studio. Each camera/horizon/variant combination has three records carrying the historical harness’s `official` label. The README takes the median of their `result.median_ms` values. The historical harness accepted some missing telemetry; its labels are preserved as recorded. Process names and identifiers were dropped from the snapshots, with the busiest CPU percentages retained. The historical plain and tuned SigLIP implementations evaluated GELU in bf16.

`libero.jsonl` starts with a six-episode smoke test. The following four 500-episode records are the closed-loop result. Command roots are portable placeholders for the checkout, interpreter and cache. The client uses upstream’s LIBERO entry point with macOS rendering and dependency substitutions documented in `scripts/libero_env.sh`. Server timings from parallel rollouts have a different load and boundary from the latency table.

The repository previously lived in a `mac/` subdirectory. The recorded revisions below identify the original runs, and the right column locates the corresponding change in the standalone history.

| Recorded revision | Standalone revision | Records |
|---|---|---|
| `66a4199` | `8d12006` | Final MLX A/B sweeps |
| `d40bcbb` | `11eb1d3` | LIBERO suites |
| `90a67c8` | `711b63b` | Earlier benchmark harness |
| `d169483` | `a265983` | Earlier benchmark harness |

`bench.jsonl` contains exploratory timings labelled contended. Some CUDA records lack a source revision, and the historical fidelity revision `4916613` has no verified mapping. The MPS sweep predates distinct camera-specific action filenames. Four surviving outputs were converted losslessly to NumPy and linked by configuration and recorded absolute mean. The three-camera bf16 SDPA ten-step output was overwritten in the historical sweep. These archives are excluded from the README comparisons.

`mlx_m5_max_fidelity.json` preserves the three metric records from the final A/B fidelity output. The output identifies the configurations and sample count but did not record a Git SHA. The reference was the dense MLX fp32 action chunk.
