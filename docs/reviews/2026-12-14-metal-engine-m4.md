# Review: Metal engine on GPUs without tensor units (2026-12-14)

Change under review: the `simdgroup_matrix` kernel set in `native/metal_engine/kernels/simd`, its selection by GPU family,
`build.sh`, `bench/metal_engine.sh`, the tests, `docs/METAL_ENGINE.md` and the new `results/metal_engine_*.jsonl` rows.

An independent reviewer was given the diff and MLX 0.32.5's source, without the author's conclusions. On a base M5 it ran
both kernel sets, and MLX on the route it takes for other GPUs. It found no correctness bug for the shapes the model
uses, no out-of-bounds write over 3,000 GEMM and 143 attention shapes, and bit-identical M5 outputs before and after the change
with the same library. It had no GPU without tensor units and no checkpoint. It reported the findings below.

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| R1 | `inference_options.py` | `--tuned` padded SigLIP heads on GPUs without tensor units, where the padding only slows MLX, so the timing comparison would have been unfair | high | Padding only where MLX has tensor-unit attention; both policies measured again |
| R2 | `simd.py`, tests | Bit-exactness holds on Pro and Max GPUs; MLX picks other tiles or split limits on base and Ultra GPUs, and the tests would fail there | medium | Docstrings and page corrected; tests use the tolerance there and pass with MLX on its base, Pro/Max and Ultra routes |
| R3 | Numerics | The list of differences from MLX described only the tensor path, and did not say that MLX's `split-kv` setting runs unfused attention without tensor units | medium | List moved; stated |
| R4 | attention tests | The bound, relative to MLX's less accurate path, would pass a kernel twice as inaccurate | medium | Fixed bound added, about 10% above the measured error |
| R5 | Numerics | Comparison wording without a marker failed the claims check | medium | Reworded |
| R6 | tests on M5 | 31 comparisons with MLX skipped on GPUs with tensor units | medium | They now run in a process where MLX takes its route for an M4 Pro |
| R7 | `bench/policy_accuracy.py` | Accuracy records did not name the kernel set, and the bench script did not clear the variable that forces one | medium | Records carry `kernels` and `metal_library`; the script clears the variable |
| R8 | `simd.py` | K not divisible over the simdgroups would read past K | low | Raises `ValueError` |
| R9 | `bench/metal_engine.sh` | Any failure of the tensor-unit check dropped the INT8 control silently | low | A failure now stops the script |
| R10 | engine page | Two tables selected rows by label only and would mix machines if their files gained rows from others | low | Roofline table filtered by commit; no rows were added to the options file |
| R11 | build section | Running needs macOS 26.2, which was not stated | low | Stated |
| R12 | `host.py` | A library built before the change failed with `AttributeError` | low | The error names the build script |

## Second pass, on the fixes and the records

The reviewer confirmed the other resolutions, ran the tests with MLX on its base, Ultra and M1 to M3 routes, and checked
the new rows: earlier rows unchanged, commits and digests valid, both policies of each pair at the same settings, rounds
interleaved, contended attempts kept.

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| S1 | `tests/test_measurements.py` | The new RTX 4090 rows broke the test of that file | high | The test checks each host's rows separately |
| S2 | Speed | The page named the wrong items as specific to the tensor kernels | medium | Corrected |
| S3 | Other Macs | The power mode and the Mac model are not in the records | medium | Removed |
| S4 | results/README.md, Other Macs | Stage profiles of the M4 Macs were announced before they existed | medium | Published with this change; the text matches the rows |
| S5 | Other Macs | Wrong order of timing and scoring, and the reference's machine was not named | low | Corrected |
| S6 | results/README.md | The linked host manifest describes only the first RTX 4090 machine | low | Second manifest added |
| S7 | Numerics | The modulations and the patch embedding also differ from MLX without tensor units | low | Stated |
| S8 | tests | The expected skip count also matched larger counts | low | Matched exactly |
| S9 | Speed | A reason was worded as a measured effect | low | Reworded as the design reason |
