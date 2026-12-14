# Review: Metal engine speed changes (2026-12-14)

Change under review: the kernel and scheduling changes in `native/metal_engine` and `src/openpi_mac/metal_engine`,
`bench/roofline.py`, `bench/ane_vision.py`, `bench/cpu_tail.py`, their tests, `docs/METAL_ENGINE.md`, the new
`results/metal_engine_*.jsonl` rows and the pull request description.

An independent reviewer was given the diff, the description and the committed records, and read the tracked sources.
It ran no GPU code. It reproduced every published number from the records, checked the round interleaving, the
commits, clean trees and checkpoint digests, confirmed that the engine code had not changed since the measured
revision, and found no correctness bug in the kernels or the host. It reported the findings below.

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| R1 | engine page | Still sent readers to the INT8-prefix MLX path when latency matters, which the new records contradict | high | Sentence removed |
| R2 | roofline records | The page and results/README.md gave only the repetition count as the reason for the missing official label; other processes were also busy after the run | medium | Profiles now follow the timing protocol (5 warmups, 30 runs, idle machine) and were recorded again; the page uses official rows only |
| R3 | roofline | The memory "floor" is not a floor: isolated expert projections run below it when their weights stay in the system cache | medium | The page calls it a reference time and states the cache effect; the script's docstring says the same of the `floor` fields |
| R4 | Neural Engine and CPU ideas | Both set unequal work side by side | medium | GPU numbers removed; the page states each device's own time and what the prefix would wait for |
| R5 | Numerics | "Attention kernels match MLX's choice except in the prefix" was false for the action expert | medium | Corrected |
| R6 | Speed | One command buffer per chunk was stated; there are two | medium | Corrected |
| R7 | per-change table | The MLP tile row named only the launch grouping; the option also changed the down projection's tile | medium | Both named |
| R8 | indirect command buffers | Engine time beyond GPU time is not all the host time, because encoding overlaps the GPU | medium | Only the measured difference is given, with no conclusion drawn from it |
| R9 | memory, GELU table | The GELU table is created while the first chunk is recorded, not at load | low | Corrected |
| R10 | tile groups | Groups divide the prefix evenly only at two cameras | low | Stated |
| R11 | description | Did not say that some kept changes are not resolved alone, nor that the Neural Engine and CPU ideas were timed separately | low | Added |
| R12 | per-change table | Settings not given, and each change has one recorded setting | low | Settings added and the limit stated |
| R13 | `bench/ane_vision.py` | No digest of the export, its checkpoint check did not run, and Core ML could also use the CPU | low | The script now checks the export against the checkpoint and records its digest and compute units; recorded again |
| R14 | Neural Engine records | Ran with MLX 0.32.4 | low | Recorded again with 0.32.5 |
| R15 | `prefill.py`, `expert.py`, tests | Stale docstrings | low | Updated |
| R16 | `gemm.metal` | The comment on split-K order fails above 1023 prefix tokens | low | Qualified |
| R17 | results/README.md | The first closed-loop record's `libero_commit` holds the openpi commit | low | Stated |
| R18 | commits | Three work-in-progress commits enter the history | low | Kept, because records name later commits of the branch; merged with a merge commit |

## Second pass, on the fixes

The reviewer confirmed the resolutions above and the new official profiles, and reported five low-severity points.

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| S1 | `bench/ane_vision.py`, its records | Memory figures now include the MLX model loaded for the export check, but the source text did not say so | low | Stated in the script and results/README.md |
| S2 | indirect command buffers | The conclusion drawn from the time difference was still unsupported | low | Removed |
| S3 | time per stage | The cache explanation was given as fact without a measurement | low | Marked as probable |
| S4 | R9 in this file | Overstated which buffers are created late | low | Corrected |
| S5 | expert attention test | Docstring named an fp32 reference; the test uses float64 | low | Corrected |
