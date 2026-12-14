# Review: standalone Metal engine (2026-12-14)

Change under review: `native/metal_engine`, `src/openpi_mac/metal_engine`, the `--engine metal` paths, their
tests, `docs/METAL_ENGINE.md`, `results/metal_engine_*.jsonl` and the pull request description.

An independent reviewer was given the diff, the description and the committed records, and also read the
tracked sources, tests and docs and ran the claims check. It ran no GPU or Metal tests. It reproduced the
latency table and the LIBERO score from the records, checked that the recorded commits are ancestors of the
branch with clean trees, and reported the findings below.

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| F1 | engine page, description | The INT8-prefix MLX arm in the timing record has a lower median than the engine and was not shown | high | The page now says the rounds timed it, that it is not compared because both implementation and arithmetic differ (AGENTS.md), and to use that path when latency matters more than staying in BF16 |
| F2 | device memory comparison | The two sides counted different allocations: the engine leaves the token embedding table in host memory, and MLX's figure includes its buffer cache | high | Comparison cut. Device memory is given for the engine only, with the embedding table noted as outside it. Process footprint, one definition on both sides and higher for the engine, stays |
| F3 | Speed, description | "Records into one command buffer, replayed" is false: a new command buffer is encoded per chunk | high | Reworded |
| F4 | tests | The thin GEMM layout the expert runs (16 rows, one-row-block tile) was not tested | high | Thin GEMM, QKV+RoPE+cache and GELU tests now also run that layout |
| F5 | tests, Numerics | Patch embedding, head unpadding, projector bias and three tuned tiles had no test; "compares each kernel" and "the denoise loop matches" overstated | high | Tests added for all of them; the page names what is compared and says no test compares a whole chunk with MLX |
| F6 | intro, Numerics | Above horizon 16 MLX falls back to packed attention, the engine keeps split-KV | high | Stated on the page, with no parity or record claimed for it; routing claim narrowed to the GEMMs and to horizon 10 attention |
| F7 | LIBERO and accuracy records | Serialized settings show parser defaults (fp32 SigLIP GELU) the engine does not compute | high | results/README.md lists them. The argument parser now sets expert attention, GELU precision and token bucket for the engine (evaluation mode, ANE model path and smooth alpha still serialize as defaults). Action error was re-recorded with this; the LIBERO record is left as measured |
| F8 | engine page | Several options were accepted and ignored | medium | `--hadamard-down`, `--fuse`, `--kn`, ANE options and other expert attention layouts are rejected; the options with no effect are listed |
| F9 | engine.py | LeRobot preprocessing scales embeddings differently in MLX | medium | The engine refuses it |
| F10 | build commands | The locked MLX is older than the recorded one | medium | Install step added |
| F11 | `bench/metal_engine.sh` | Prerequisites not stated | medium | Listed |
| F12 | closed loop | No command; "seed 0" was only the server seed | medium | Command added; both seeds and the replanning interval stated |
| F13 | bit-exact exceptions | "One ulp" is not what the tests assert | medium | Reworded to the tests' tolerances |
| F14 | AGENTS.md | Memory sentence overstated what tests and the harness require | medium | Corrected |
| F15 | ops.py comment | Cited timings that are not published | low | Removed |
| F16 | server metadata | Advertised RTC with the Metal engine | low | Reports `rtc: false` |
| F17 | Action error | Did not say the inputs are synthetic | low | Stated |
| F18 | Speed, prefill.py | Prefix RoPE is not fused; comment on query blocks wrong | low | Corrected |
| F19 | build.sh comment | Claimed an exhaustive check that is not in the repository | low | Removed |
| F20 | description | Cited this file before it existed; test count has no record | low | File added; the count is a test result, not a published measurement |

## Second pass, on the fixes

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| N1 | description | Still said one command buffer is recorded and replayed (F3) | high | Reworded |
| N2 | review table | F7 resolution overstated what the parser serializes | medium | Token bucket now serialized as none; resolution reworded |
| N3 | Action error | Rows were selected by argument position, which the F7 fix shifts | medium | Accuracy records now name the engine and prefill quantization; re-recorded (same errors) and selected by those fields |
| N4 | description | Did not say which path to use when latency matters (F1) | medium | Added |
| N5 | LIBERO command | Appended to the committed record | low | Writes under `.scratch/` |
| N6 | engine page | Incomplete list of accepted options with no effect | low | Completed |
| N7, N8 | results/README.md | LIBERO row left out defaults and the client seed | low | Added |
| N9 | tests | Stale comment about one-ulp differences | low | Corrected |
| N10 | this file | Overstated how restricted the reviewer's reading was | low | Corrected |

The kernels and stages are unchanged by these fixes, so the committed timing records still describe them.
