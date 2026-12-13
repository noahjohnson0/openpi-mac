# Rules for contributors and coding agents

## Measurements: full control, full record, provable

Every number in README.md, docs/ and results/ (latency, LIBERO success, action error, memory, training speed)
has to be reproducible by someone else from what is committed.

- **Control the environment.** Know the machine (chip, GPU cores, memory), OS, power state, MLX/PyTorch and
  package versions, checkpoint, and repository commit of every run. Benchmarks run on an idle machine; the
  harness labels a run "official" only when it verified that. Change one variable at a time and interleave A/B
  variants within the same rounds.
- **Record every variable with the result.** Raw records go under `results/` (JSONL written by the harness) and
  are committed with the claim that uses them. A record names its commit (which must exist in this repository's
  history), the machine, the input shape (cameras, horizon, prompt tokens), precision, flow steps, timing
  boundary and seeds. Numbers that live only in a gitignored scratch directory do not count. The outcomes a
  record must carry are latency, action error and memory: every latency record holds the timed process's
  peak and active device memory (`peak_mem_gb`, `active_mem_gb`; `tests/test_measurements.py` fails
  without them), and harness records add its physical footprint and weight versus working bytes.
- **Measure the shipped path.** A published number must come from code a user can run: the server and
  `bench/` options that produce it are documented next to it.
- **Same-machine, like-for-like comparisons.** Comparisons with other implementations use the same machine,
  weights, inputs and timing boundary; anything else is labelled as a cross-machine or cross-shape reference.
- **Accuracy travels with speed.** Every faster configuration reports its action error against an fp32
  reference, and a configuration that changes numerics (quantization, fewer steps, approximations) is not
  counted until it passes a closed-loop LIBERO check with episode counts and Wilson intervals.
- **Scientific method, no shortcuts.** State the hypothesis, keep negative results (docs/PERF.md lists the
  experiments that lost), never tune on evaluation episodes, never report a number that was not measured.

### What went wrong once (do not repeat)

In December 2026 the README published latency medians and a FlashRT comparison whose raw records were never
committed (they stayed in a gitignored scratch directory), cited commits from a branch that no longer exists,
put numbers from different machines and input shapes side by side, and quoted 79 ms for an inference path the
policy server could not run (it served the 85 ms path). Two reviews caught it. Commit the records, check the
commits resolve, and measure what the server actually runs before a number goes into the README.
