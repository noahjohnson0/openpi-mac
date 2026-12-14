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
  without them, except for a frozen count of older records, and accepts early CUDA records that carry only
  JAX's allocator peak). MLX and Metal engine harness records add the process's physical footprint and
  weight bytes.
- **Measure the shipped path.** A published number must come from code a user can run: the server and
  `bench/` options that produce it are documented next to it.
- **Same-machine, like-for-like comparisons.** Comparisons with other implementations use the same machine,
  weights, inputs and timing boundary; a cross-machine reference (another GPU) must still match inputs, settings, work and timing boundary, and is labelled cross-machine.
- **Accuracy travels with speed.** Every faster configuration reports its action error against an fp32
  reference, and a configuration that changes numerics (quantization, fewer steps, approximations) is not
  counted until it passes a closed-loop LIBERO check with episode counts and Wilson intervals.
- **Scientific method, no shortcuts.** State the hypothesis, keep negative results (docs/PERF.md lists the
  experiments that lost), never tune on evaluation episodes, never report a number that was not measured.

## Before a claim goes public

Written rules alone have not been enough: a table that compared two GPUs at different timing
boundaries and on different amounts of work was published with a sentence admitting it. So:

- **An unequal comparison is not published, with or without a caveat.** A ratio, "x faster",
  or a table beside another GPU, backend or implementation needs both sides run by our own
  harness at the same timing boundary, on the same inputs and initial state, with the same
  settings and the same amount of work (or the work reported per unit, such as per solver
  iteration or per flow step). A caveat sentence does not repair an unequal comparison;
  leave the comparison out until it can be measured properly.
- **The author does not sign off alone.** Any change to a public claim (README, docs, a
  results table) gets an independent skeptical review before it reaches main: a fresh agent
  that did not do the work is given only the diff and the committed records, and is asked to
  find every claim an expert reader would reject (unequal comparisons, missing records,
  cherry-picked runs, numbers from a path users cannot run, wording stronger than the
  evidence). Its findings and how each was resolved are committed under
  `docs/reviews/<date>-<topic>.md`. No review file, no merge.
- **When in doubt, cut.** A missing number costs nothing; a wrong one costs the repository's
  credibility.

### What went wrong once (do not repeat)

In December 2026 the README published latency medians and a FlashRT comparison whose raw records were never
committed (they stayed in a gitignored scratch directory), cited commits from a branch that no longer exists,
put numbers from different machines and input shapes side by side, and quoted 79 ms for an inference path the
policy server could not run (it served the 85 ms path). Two reviews caught it. Commit the records, check the
commits resolve, and measure what the server actually runs before a number goes into the README.

## Claims check

`scripts/check_claims.py` is a lint for the rules above on README.md and docs/. It fails
when a measurement has no `<!--rec:...-->` reference to the record field it came from or
does not equal it at the printed precision; when a record is uncommitted, names a commit
outside this repository's history or a dirty tree; when the statistic or unit in the text
differs from the one computed; when numbers from different machines or implementations
share a section without a `<!--cmp:...-->` marker whose records agree on boundary, inputs
and work; when a caveat phrase sits next to a comparison; when wording points at evidence
outside the repository; and, with `--base`, when a change to the docs has no review table
under `docs/reviews/`. The script's docstring gives the marker syntax.

It cannot tell whether a record is honest, whether the rows chosen are the fair ones, or
whether a qualitative sentence is true, so an independent review is still required. CI
runs it on every pull request with the base branch's copy as well as the pull request's
(`claims` job in `.github/workflows/ci.yml`), so a change to the check itself lands before
the docs that use it. Install the pre-push hook once per clone with
`bash scripts/install_hooks.sh`; `git push --no-verify` skips it. Run
`python3 scripts/check_claims.py --base origin/main --rev HEAD` before opening a pull request.
