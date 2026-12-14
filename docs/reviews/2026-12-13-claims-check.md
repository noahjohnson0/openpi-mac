# Review: claims check and record annotations (2026-12-13)

Change under review: `scripts/check_claims.py`, its tests, `scripts/install_hooks.sh`, the
`claims` CI job, and the annotation of README.md and docs/ against `results/`. After this
change the check reads 406 claims and reports no problems.

An independent reviewer read the diff and the records only, recomputed the annotated
numbers, and tried to publish wrong or unequal numbers past the check. Its findings and
their resolutions follow. A second round of fixes to the check came from the same review;
every bypass listed under "K" has a test in `tests/test_check_claims.py`.

## Claims cut or corrected

| id | where | change |
|---|---|---|
| X1 | README.md | Revision `d40bcbb` (not in history) replaced by `11eb1d3`, the commit in `results/libero.jsonl`. |
| X2 | README.md | "Benchmarked against official openpi on NVIDIA GPUs" cut. |
| X3 | README.md | The aim no longer reads as achieved: no real robot has run the policy; the PyTorch MPS path has no current measurements. |
| X4 | README.md | INT8 headline now gives both runs of the same configuration (460 and 473 of 500, 933 of 1,000 pooled) instead of the better run alone. |
| X5 | README.md | Added: the current fp32-GELU default has no LIBERO run. |
| X6 | README.md, PERF.md | Overlap-based "qualifies" claims and the fast preset's −1.8 pp claim cut; selection rollouts are labelled as used for selection. |
| X7 | PERF.md | RTX 4090 section cut: table, host details, hourly price and commands (different text positions, call counts and checkpoints). |
| X8 | PERF.md | "0.0002 per group" cut; cosine 0.999803 corrected to 0.999802. |
| X9 | PERF.md | "1.01% across both sets" split into 1.01% (held-out) and 0.79% (reserved), per record. |
| X10 | PERF.md | FlashRT INT8 "lowest median", the 0.33 and 1.73 ms margins and "disjoint ranges" cut; INT8 rows removed from the matched sweep, which now varies only the backend. |
| X11 | PERF.md | "28 contended attempts" cut. |
| X12 | PERF.md | Historical BF16 456/500 removed from the INT8 acceptance paragraph (different flags, bucket, parallelism and revision). |
| X13 | PERF.md | INT8 gain restated against the BF16 split-KV row of the same sweep: 15.5%, not 16.1% (which also counted the change of expert attention). |
| X14 | PERF.md | Selection table: the control rows are named as earlier runs at `31e5462` and `08edb4c`, not reruns; the 460/500 control row added. |
| X15 | PERF.md | Moka-pot per-task sentence cut (the 10-step run scored 24/50 at `31e5462`, below every candidate). |
| X16 | PERF.md | Fidelity columns relabelled "vs MLX BF16"; the stated reason for leaving out INT8 FlashRT timings corrected (different layer sets). |
| X17 | PERF.md, README.md | Row `@9` replaced by a filter on the recorded arguments. |
| X18 | TRAINING.md | CUDA 4090 section and "The limit is 10%" cut; CPU-load sentence reworded without comparison words. |
| X19 | REALTIME.md | Campaign provenance table and "20 Hz / 50 ms" cut; reproduction text names the archive tag. |
| X20 | ANE.md | LayerNorm constants cut; "no ANE timing records yet" kept. |
| X21 | results/README.md | 4090 records described as raw data with no published comparison. |

## Reviewer findings

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| C1 | README.md INT8 | Best of two same-configuration runs led the headline | medium | fixed, X4 |
| C2 | PERF.md moka-pot | Per-task gap is within run-to-run spread | medium-high | cut, X15 |
| C3 | PERF.md selection | Control was not rerun with the candidates; lower control left out | medium | fixed, X14 |
| C4 | PERF.md acceptance | INT8 set beside BF16 run with different settings and revision | medium | cut, X12 |
| C5 | PERF.md:126 | 16.1% included the expert-attention change | low-medium | fixed, X13 |
| C6 | README.md | Headline measured on an older revision and the old default | low | fixed, X5 |
| C7 | README.md, PERF.md | Row picked by position | low | fixed, X17 |
| C8 | PERF.md fidelity | "vs BF16" means MLX BF16 | low | fixed, X16 |
| C9 | PERF.md:294 | Wrong reason for leaving out INT8 timings | low | fixed, X16 |
| C10 | TRAINING.md | Timings come from contended runs | low | kept; the text says the harness flagged both |
| C11 | REALTIME.md | Provenance table cut because archive commits are off `main` | low-medium | kept cut; the check only accepts ancestors; text points at the archive tag |
| C12 | TRAINING.md | CUDA section cut although it made no comparison | low | kept cut; not needed for the Mac results |
| C13 | ANE.md, REALTIME.md, PERF.md | Non-measurements cut | low | kept cut; `<!--spec:FILE-->` now exists for settings |
| K1, K2 | check | Constant or free-arithmetic expressions | high | fixed: an expression must read a field; literals only as powers of ten |
| K3 | check | `<!--claims:end-->` anywhere stopped the check | high | fixed: only in configured files, on its own line (none here) |
| K4, K5 | check | Code spans unchecked; a code span could open a hidden comment | medium | fixed: comments and markers are read outside code spans; a code span holding only a number is checked |
| K6, K7 | check | Word units, glued units, `&nbsp;`, more comparison words | medium | fixed |
| K8 | check | `<!--spec-->` and spec phrases accept measured values | medium | partly: `<!--spec:FILE-->` added; `spec_phrases` still match anywhere in a file |
| K9 | check | Decimals after version words skipped | medium | fixed: only versions with at most two decimals are skipped |
| K10 | check | min/max headlines, `@index` | medium-high | fixed for min/max (needs min/max wording); `label=official` is not enforced |
| K11 | check | Units never compared | medium | fixed for fields named `*_ms`, `*_s`, `*_us`, `*_hz`, `*_pct` |
| K12 | check | cmp marker not tied to the numbers | high | fixed: each side must supply a number in the paragraph; equal sides fail |
| K13 | check | Implicit comparisons across paragraphs or tables | high | fixed: numbers from different machines or implementations under one heading need a cmp |
| K14 | check | Lines next to a table skipped | high | fixed: they are checked as prose |
| K15 | check | Direction words not checked | medium | open: the sign of a change is checked, the word next to it is not |
| K16 | check | Aggregates could pool configurations | medium | fixed: rows read by one field must agree on implementation and option keys (count() may pool) |
| K17 | check | String dirty flag, any ancestor commit | high | partly: string flags count; record age is not checked |
| K18 | review gate, CI | Empty review file; PR's own checker | high | fixed: review needs a findings table; CI also runs the base branch's checker; the hook runs the pushed revision's checker |
| K19 | check | Prose hashes need not match the cited record | medium | open |
| K20 | check | Several option keys may vary at once; revision is not a cmp key | medium | open; X13 and X14 fix the two instances |
| K21 | scope | results/README.md and AGENTS.md not checked for numbers | low | open; results/README.md maps old commits by design |
| K22 | design | Caveat ban with implicit comparisons | medium | addressed by K13 |

## Not resolved

- The fidelity record `flashrt_int8_matched.jsonl` stores calibration seeds on MLX rows too,
  so the cmp rule alone would not catch a calibration difference.
- `protocol.inference_argv[21]` in PERF.md reads an argument by position in a named row.
- Freshness: a claim may cite any ancestor commit; the text states the revision instead.
- Not covered by this change: recording the full command line in every record, stale
  branches, and the fork relationship with upstream.
