# Review: current RTC LIBERO measurements (2026-12-14)

Change under review: the records under `results/rtc-current/`, the RTC results in docs/REALTIME.md,
README.md and results/README.md, and the evaluation, packing and report scripts behind them.

An independent reviewer read the diff and the committed records only and recomputed the numbers. All
fixed-delay and measured-delay rows, the latency medians and the parity step counts matched their
records, and no unequal comparison was found. The findings and their resolutions follow.

| # | Finding | Resolution |
|---|---|---|
| 1 | One earlier `libero_10` RTC measured-delay attempt held 38 control steps after a slow early guided reply; the text did not say so. | Stated in docs/REALTIME.md with its record reference. No cause is claimed. |
| 2 | The rule for choosing the reported attempt was under-described: some earlier attempts were also official. | The text now says why official runs were repeated and that every earlier attempt is kept, official or not. A test checks the agreement it states. |
| 3 | Reproduction text for the historical campaigns read as if it described the current run. | Labelled historical; the introduction points to the current measurements. |
| 4 | `rtc_report.py --current` on an output tree ignored repeated attempts. | `--current` now accepts only packed `--records`. |
| 5 | The measured-delay table did not show which delays occurred. | The usual delay of each strategy is stated and tested. |
| 6 | The rows carried names of other processes on the machine. | Removed by the packer; no published commit holds them, and a test rejects them. |
| 7 | The claims check requires this file, and the records name branch commits. | This file; merged with a merge commit. |
| 8 | Three rows of each suite apply identical actions. | Stated as one set of rollouts and tested. |
| 9 | The definition of an official run was incomplete. | Lists the tree, power, GPU and CPU conditions and when they are sampled. |
| 10 | A repeated timing phase was not covered, and the example pack command overwrote the committed records. | Both documented; the example packs into `.scratch/`. |
| 11 | The records give the chip, cores and memory, not the enclosure name "Mac Studio". | Kept: it is the name used for this machine throughout the repository. Every measurement is tied to the recorded chip. |
| 12 | Second pass: the timing record carried no peak or active memory, which AGENTS.md now requires of latency records. | The timing phase records both, with the weight bytes and process footprint, and was rerun at `ef086e4`. The published medians are from that run; the earlier sample without memory is replaced. A test requires the fields. |
| 13 | Second pass: the text mentions process names that the published rows do not carry. | The text says they are not published. |
