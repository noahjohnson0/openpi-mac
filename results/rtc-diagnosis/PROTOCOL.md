# RTC on LIBERO: confirmation protocol

Committed before any confirmation episode ran. Real-Time Chunking (RTC) is Physical Intelligence's method
(arXiv:2506.07339); this measures our implementation of it.

## Question

In `results/rtc-current`, RTC and naive asynchronous switching succeed equally often on LIBERO, and both fail at
delays of 6 and 8 steps. Is that the method, the schedule, the action horizon or the sample size?

## Screening (exploratory)

`rtc_eval.py sweep`, libero_10, initial states 0-4 of each task, 50 episodes per run. All screening runs are
packed in `sweep_screen.jsonl`, including those with no difference. When this file was written the horizon-50
runs at delays 5, 10 and 20 had finished, and the horizon-10, guidance-clip, flow-step and action-noise runs had not.
They chose the conditions below and are not evidence for the confirmation.

## Confirmation

- Initial states 10-29 of each task: 200 episodes per run, none of them used in screening.
- Checkpoint and settings as in screening: bf16, 10 flow steps, guidance clip 5 (the paper's value), client seed 7,
  server seed 0. Execution horizon `s = max(d, 1)`, as in the paper's delay sweep, unless stated.
- 200 paired episodes resolve a 10-point difference at 80 % power for success rates from 80 to 95 %
  (two-sided 5 %, 196 unpaired episodes per arm at 80 against 90 %).

**Primary test.** Horizon 50, libero_10, delay 10, s = 10: RTC against naive, exact McNemar test on the 200 pairs,
two-sided 5 %.

**Secondary rows**, reported whatever they show, with unadjusted intervals:

| Horizon | Suite | Strategies | Delay | s |
| ---: | --- | --- | ---: | ---: |
| 50 | libero_10 | synchronous (simulation paused) | 0 | 10 |
| 50 | libero_10 | naive, RTC | 10 | 25 |
| 50 | libero_10 | naive, RTC | 20 | 20 |
| 50 | libero_10 | naive, RTC | 5 | 5 |
| 50 | libero_spatial, libero_object, libero_goal | naive, RTC | 10 | 10 |
| 50 | libero_10 | stop and wait | 10 | 25 |
| 10 | libero_10 | naive, RTC | 5 | 5 |

Motion is compared on the same pairs: the command change at chunk handoffs, and end-effector acceleration and
jerk, with a paired bootstrap interval. No run is dropped or repeated because of its result. A run that crashes is
repeated whole.
