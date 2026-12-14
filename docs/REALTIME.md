# Real-Time Chunking support

The standard LIBERO client pauses simulation while π0.5 generates a chunk, then executes five actions.
A real-time controller has a fixed control period and must keep applying actions during inference.
[Real-Time Chunking (RTC)](https://arxiv.org/html/2506.07339v2), published by Physical Intelligence
(Black, Galliker and Levine), uses the existing policy to generate a new chunk conditioned on actions
that are already committed or likely to be executed. This repository implements it for the MLX π0.5 policy.

The shipped client supports synchronous, fixed-delay, measured-delay and paper-aligned schedules. [Current LIBERO measurements](#current-measurements) are below; the historical campaigns used earlier implementations. Functional checks cover the WebSocket and policy paths. [Client](../scripts/libero_realtime.py) · [Recorded checks](../results/rtc_validation.jsonl)

## Evaluation protocol

Use identical LIBERO task and initial-state order, environment seed and server noise seed within each comparison. Synchronous inference pauses simulation. The asynchronous client executes the old plan while waiting, holds when it runs out of actions and counts stale replies. In fixed-delay mode the delay is specified in simulation steps. In measured mode it is calculated from the actual WebSocket round trip on the evaluation machine. The driver records success counts, applied-action digests, timing boundaries and simulator errors. [Evaluation driver](../bench/rtc_eval.py) · [Historical protocol](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/REALTIME.md#preregistered-protocol)

## Implementation

`scripts/libero_realtime.py` reuses upstream environment construction and quaternion
conversion. It runs model requests on a single worker and keeps simulation on the main thread.
The clock is measured in LIBERO control steps. In measured mode, wall-clock deadlines determine
which actions execute during the RPC, with catch-up if rendering overruns a deadline. Between RPCs
the simulator can run as fast as rendering allows. Startup prefill and warm-up are part of RPC
latency, including the bootstrap sample used to seed the delay forecast.

The RTC derivation below uses the [paper's equations and Algorithm 1](https://arxiv.org/html/2506.07339v2#S3).
The [official Kinetix implementation](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py)
uses time $\tau=0$ at noise and $\tau=1$ at the action endpoint. Openpi runs time
$t=1-\tau$ in the opposite direction. In openpi's coordinates the endpoint approximation from
Eq. (3) is $\hat{x}_0=x_t-t\,v(x_t,t)$. With $Y$ the previous chunk's aligned suffix and
$W$ the Eq. (5) mask, the correction in Eq. (2) is
$J_{\hat{x}_0}^{\mathsf T}[W\odot(Y-\hat{x}_0)]$. The Euler step in Eq. (1) subtracts
$[v-\lambda(t)\,J_{\hat{x}_0}^{\mathsf T}[W\odot(Y-\hat{x}_0)]]/n$, where
$\lambda(t)=\min(\beta,(t^2+(1-t)^2)/(t(1-t)))$ follows Eqs. (2) and (4), with
$\lambda(1)=\beta$. We set $\beta=5$ and use the ten LIBERO flow steps in every condition.

If $L$ previous actions remain when inference starts, Eq. (5) assigns 1 to the first
$\min(d,L)$ rows. The remaining overlapping row $i$ gets
$c_i(\exp(c_i)-1)/(e-1)$ with $c_i=(L-i)/(L-\min(d,L)+1)$, and later rows get 0.
An RTC request at $d=0$ still uses soft guidance when there is overlap. The VJP is evaluated
as the derivative of the negative masked squared endpoint error, using the expert velocity
as an auxiliary output of the same forward pass. The prefilled prefix KV tensors and time
modulations are fixed in the VJP. The sampler copies the committed rows into the returned chunk
after denoising to make those values exact. They are skipped by the controller at the handoff
when the forecast equals the measured delay. An empty overlap or zero guidance bypasses the VJP.
After a stale reply, the next request has an empty overlap and samples a plain chunk. This gives
RTC a way to recover usable actions if the plain sampler fits within the prediction horizon.

The backward pass of a linear layer multiplies the cotangent by the weight where the forward pass multiplies
by its transpose. MLX runs the first product more slowly for the expert's short sequences, so the guided
sampler keeps both layouts of the expert's float projections and uses the same kind of product in both
directions. The second layout is built by the first guided request. `PolicyConfig(guided_transposes=False)`
differentiates the unguided expert with MLX's autodiff and needs no extra memory. Both are timed
[below](#guidance-cost).

The server advertises `rtc: true` in its openpi WebSocket metadata. On the first call send the
usual observation. On a subsequent call the optional `rtc` mapping takes `previous_actions`
(a two-dimensional suffix of the previous reply, starting at the current observation),
`delay` (a nonnegative integer forecast) and `guidance_weight` (optional, defaults to 5).
Send actions in robot units, using the same dimensions as the `actions` reply. Serving normalizes
the target and guides only supplied dimensions. Stateless requests without the mapping use
the plain sampler.

### Shared serving options and towel folding

The server keeps its selected vision and prefix path for each request, including the
shared tuned preset and supported Metal INT8 Gemma prefill. RTC evaluates that
prefix once and differentiates the action expert with the cache fixed. Guided
requests use the differentiable expert residual and normalization operations.
The configured projection and attention layouts still apply.

The `towel_fold` preset accepts three 224×224 RGB cameras in keys `high`,
`left_wrist`, and `right_wrist` and a `state` vector ordered as
`[qA(6), gapA, qB(6), gapB]`. The default task is `fold the towel in four`.
The server returns an action chunk of 20 absolute targets in the same order,
at 10 Hz<!--rec:results/rtc_validation.jsonl@0:server_metadata.control_hz-->. The model learns joint deltas and absolute gripper gaps. For RTC,
send the remaining **absolute** targets from the previous response. The server
subtracts the current measured joint positions before normalizing them for
guidance, adds the positions back after sampling, and copies the committed rows
back in the original wire units. Supply the normalization statistics exported by
training.

```bash
uv run python -m openpi_mac.serving.server --config towel_fold \
  --checkpoint "$MERGED_CHECKPOINT" --norm-stats "$TOWEL_NORM_STATS" --tuned
```

For a separate trainer export, pass the base checkpoint and
`--adapter "$ADAPTER"`. A directory points to its `adapter.safetensors`.
The server also looks beside the adapter for normalization statistics unless
`--norm-stats` is supplied. The server reads the `openpi_mac.lora.v1` metadata,
checks the trained horizon and state-token mode, and merges per-head factors
and any accompanying trainable tensors before fusion, packing and quantization.
On supported Metal tensor hardware, add `--prefill-quant metal-int8` and use a
calibration file recorded for the merged checkpoint if supplying
`--prefill-calibration`.

### Reference implementations

The MIT-licensed Physical Intelligence Kinetix code and the MLX sampler use the same
exponential transform of the interior linear ramp, clip the frozen prefix to the available
overlap, and give later rows zero weight. The Kinetix evaluator uses `end = H - K`,
`start = d`, clipping at $\beta=5$, and five flow steps. Its correction adds the full
endpoint VJP in time $\tau$. MLX subtracts that correction in openpi time $t=1-\tau$
and uses ten flow steps for LIBERO. The MLX return path additionally copies the committed
rows exactly. [A test](../tests/test_rtc.py) runs the published Kinetix sampler's saved outputs, made by
[this script](../scripts/dump_rtc_reference.py), against the MLX denoising loop on the same velocity field, noise and
prefix, for horizons 10 and 50 and several delays, execution horizons, step counts and clips.
[Kinetix sampler](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py),
[Kinetix evaluation defaults](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/eval_flow.py),
[Kinetix license](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/LICENSE)

LeRobot implements the same time reversal, clipped factor, and exponential mask. Its
documentation recommends $\beta=10$ for a ten-step sampler and exposes the mask cutoff as
`execution_horizon`. The inspected guided implementation detaches the actions and
enables their gradient after the velocity forward pass. Its endpoint correction
therefore omits the velocity derivative through those actions. MLX retains that derivative,
as in the Kinetix implementation. FutureRTC's released LIBERO branch evaluates its adapter
and leaves RTC disabled, so the published RTC row's specific guidance settings are unknown.
[LeRobot docs](https://huggingface.co/docs/lerobot/en/rtc),
[LeRobot guided sampler](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/policies/rtc/modeling_rtc.py),
[FutureRTC runtime](https://github.com/JianghaiSCU/FutureRTC/blob/57310be57b13cb2284d25c9ab7f636e9cf77fa90/common/runtime.py)

### Execution horizon

As in Algorithm 1, the client starts a request once it has executed $s=\max(d,s_{min})$ actions of a chunk, with
$s_{min}$ set by `--replan-steps`. The chunk must also last until the reply arrives, so $d\le s\le H-d$. The client
lowers $s$ to $H-d$ when that interval is not empty. When $d>H/2$ it is empty: every cycle of $d$ control steps
has at least $2d-H$ steps with no action to execute, whatever the schedule and whatever the sampler.

The `stop` strategy is the paper's synchronous baseline. The robot holds its position for the delay while each chunk is
computed. The `sync` strategy pauses the simulation instead, which no real robot can do.

Each episode records the change in commanded end-effector motion at chunk handoffs (`boundary`) and between other
consecutive actions (`inside`), and the acceleration and jerk of the simulated end effector.

### Paper-aligned scheduling

The client launches at $K-d$ for the first handoff and again at $mK-d$ for each
later handoff. It swaps at $mK$, then executes the next $K$ actions starting at
index $d$. There are no holds when $d\le K$ and $K+d\le H$. The FutureRTC adapter's
published scheduler uses the same handoff times and predicts a fresh chunk for execution
at index zero. Our client runs the stale-observation RTC baseline timeline.
[FutureRTC paper](https://arxiv.org/html/2607.24008v1),
[released handoff schedule](https://github.com/JianghaiSCU/FutureRTC/blob/57310be57b13cb2284d25c9ab7f636e9cf77fa90/eval/schedule.py)

| Client protocol | Prediction horizon | Execution stride | Delay steps | Policy profile |
| --- | ---: | ---: | --- | --- |
| `futurertc` | 50 | 25 | 5, 10, 15, 20 | LeRobot π0.5 LIBERO |
| `eapn-low` | 10 (assumed) | 5 | 1, 2, 3, 4 | OpenPI π0.5 LIBERO |
| `eapn-high` | 50 (assumed) | 25 | 5, 10, 15 | LeRobot π0.5 LIBERO |

The LeRobot profile reads state normalization and action unnormalization statistics
from the pinned checkpoint's processors. It uses state tokens and the checkpoint's
float bilinear image resize and mean/std action units. The original Mac profile
still uses the OpenPI checkpoint and its own preprocessing.
[LeRobot checkpoint config](https://huggingface.co/lerobot/pi05_libero_finetuned_v044/blob/7152f13e34c6c115d808aea0e5d08aca74eac14b/config.json)

## Results

### Current measurements

The policy is `pi05_libero` converted to bf16, with bf16 SigLIP GELU, two camera views, horizon 10 and
ten flow steps, on a 40-GPU-core M5 Max Mac Studio with 128 GiB of memory.

#### Policy latency

Plain and RTC-guided sampling were timed in alternating pairs on one fixed input and noise: 30 timed
pairs after 5 warmup pairs, with forecast delay 2, overlap 5 and guidance weight 5. The RTC sampler
also differentiates the action expert at each flow step. The boundary is `ServedPolicy.infer`, through
action materialization.

<!--table results/rtc-current/realtime_inference.jsonl
-->
| Sampler | Prefill median (ms) | Denoise median (ms) | Inference median (ms) |
| --- | --- | --- | --- |
| Plain | 57.73<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.plain.prefill_ms)--> | 27.03<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.plain.denoise_ms)--> | 85.16<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.plain.infer_ms)--> |
| RTC guided | 57.69<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.rtc.prefill_ms)--> | 82.74<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.rtc.denoise_ms)--> | 140.88<!--rec:results/rtc-current/realtime_inference.jsonl:median(calls.rtc.infer_ms)--> |

The timing process, which served both samplers, had a peak device memory of 7.46 GB<!--rec:results/rtc-current/realtime_inference.jsonl:peak_mem_gb--> and
6.95 GB<!--rec:results/rtc-current/realtime_inference.jsonl:active_mem_gb--> active after the timed calls, with 6.95 GB<!--rec:results/rtc-current/realtime_inference.jsonl:memory.weight_gb--> of model weights.

#### LIBERO rollouts

Each row is 20 episodes: 10 tasks of one suite with two trials each, in the same task and initial-state
order, with client seed 7 and server seed 0. The client replans every 5 simulator steps. Synchronous
rows pause simulation during inference. Naive rows run inference in the background and switch to each
reply without a prefix. RTC rows also send the committed prefix. Hold steps count control steps with no
buffered action left. Stale replies arrived after their whole chunk had elapsed.

In fixed-delay rows each reply takes effect after the stated number of simulator steps.

<!--table results/rtc-current/realtime_runs.jsonl{phase=fixed}
cols: - | - | - | sum(episodes.success),count(episodes.success) | wilson_lo(sum(episodes.success),count(episodes.success))*100,wilson_hi(sum(episodes.success),count(episodes.success))*100 | sum(episodes.hold_steps) | sum(episodes.stale_chunks)
-->
| Suite | Strategy | Delay steps | Successes | 95% Wilson (%) | Hold steps | Stale replies |
| --- | --- | --- | --- | --- | --- | --- |
| libero_10 | Synchronous | 0 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-sync-0}--> |
| libero_10 | Naive | 0 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-naive-0}--> |
| libero_10 | RTC | 0 | 19/20 | 76.39–99.11 | 0 | 0 <!--row:{run_id=libero_10-rtc-0}--> |
| libero_10 | Naive | 2 | 18/20 | 69.90–97.21 | 0 | 0 <!--row:{run_id=libero_10-naive-2}--> |
| libero_10 | RTC | 2 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-rtc-2}--> |
| libero_10 | Naive | 4 | 19/20 | 76.39–99.11 | 0 | 0 <!--row:{run_id=libero_10-naive-4}--> |
| libero_10 | RTC | 4 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-rtc-4}--> |
| libero_10 | Naive | 6 | 12/20 | 38.66–78.12 | 2636 | 0 <!--row:{run_id=libero_10-naive-6}--> |
| libero_10 | RTC | 6 | 11/20 | 34.21–74.18 | 2798 | 0 <!--row:{run_id=libero_10-rtc-6}--> |
| libero_10 | Naive | 8 | 0/20 | 0.00–16.11 | 7640 | 0 <!--row:{run_id=libero_10-naive-8}--> |
| libero_10 | RTC | 8 | 0/20 | 0.00–16.11 | 7640 | 0 <!--row:{run_id=libero_10-rtc-8}--> |
| libero_spatial | Synchronous | 0 | 18/20 | 69.90–97.21 | 0 | 0 <!--row:{run_id=libero_spatial-sync-0}--> |
| libero_spatial | Naive | 0 | 18/20 | 69.90–97.21 | 0 | 0 <!--row:{run_id=libero_spatial-naive-0}--> |
| libero_spatial | RTC | 0 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_spatial-rtc-0}--> |
| libero_spatial | Naive | 2 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_spatial-naive-2}--> |
| libero_spatial | RTC | 2 | 19/20 | 76.39–99.11 | 0 | 0 <!--row:{run_id=libero_spatial-rtc-2}--> |
| libero_spatial | Naive | 4 | 19/20 | 76.39–99.11 | 0 | 0 <!--row:{run_id=libero_spatial-naive-4}--> |
| libero_spatial | RTC | 4 | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_spatial-rtc-4}--> |
| libero_spatial | Naive | 6 | 13/20 | 43.29–81.88 | 1093 | 0 <!--row:{run_id=libero_spatial-naive-6}--> |
| libero_spatial | RTC | 6 | 12/20 | 38.66–78.12 | 1137 | 0 <!--row:{run_id=libero_spatial-rtc-6}--> |
| libero_spatial | Naive | 8 | 0/20 | 0.00–16.11 | 3160 | 0 <!--row:{run_id=libero_spatial-naive-8}--> |
| libero_spatial | RTC | 8 | 0/20 | 0.00–16.11 | 3160 | 0 <!--row:{run_id=libero_spatial-rtc-8}--> |

In measured-delay rows the delay is the number of whole 50 ms<!--spec:scripts/libero_realtime.py--> control periods that elapse before the reply arrives.
In these rows nearly every reply took 1 step for synchronous and naive and 2 for RTC.

<!--table results/rtc-current/realtime_runs.jsonl{phase=real}
cols: - | - | sum(episodes.success),count(episodes.success) | wilson_lo(sum(episodes.success),count(episodes.success))*100,wilson_hi(sum(episodes.success),count(episodes.success))*100 | sum(episodes.hold_steps) | sum(episodes.stale_chunks)
-->
| Suite | Strategy | Successes | 95% Wilson (%) | Hold steps | Stale replies |
| --- | --- | --- | --- | --- | --- |
| libero_10 | Synchronous | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-sync-wall}--> |
| libero_10 | Naive | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-naive-wall}--> |
| libero_10 | RTC | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_10-rtc-wall}--> |
| libero_spatial | Synchronous | 18/20 | 69.90–97.21 | 0 | 0 <!--row:{run_id=libero_spatial-sync-wall}--> |
| libero_spatial | Naive | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_spatial-naive-wall}--> |
| libero_spatial | RTC | 20/20 | 83.89–100.00 | 0 | 0 <!--row:{run_id=libero_spatial-rtc-wall}--> |

The 95% Wilson intervals of the naive and RTC rows overlap for every suite and delay, so these runs do not
order the two strategies by success. Above a delay of 5 steps the buffered actions run out before the
reply arrives and the client holds position. In each suite the synchronous fixed-delay, naive zero-delay
and synchronous measured-delay rows applied identical actions, so they are one set of rollouts.

#### Parity with the upstream client

In one task of each suite the upstream openpi client and this client in synchronous mode applied
identical action streams: 282<!--rec:results/rtc-current/realtime_runs.jsonl{run_id=libero_10-sync-0-parity}:parity.new_steps--> steps in `libero_10` and 88<!--rec:results/rtc-current/realtime_runs.jsonl{run_id=libero_spatial-sync-0-parity}:parity.new_steps--> steps in `libero_spatial`.

#### Records

A run is official when the source tree was clean, the Mac was on AC power with Low Power Mode off,
GPU use was at most 5%<!--spec:bench/harness.py--> before the run, and other processes used under
10%<!--spec:bench/harness.py--> CPU both before and after it. These are samples at the start and end of
a run. Each row above comes from the last attempt of its run, and every row is official. Runs that were
first recorded on a busy machine were repeated until official, then repeated again with a harness that
also notes which processes use the CPU (those names are not published). Parity was repeated whole until all its runs were official. All
earlier attempts are kept, official or not: each has the success count of the reported run, and each
fixed-delay and parity attempt has the same action digests. Measured-delay actions depend on wall-clock
timing. The first `libero_10` RTC measured-delay attempt, on a busy machine, held for
38<!--rec:results/rtc-current/realtime_runs_superseded.jsonl{run_id=libero_10-rtc-wall,attempt=real}:sum(episodes.hold_steps)-->
control steps after the second reply of its first episode took 41 control steps; no later attempt of
that run held. The runs were made at `92259a6`, `096b0c5` and `9449695`; the commits between them leave
`src/` and `scripts/libero_realtime.py` unchanged. The latency samples
were taken at `ef086e4`.
[Reported runs](../results/rtc-current/realtime_runs.jsonl) · [Earlier attempts](../results/rtc-current/realtime_runs_superseded.jsonl) ·
[Timing samples](../results/rtc-current/realtime_inference.jsonl) ·
[Environment](../results/rtc-current/realtime_environment.jsonl) ·
[Summary with latency and delay percentiles](../results/rtc-current/realtime_libero.csv)

### Historical records and provenance

The [rollout records](../results/rtc-historical/realtime_runs.jsonl) contain the original episode
rows, per-call round-trip latencies and delay steps, action digests, run commands,
exit statuses and wall times. Parity records include the upstream trace and terminal
log lines. The [paired timing records](../results/rtc-historical/realtime_inference.jsonl) contain
every timed sample in order within each policy variant, the alternating order,
fixture seed, prompt and timing boundary. The [environment records](../results/rtc-historical/realtime_environment.jsonl)
add GPU core counts, package inventories, and SHA-256 checksums for weights, normalization
stats and tokenizer.

Each archival run names its source revision, LIBERO submodule revision and contemporaneous
OS, Python and MLX versions. The record's `source_git_commit` identifies the
executing revision. Its `archive_git_commit` identifies the corresponding public
source snapshot under the archive tag. The snapshots preserve the historical
policy, client, fixtures and dependency pins. They omit unrelated files and
original commit metadata and use portable report machine labels. The archive
hashes reflect those changes. The commands below exercise the current port. The
committed records reproduce the historical tables directly.
[Archived source tag](https://github.com/noahjohnson0/openpi-mac/tree/archive/rtc-pre-standalone)
Historical command paths use a source-tree placeholder and machine IDs identify
the chip class. The hardware inventory, package inventory and asset
hashes were recovered from the benchmark machines after the runs. The original
campaign used the GPU lock. Its raw records lack contemporaneous power, thermal
and CPU/GPU idle snapshots. The archived runs are labelled `historical_unverified`.
OpenPI prompt-token counts are reconstructed from the pinned task descriptions
and tokenizer. For the LeRobot profile the records give the context limit and
bucket size, since the state-dependent per-call lengths were unlogged.
The current harness captures before/after system snapshots and records idle verification
status for new runs.

### Claim-to-record index

| Claim | Evidence |
| --- | --- |
| Current upstream parity | [Current rollouts](../results/rtc-current/realtime_runs.jsonl), `phase=parity` |
| Current policy latency | [Current timing samples](../results/rtc-current/realtime_inference.jsonl), `calls.plain` and `calls.rtc` |
| Current fixed-delay and measured-delay success, holds and stale replies | [Current rollouts](../results/rtc-current/realtime_runs.jsonl), `phase=fixed` and `phase=real` |
| Upstream parity and identical zero-delay action traces | [Raw rollouts](../results/rtc-historical/realtime_runs.jsonl), `phase=parity` and zero-delay `phase=fixed` |
| Policy-side overhead and prefill/denoise timings | [Paired timing samples](../results/rtc-historical/realtime_inference.jsonl), `calls.plain` and `calls.rtc` |
| Fixed-delay and measured-latency success, RTT, holds and stale replies | [Raw rollouts](../results/rtc-historical/realtime_runs.jsonl), `phase=fixed` and `phase=real`; [summary CSV](../results/rtc-historical/realtime_libero.csv) |
| FutureRTC and EAPN scheduling probes | [Raw rollouts](../results/rtc-historical/realtime_runs.jsonl), `phase=literature`; [summary CSV](../results/rtc-historical/realtime_literature.csv) |
| Towel schema, adapter merge and RTC wire path | [Serving tests](../tests/test_serving.py), [RTC tests](../tests/test_rtc.py), [functional verification](../results/rtc_validation.jsonl) |

### Standalone functional verification

The standalone checks used an M4 Pro and a generated adapter. They verified
the towel WebSocket shapes, finite actions and exact reproduction of committed
absolute targets with tuned BF16 and MLX affine expert INT8. Both configurations
were verified again through the trainer's shared `--adapter` server option. Separate tuned LIBERO
checks exercised split-KV RTC and checked synchronous action traces against the
pinned client. [Standalone functional records](../results/rtc_validation.jsonl),
[verification driver](../bench/rtc_verify.py)

On M5 Max, the calibrated native Metal INT8 test passed its projection and
BF16 agreement checks and exercised RTC through the quantized prefill. The
native WebSocket fixture also returned finite towel actions and preserved its
committed prefix exactly with the generated adapter. Both checks ran under
the GPU lock at `348248e`. [Native test report](../results/rtc_native_metal_test.xml),
[WebSocket action record and environment](../results/rtc_validation.jsonl)

### Historical timing and rollout evidence

The archive stores action digests. Readers can compare those digests and recompute the timing and rollout summaries. Recreating the actions themselves requires running the policy and simulator. Contemporary idle and power telemetry is missing, and the probes predate the standalone serving path. These RTC benchmarks predate hold-aware prefixes and the initial delay forecast of $H-s$. The new forecast can affect the first ten delay predictions in measured-latency runs, including at low latency. The current measurements are above. The literature probes use different checkpoints or evaluation protocols. [Rollout summary](../results/rtc-historical/realtime_libero.csv) · [Probe summary](../results/rtc-historical/realtime_literature.csv) · [Historical methods](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/REALTIME.md#results)

## Reproduction

The historical records name revisions that live under the `archive/rtc-pre-standalone`
tag, not on `main`. Fetch the tag to inspect them:

```bash
git fetch origin tag archive/rtc-pre-standalone
```

Regenerate the current summary CSV and timing summary from the committed records:

```bash
.venv/bin/python bench/rtc_report.py --current \
  --records results/rtc-current/realtime_runs.jsonl \
  --timing-records results/rtc-current/realtime_inference.jsonl \
  --out results/rtc-current/realtime_libero.csv
```

Regenerate both historical CSVs and print their paired timing summaries from the
committed evidence. These commands require no checkpoint, GPU or remote logs.

```bash
.venv/bin/python bench/rtc_report.py \
  --records results/rtc-historical/realtime_runs.jsonl \
  --timing-records results/rtc-historical/realtime_inference.jsonl \
  --out results/rtc-historical/realtime_libero.csv
.venv/bin/python bench/rtc_report.py --literature \
  --records results/rtc-historical/realtime_runs.jsonl \
  --out results/rtc-historical/realtime_literature.csv
```

Run from the checkout root. Build the environments once on each benchmark Mac.
Pass the same shared inference flags to `bench/rtc_eval.py` that you use on the
server, such as `--tuned` or `--prefill-quant metal-int8`. For the original
plain measurements, use `--siglip-bf16-gelu`.

```bash
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
uv sync --locked --group dev
bash scripts/libero_env.sh
```

Use `SKIP_VERIFY=1 bash scripts/libero_env.sh` to build without taking
the GPU lock for the setup smoke test.

The current measurements use the following phase list on one machine. Each output directory must be new.
Repeat a run that was not recorded as official with `--runs` into `<phase>-rerun<N>`, then pack the tree
and run the `--current` report above on the packed records. The parity phase has no `--runs`; repeat it
whole. The packer reads one `timing/` directory, so a timing record that is not official needs a new tree.

```bash
mkdir -p .scratch/realtime-current
for phase in timing parity smoke fixed real; do
  flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -u bench/rtc_eval.py \
    "$phase" --siglip-bf16-gelu --out ".scratch/realtime-current/$phase"
done
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -u bench/rtc_eval.py \
  fixed --siglip-bf16-gelu --runs libero_10-rtc-2 --out .scratch/realtime-current/fixed-rerun1
.venv/bin/python bench/rtc_pack.py --tree .scratch/realtime-current --machine m5-max --out .scratch/realtime-current/records
```

For the historical M4 Pro protocol use the following phase list. Each output directory must be new. The parity phase
starts fresh seed-0 servers for the upstream and synchronous clients and compares the
SHA-256 of the entire applied action stream, total steps and success.

```bash
mkdir -p .scratch/realtime
nohup bash -c '
  for phase in timing parity smoke fixed real; do
    flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -u bench/rtc_eval.py \
      "$phase" --siglip-bf16-gelu --out ".scratch/realtime/$phase"
  done
' >.scratch/realtime/queue.log 2>&1 </dev/null &
```

The historical M5 Max protocol used `timing real` as the phase list. The harness defaults to
`~/.cache/openpi-mac/pi05_libero_mlx_bf16` and
`~/.cache/openpi-mac/pi05_libero_jax/assets`. The `fixed` and `real` phases default to both
suites, 10 tasks each and two trials per task. Use `tail -f .scratch/realtime/queue.log` to
check the run. The historical M5 Max validation repeat used the `parity smoke` phase list.

To aggregate a new run of the two historical Mac protocols, copy the output trees to the locations below.

```bash
.venv/bin/python bench/rtc_report.py \
  --m4-pro .scratch/rtc-results/m4-pro --m5-max .scratch/rtc-results/m5-max \
  --out .scratch/rtc-results/realtime_libero.csv
```

### Towel wire verification

With a converted π0.5 base checkpoint and tokenizer in the cache, run the
functional check under the GPU lock. The fixture generates its own training-format
adapter and normalization statistics.

```bash
mkdir -p .scratch
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python bench/rtc_verify.py \
    --out .scratch/towel-rtc-verification.jsonl
```

On an Apple GPU with Metal tensor units, add `--metal-int8` to run the same
functional fixture with native INT8 Gemma prefill. Use a fresh output file.
The check verifies finite WebSocket actions and reproduces the committed prefix
in wire units. The calibrated dummy-model test checks the native projection
types, plain-action error against BF16 and the guided sampler under the same hardware.

```bash
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -m pytest \
    tests/test_serving.py -q -k calibrated_int8_policy_matches_dummy_bf16
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python bench/rtc_verify.py \
    --metal-int8 --out .scratch/towel-rtc-metal-int8.jsonl
```

### Literature runs

For FutureRTC, download the pinned LeRobot weights and inference processors. The EAPN-low preset uses the OpenPI LIBERO checkpoint and norm stats.

```bash
checkpoint="$HOME/.cache/openpi-mac/pi05_libero_lerobot_v044"
revision=7152f13e34c6c115d808aea0e5d08aca74eac14b
mkdir -p "$checkpoint"
for asset in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json \
  policy_preprocessor_step_2_normalizer_processor.safetensors \
  policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  curl -fL --retry 3 \
    "https://huggingface.co/lerobot/pi05_libero_finetuned_v044/resolve/$revision/$asset" \
    -o "$checkpoint/$asset"
done
```

For the 50-state FutureRTC schedule, the following command runs all four delays and suites.
Set `--trials 2` for the comparison's episode budget. Use a new output directory for every run.

```bash
flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -u bench/rtc_eval.py \
  literature --protocol futurertc --siglip-bf16-gelu --out .scratch/rtc-futurertc-full
```

To reproduce the measured probes, use `protocol=futurertc; delays=(5 10 15 20)` on m5-max and
`protocol=eapn-low; delays=(1 2 3 4)` on m4-pro. Use the GPU lock separately per delay.
The `eapn-high` preset selects the long-window geometry and its three published delays.

```bash
protocol=futurertc
delays=(5 10 15 20)
output=.scratch/rtc-prior/m5-max
mkdir -p "$output"
nohup bash -c '
  output=$1
  protocol=$2
  shift 2
  for d in "$@"; do
    flock "${OPENPI_MAC_HOME:-$HOME/.cache/openpi-mac}/gpu.lock" .venv/bin/python -u bench/rtc_eval.py \
      literature --protocol "$protocol" --siglip-bf16-gelu --trials 2 --delays "$d" --out "$output/d$d"
  done
' bash "$output" "$protocol" "${delays[@]}" >"$output/queue.log" 2>&1 </dev/null &
```

On m4-pro set `output=.scratch/rtc-prior/m4-pro` along with the protocol and delays
above. After copying both machines' logs, regenerate the literature comparison CSV.

```bash
.venv/bin/python bench/rtc_report.py --literature \
  --m4-pro .scratch/rtc-prior/m4-pro --m5-max .scratch/rtc-prior/m5-max \
  --out results/rtc-historical/realtime_literature.csv
```
