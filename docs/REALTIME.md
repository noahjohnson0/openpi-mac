# Real-time LIBERO on Apple Silicon

The standard LIBERO client pauses simulation while π0.5 generates a chunk, then executes five actions.
A controller running at 20 Hz has a 50 ms period and must keep applying actions during inference.
[Real-Time Chunking (RTC)](https://arxiv.org/html/2506.07339v2) uses the existing policy to generate a
new chunk conditioned on actions that are already committed or likely to be executed.

Inference-time RTC on simulated-delay LIBERO has published baselines, and LeRobot ships RTC
for π0.5. The Apple Silicon measurements here use actual WebSocket round-trip latency on
an M4 Pro and an M5 Max. The simulated literature comparisons use their own handoff
schedules, checkpoints and episode sets. [FutureRTC Table 1](https://arxiv.org/html/2607.24008v1#Sx5.T1),
[LeRobot RTC](https://huggingface.co/docs/lerobot/en/rtc)

## Preregistered protocol

- Use the same LIBERO task order and initial states, client seed 7, settling steps, observation
  transforms, success condition, and control-step limits as upstream. Run the bf16 π0.5 LIBERO
  checkpoint with both cameras, 10 predicted actions and 10 denoising steps. Restart the server
  with noise seed 0 for every suite/strategy/delay combination. Use the same seed and episode order
  within each suite. Check the new synchronous client against the original client with the first
  episode of the first task in each suite, including actions and terminal step. Server noise
  follows request order, so the random draws can diverge once strategies make different calls.
- Run the fixed-delay sweep on m4-pro for all ten tasks of `libero_10` and `libero_spatial`. Use
  two initial states per task (indices 0 and 1), 20 episodes per point. Run synchronous once per
  suite as the delay-independent reference. Run naive asynchronous and RTC at d = 0, 2, 4, 6, 8.
  Keep both initial states in upstream task-major order in each cell. Run real round-trip latency
  on m4-pro and m5-max for both suites and all three strategies using the same task and episode
  counts. Use loopback WebSockets on each Mac.
- Both asynchronous strategies launch after consuming `max(5, previous delay)` actions since the
  observation that started the current chunk, as in Algorithm 1. They switch at index d of the
  incoming chunk. Bootstrap with one plain inference before starting the scored controller. For
  fixed delay, execute exactly d old-plan control steps while the result is pending in simulation
  time. For real delay, divide measured round-trip time by 50 ms and round down as in the paper.
  RTC predicts that delay using the maximum of the last ten delays, including the bootstrap
  measurement in real mode. Use the fixed d directly for the fixed-delay sweep.
- With horizon 10, single-in-flight steady execution requires d ≤ 5. A run beyond that range tests
  buffer exhaustion as well as delayed observation. Hold pose with zero Cartesian delta and the last
  gripper command when the old plan is exhausted. A response arriving at index 10 or later is
  stale, so keep holding and request again from a fresh observation. Count both events and include
  hold steps in the episode limit. The synchronous baseline pauses simulation regardless of wall time.
- Time the cost of guidance on both Macs with the identical bf16 checkpoint, images, prompt, fixed
  noise and prior chunk, using d = 2 and five overlapping actions. Warm both paths five times, then
  alternate 30 paired calls. Report median and p90 policy latency and the median paired difference,
  with prefill and denoising medians. Collect end-to-end round-trip p50/p90 and delay during rollouts.
- Report success counts and Wilson 95% intervals for each observed cell, including simulation
  failures and timeouts. Record infrastructure failures separately with their logs and mark partial
  cells. The 20-episode budget gives a Wilson half-width of about 20 percentage points near 50%
  success, and the common task set introduces dependence. Treat those intervals as descriptive.
  The planning assumption of 30 seconds per episode budgets about 3.7 hours for the
  440-episode fixed sweep. Avoid treating a ranking within sampling
  uncertainty as a strategy effect.

## Preregistered literature comparison

- FutureRTC uses a fixed handoff stride of 25 and a 50-action π0.5 LIBERO checkpoint.
  At handoff $mK$, take the observation from $mK-d$, execute $d$ committed actions, and
  use rows $d$ through $d+K-1$ of the inference-time RTC chunk. Bootstrap with a fresh chunk at
  step zero. Use delays 5, 10, 15, and 20, ten tasks in each of Spatial, Object, Goal and Long,
  the first 50 recorded initial states per task in full mode, environment seed 7 at each reset,
  ten settling steps and step caps 220, 280, 300 and 520. The released schedule and launcher
  describe the proposed adapter, so use the paper's stale-input baseline timeline for RTC.
  [FutureRTC paper](https://arxiv.org/html/2607.24008v1), [released LIBERO launcher](https://github.com/JianghaiSCU/FutureRTC/blob/57310be57b13cb2284d25c9ab7f636e9cf77fa90/launch/eval_pi05.sh)
- The head-to-head probe will use two episodes per task, 80 episodes per delay across all four
  suites, with the same state indices 0 and 1 throughout. Run on the M5 Max under the GPU lock. Use the pinned public LeRobot bf16 π0.5 LIBERO checkpoint
  `lerobot/pi05_libero_finetuned_v044@7152f13e34c6c115d808aea0e5d08aca74eac14b`,
  its mean/std normalization and state tokens, 10 flow steps, and the original full-VJP RTC
  with exponential masking and clipping at 5. Seed the MLX server once per cell with 0.
  Report pooled and per-suite counts and Wilson 95% intervals. The published benchmark uses
  a larger sample. Its RTC implementation, exact checkpoint revision and seed stream are
  unavailable in the released evaluation, so use the published row as an external reference.
- EAPN §IV-E uses all four suites, with $D$ equal to the committed action count during inference.
  Low delay uses $K=5$ at $D=1,2,3,4$. High delay uses $K=25$ at $D=5,10,15$.
  The paper specifies the Kinetix prediction horizon and the two LIBERO execution horizons.
  It leaves the LIBERO prediction horizons, checkpoint identities and episode counts unspecified.
  Provide presets using the corresponding 10-action OpenPI and 50-action LeRobot
  LIBERO checkpoints and the fixed handoff interpretation of $K$. Use the 50-state client
  default for optional full runs and label these settings as assumptions. Report the EAPN
  rows as training-time comparisons. The FutureRTC-scheduled MLX runs can also be shown
  beside EAPN's high-delay rows as context, without assuming EAPN's checkpoints match.
  [EAPN paper, §IV-E](https://arxiv.org/html/2610.06090v1#S4.SS5)
- Run a separate EAPN-low scheduling probe on m4-pro for $D=1,2,3,4$ under the GPU
  lock. Use the local OpenPI 10-action checkpoint, 10 denoising steps, full VJP and
  the same server seed, tasks and first two states per task as the FutureRTC probe.
  Place its inference-time results alongside EAPN's trained baselines for context.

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
at 10 Hz. The model learns joint deltas and absolute gripper gaps. For RTC,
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
rows exactly. [Kinetix sampler](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py),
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

### Raw records and provenance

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

| Campaign | Hardware ID | Original run revision | Public archive snapshot |
| --- | --- | --- | --- |
| Original timing, fixed-delay, measured-latency, and m4-pro parity and smoke | m4-pro / m5-max | `aa8bb11` | [`f7684d3`](https://github.com/noahjohnson0/openpi-mac/commit/f7684d3f23289ca903333db9357103de1de66711) |
| M5 Max parity and smoke repeat | m5-max | `f042301` | [`30eab63`](https://github.com/noahjohnson0/openpi-mac/commit/30eab631e0c0fcf04071b4a1b0f93163d8e89146) |
| FutureRTC fixed-handoff probe and smoke | m5-max | `6d2ddff` | [`f8ac925`](https://github.com/noahjohnson0/openpi-mac/commit/f8ac9259f83a204c94b2cf4832ebd993821ff7fe) |
| EAPN low-delay scheduling probe | m4-pro | `b7b193f` | [`3973a32`](https://github.com/noahjohnson0/openpi-mac/commit/3973a32340ea1a00fb2b586193a8689191f1d936) |

### Claim-to-record index

| Claim | Evidence |
| --- | --- |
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

### Synchronous parity (historical_unverified)

With a fresh seed-0 server for each client, the new synchronous client and the upstream
client produced identical SHA-256 hashes of all applied actions for both suites on each Mac.
The traces included the ten settling steps.

| Machine | Suite | Task | Initial state | Steps | Upstream | New client | Action trace |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| m4-pro | `libero_10` | 0 | 0 | 287 | success | success | identical |
| m4-pro | `libero_spatial` | 0 | 0 | 91 | success | success | identical |
| m5-max | `libero_10` | 0 | 0 | 282 | success | success | identical |
| m5-max | `libero_spatial` | 0 | 0 | 88 | success | success | identical |

The synchronous and zero-delay naive clients also matched every action digest across the
20 fixed-delay sweep episodes in each suite. Those digests matched the corresponding
measured-latency synchronous runs on m4-pro. The m5-max parity and smoke checks verified the
final client refactor in snapshot [`30eab63`](https://github.com/noahjohnson0/openpi-mac/commit/30eab631e0c0fcf04071b4a1b0f93163d8e89146).

### Policy-side timing (historical_unverified)

Times are milliseconds. The interval for the paired median uses the binomial order-statistic
method. Each machine's timing run uses 30 measured pairs, with both modes warmed.
The fixture uses two synthetic cameras and takes the five-row prior from a plain sample
with the same observation and noise.

| Machine | Plain p50 / p90 | RTC p50 / p90 | RTC extra p50 (95% interval) | Plain / RTC prefill p50 | Plain / RTC denoise p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| m4-pro (M4 Pro) | 439.2 / 439.8 | 538.9 / 540.0 | 99.6 (99.3–100.3) | 386.5 / 386.5 | 52.3 / 152.0 |
| m5-max (M5 Max) | 85.3 / 85.4 | 141.5 / 141.7 | 56.3 (56.2–56.4) | 57.7 / 57.6 | 27.1 / 83.4 |

Both Macs ran MLX 0.32.4 with the bf16 checkpoint. The run revision is preserved in snapshot [`f7684d3`](https://github.com/noahjohnson0/openpi-mac/commit/f7684d3f23289ca903333db9357103de1de66711).
The [paired timing samples](../results/rtc-historical/realtime_inference.jsonl) include MLX and OS versions.

### Rollouts (historical_unverified)

The [CSV](../results/rtc-historical/realtime_libero.csv) includes the observed count, Wilson 95% interval,
round-trip latency and delay distribution summaries, hold steps, stale replies and run status
for each comparison. A blank interval means zero completed episodes.

The checkpoint-backed RTC smoke runs at fixed d = 2 succeeded in 1/1 episode per
suite on each Mac (Wilson 95% interval 20.7–100% per run). These runs exercised the
WebSocket path and had zero hold steps or stale replies.

#### Fixed delay on m4-pro (historical_unverified)

The synchronous reference stays the same across the delay sweep. Each cell uses 20 episodes and
shows a Wilson 95% interval in parentheses.

| Delay | `libero_10` naive | `libero_10` RTC | `libero_spatial` naive | `libero_spatial` RTC |
| --- | ---: | ---: | ---: | ---: |
| Sync reference | 19/20 (76.4–99.1%) | 19/20 (76.4–99.1%) | 20/20 (83.9–100%) | 20/20 (83.9–100%) |
| 0 | 19/20 (76.4–99.1%) | 20/20 (83.9–100%) | 20/20 (83.9–100%) | 20/20 (83.9–100%) |
| 2 | 20/20 (83.9–100%) | 20/20 (83.9–100%) | 20/20 (83.9–100%) | 20/20 (83.9–100%) |
| 4 | 19/20 (76.4–99.1%) | 20/20 (83.9–100%) | 19/20 (76.4–99.1%) | 19/20 (76.4–99.1%) |
| 6 | 12/20 (38.7–78.1%) | 12/20 (38.7–78.1%) | 14/20 (48.1–85.5%) | 13/20 (43.3–81.9%) |
| 8 | 0/20 (0–16.1%) | 0/20 (0–16.1%) | 0/20 (0–16.1%) | 0/20 (0–16.1%) |

All 440 fixed-delay episodes completed, with about 2 hours 40 minutes of summed cell wall time. Up through
four steps, neither strategy exhausted the action buffer. At eight steps, both strategies
held for 7,640 of 10,400 scored steps in `libero_10` and 3,160 of 4,400 in `libero_spatial`.
Every eight-step rollout reached its episode limit. With 20 episodes per cell we have
limited precision for small changes in success rate. The benchmark did not score motion
smoothness.

#### Measured round-trip delay (historical_unverified)

The delay column shows the median and p90 of the round trip rounded down to 50 ms steps.
The synchronous client records this latency but pauses simulation during the request.

| Machine | Suite | Strategy | Success (Wilson 95%) | RTT p50 / p90 (ms) | Delay p50 / p90 | Hold steps | Stale replies |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| m4-pro | `libero_10` | Sync | 19/20 (76.4–99.1%) | 441.2 / 441.7 | 8 / 8 | 0 | 0 |
| m4-pro | `libero_10` | Naive | 0/20 (0–16.1%) | 444.9 / 448.9 | 8 / 8 | 7,654 | 0 |
| m4-pro | `libero_10` | RTC | 0/20 (0–16.1%) | 460.1 / 552.3 | 9 / 11 | 9,137 | 554 |
| m4-pro | `libero_spatial` | Sync | 20/20 (83.9–100%) | 441.0 / 441.6 | 8 / 8 | 0 | 0 |
| m4-pro | `libero_spatial` | Naive | 0/20 (0–16.1%) | 446.8 / 447.6 | 8 / 8 | 3,160 | 0 |
| m4-pro | `libero_spatial` | RTC | 0/20 (0–16.1%) | 448.5 / 549.9 | 8 / 10 | 3,760 | 240 |
| m5-max | `libero_10` | Sync | 20/20 (83.9–100%) | 85.9 / 86.3 | 1 / 1 | 0 | 0 |
| m5-max | `libero_10` | Naive | 20/20 (83.9–100%) | 86.7 / 87.3 | 1 / 1 | 0 | 0 |
| m5-max | `libero_10` | RTC | 20/20 (83.9–100%) | 144.2 / 145.0 | 2 / 2 | 0 | 0 |
| m5-max | `libero_spatial` | Sync | 18/20 (69.9–97.2%) | 85.9 / 86.5 | 1 / 1 | 0 | 0 |
| m5-max | `libero_spatial` | Naive | 20/20 (83.9–100%) | 87.0 / 87.5 | 1 / 1 | 0 | 0 |
| m5-max | `libero_spatial` | RTC | 20/20 (83.9–100%) | 143.9 / 144.1 | 2 / 2 | 0 | 0 |

All 240 measured-latency episodes completed. The m5-max async runs stayed within the
available overlap and recorded zero hold steps. On m4-pro all 80 async episodes reached the
step limit. Guided calls can take more than the 500 ms prediction horizon. The measured
RTC latency distribution on m4-pro includes plain recovery calls after stale guided replies,
so the paired benchmark above gives the per-call cost of guidance.

Across the fixed and measured phases, all 34 cells ran to completion with no client or
server errors. Each episode that reached its step limit without solving the task counted
as a failure.

The initial detached launches exited before starting a benchmark because their queue
scripts had not been written. Both were relaunched.

#### FutureRTC comparison (historical_unverified)

The MLX probe completed 320 episodes on m5-max using archived source snapshot [`f8ac925`](https://github.com/noahjohnson0/openpi-mac/commit/f8ac9259f83a204c94b2cf4832ebd993821ff7fe). Each delay
has 80 episodes across the four suites. The published percentages and execution
steps come from the π0.5 inference-time RTC row. The paper and launch code supply
aggregate references and protocol context. Only the MLX column has episode-level
records in this repository, so the Wilson intervals apply to MLX. MLX mean steps
exclude settling and include failures. [FutureRTC Table 1](https://arxiv.org/html/2607.24008v1#Sx5.T1),
[per-suite Table 6](https://arxiv.org/html/2607.24008v1#Sx10.T6),
[released launcher](https://github.com/JianghaiSCU/FutureRTC/blob/57310be57b13cb2284d25c9ab7f636e9cf77fa90/launch/eval_pi05.sh)

| Delay | MLX RTC success | MLX Wilson 95% | Published RTC success | Mean steps MLX / published |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 70/80 (87.50%) | 78.5–93.1% | 89.9% | 171.3 / 168.4 |
| 10 | 65/80 (81.25%) | 71.3–88.3% | 83.2% | 186.7 / 181.6 |
| 15 | 58/80 (72.50%) | 61.9–81.1% | 77.5% | 202.5 / 194.2 |
| 20 | 53/80 (66.25%) | 55.4–75.7% | 73.7% | 216.8 / 200.5 |

The published results are an external reference. The MLX probe used two episodes
per task. The released evaluation launcher specifies 50 episodes per task and
implements the FutureRTC adapter. The paper leaves the exact baseline RTC
implementation and guidance settings unspecified. At 20 delay steps, the MLX
Long-suite result was 8/20 (40.0%, Wilson 95% interval 21.9–61.3%). The paper
reports 58.0% for that suite and delay. The 320 scored MLX episodes had zero
holds, stale replies and runtime errors. Two checkpoint smoke
episodes at delay 5 also succeeded, one in Spatial and one in Long
(each 1/1, Wilson 95% interval 20.7–100%).

#### EAPN comparison (historical_unverified)

The low-delay MLX probe completed 320 episodes on m4-pro using archived source snapshot [`3973a32`](https://github.com/noahjohnson0/openpi-mac/commit/3973a32340ea1a00fb2b586193a8689191f1d936).
Each delay has 80 episodes across the four suites. All runs completed with zero
holds, stale replies or runtime errors. The MLX column uses the OpenPI 10-action
checkpoint and the EAPN $K=5$ schedule. EAPN reports percentages for trained
policies and leaves the LIBERO episode counts and checkpoint identities
unspecified. [EAPN Table III](https://arxiv.org/html/2610.06090v1#S4.T3)

| Delay | MLX full-VJP RTC (Wilson 95%) | EAPN paper VLASH | EAPN paper training-time RTC | EAPN |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 80/80, 100.00% (95.4–100%) | 96.0% | 96.0% | 96.4% |
| 2 | 79/80, 98.75% (93.3–99.8%) | 95.2% | 94.8% | 97.0% |
| 3 | 78/80, 97.50% (91.3–99.3%) | 94.8% | 95.3% | 96.4% |
| 4 | 80/80, 100.00% (95.4–100%) | 91.7% | 92.2% | 96.6% |

EAPN's high-delay table uses separately trained policies. The MLX column
reuses the 50-action, 25-stride FutureRTC probe at the shared delays, with its known
LeRobot checkpoint. [EAPN Table IV](https://arxiv.org/html/2610.06090v1#S4.T4)

| Delay | MLX full-VJP RTC (Wilson 95%) | EAPN paper VLASH | EAPN paper training-time RTC | EAPN |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 70/80 (78.5–93.1%) | 71.5% | 89.8% | 88.3% |
| 10 | 65/80 (71.3–88.3%) | 70.3% | 80.3% | 83.0% |
| 15 | 58/80 (61.9–81.1%) | 68.3% | 73.0% | 75.0% |

The [literature CSV](../results/rtc-historical/realtime_literature.csv) contains per-suite counts,
mean steps and Wilson intervals for both probes. The pooled intervals describe the observed
episode sample, which includes two states from each task. Differences in training and
evaluation limit the conclusions that can be drawn from the EAPN comparison.

## Reproduction

Fetch the source archive to inspect the revisions cited above or run the record
revision checks in a checkout that tracks only the active branch.

```bash
git fetch origin tag archive/rtc-pre-standalone
```

Regenerate both CSVs and print the paired timing summaries directly from the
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

For the original M4 Pro protocol use the following phase list. Each output directory must be new. The parity phase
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

For the M5 Max protocol use `timing real` as the phase list. The harness defaults to
`~/.cache/openpi-mac/pi05_libero_mlx_bf16` and
`~/.cache/openpi-mac/pi05_libero_jax/assets`. The `fixed` and `real` phases default to both
suites, 10 tasks each and two trials per task. Use `tail -f .scratch/realtime/queue.log` to
check the run. To repeat the final m5-max validation, use the `parity smoke` phase list with a
new output directory.

For a new run, copy the output trees to the locations below to aggregate the Mac protocols.

```bash
.venv/bin/python bench/rtc_report.py \
  --m4-pro .scratch/rtc-results/m4-pro --m5-max .scratch/rtc-results/m5-max \
  --out results/rtc-historical/realtime_libero.csv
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
