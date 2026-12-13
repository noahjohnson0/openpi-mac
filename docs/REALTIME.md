# Real-time LIBERO on Apple Silicon

The standard LIBERO client pauses simulation while π0.5 generates a chunk, then executes five actions.
A controller running at 20 Hz has a 50 ms period and must keep applying actions during inference.
[Real-Time Chunking (RTC)](https://arxiv.org/html/2506.07339v2) uses the existing policy to generate a
new chunk conditioned on actions that are already committed or likely to be executed.

The shipped client supports synchronous, fixed-delay, measured-delay and paper-aligned schedules. The historical campaigns used earlier implementations. Current functional checks cover the WebSocket and policy paths. [Client](../scripts/libero_realtime.py) · [Recorded checks](../results/rtc_validation.jsonl)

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

### Historical timing and rollout evidence

The archive stores action digests. Readers can compare those digests and recompute the timing and rollout summaries. Recreating the actions themselves requires running the policy and simulator. Contemporary idle and power telemetry is missing, and the probes predate the standalone serving path. These RTC benchmarks predate hold-aware prefixes and the initial delay forecast of $H-s$. The new forecast can affect the first ten delay predictions in measured-latency runs, including at low latency. Remeasure latency and closed-loop success on the current executor. The literature tables use different checkpoints or evaluation protocols. [Rollout summary](../results/rtc-historical/realtime_libero.csv) · [Probe summary](../results/rtc-historical/realtime_literature.csv) · [Historical methods](https://github.com/noahjohnson0/openpi-mac/blob/9d4f9de/docs/REALTIME.md#results)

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
