"""Recompute the published table entries from their committed records."""

import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    return [json.loads(line) for line in (ROOT / "results" / name).read_text().splitlines() if line]


def test_recorded_revisions_exist():
    revisions = set()
    archived_revisions = set()
    results = ROOT / "results"
    for path in results.rglob("*.jsonl"):
        name = path.relative_to(results).as_posix()
        rows = records(name)
        if name == "rtc-historical/realtime_environment.jsonl":
            # Inventory rows are linked to the runs by hardware_metadata_id.
            continue
        if name.startswith("rtc-historical/"):
            archived_revisions.update(
                (row["environment"]["source_git_commit"], row["environment"]["archive_git_commit"])
                for row in rows
            )
            continue
        if path.name == "mlx_int8_profile.jsonl":
            header, *samples = rows
            assert "start" in header and all("env" not in row for row in samples)
            rows = [header]
        revisions.update(record["env"]["git_commit"] for record in rows)
    for revision in revisions:
        subprocess.run(["git", "cat-file", "-e", f"{revision}^{{commit}}"], cwd=ROOT, check=True)
    for original, revision in archived_revisions:
        subprocess.run([
            "git", "merge-base", "--is-ancestor", revision, "refs/tags/archive/rtc-pre-standalone",
        ], cwd=ROOT, check=True)
        archived_original = subprocess.check_output([
            "git", "show", "-s", "--format=%(trailers:key=Original-run-revision,valueonly)", revision,
        ], cwd=ROOT, text=True).strip()
        assert archived_original == original


def test_readme_rollouts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from libero_eval import wilson95

    readme = (ROOT / "README.md").read_text()
    labels = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10"}
    suites = [r for r in records("libero.jsonl") if r["result"]["episodes"] == 500 and r.get("original_layout_commit") == "d40bcbb"]
    assert {r["result"]["suite"] for r in suites} == labels.keys()
    total = wins = 0
    for r in suites:
        suite = r["result"]
        tasks = suite["tasks"]
        assert set(r["protocol"]["task_ids"]) == {t["task_id"] for t in tasks} == set(range(10))
        assert sum(t["successes"] for t in tasks) == suite["successes"]
        lo, hi = wilson95(suite["successes"], suite["episodes"])
        assert suite["wilson95"] == [lo, hi]
        displayed = f"{100 * lo:.2f}–{100 * hi:.2f}%"
        assert f'| {labels[suite["suite"]]} | {suite["successes"]}/{suite["episodes"]} | {displayed} |' in readme
        total += suite["episodes"]
        wins += suite["successes"]
    lo, hi = wilson95(wins, total)
    assert f"{wins:,}/{total:,}" in readme and f"{100 * lo:.2f}–{100 * hi:.2f}%" in readme


def test_plain_latency_table():
    perf = (ROOT / "docs/PERF.md").read_text()
    runs = records("mlx_m5_max.jsonl")
    for cams, horizon in ((2, 10), (2, 50), (3, 50)):
        group = [r["result"] for r in runs if r["label"] == "official" and r["name"].endswith("_ab-base")
                 and (r["result"]["cams"], r["result"]["horizon"]) == (cams, horizon)]
        assert len(group) == 3
        assert all(r["steps"] == 10 and r["warmup"] == 5 and r["iters"] == 30 for r in group)
        times = [r["median_ms"] for r in group]
        tokens, = {r["prompt_tokens"] for r in group}
        assert f"| {cams} | {horizon} | {tokens} | {statistics.median(times):.2f} ({min(times):.2f}–{max(times):.2f}) |" in perf


def test_readme_int8_claims(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from libero_eval import wilson95

    readme = (ROOT / "README.md").read_text()
    reserved, = [r for r in records("mlx_int8_accuracy.jsonl") if r["name"] == "libero-reserved-grouped"]
    assert reserved["dims"] == 7 and reserved["env"]["machine"] == "Apple M5 Max"
    assert f'{len(reserved["sample_ids"])} reserved observations' in readme
    assert f'{100 * reserved["vs_fp32"]["aggregate"]["rel_rms"]:.2f}% against fp32' in readme
    run, = [r for r in records("libero_int8.jsonl") if r["name"].endswith("_shipped_int8")]
    rollout = run["result"]
    successes = round(rollout["success_rate"] * rollout["episodes"])
    trials = run["protocol"]["trials_per_task"]
    assert rollout["episodes"] == len(rollout["tasks"]) * trials
    assert successes == rollout["successes"] == sum(t["successes"] for t in rollout["tasks"])
    assert all(t["episodes"] == trials and t["prompt_tokens"] > 0 for t in rollout["tasks"])
    assert f'{successes} of {rollout["episodes"]}' in readme
    lo, hi = wilson95(successes, rollout["episodes"])
    assert f"{100 * lo:.2f}–{100 * hi:.2f}%" in readme


def test_fast_preset_claims():
    readme = (ROOT / "README.md").read_text()
    perf = (ROOT / "docs/PERF.md").read_text()
    timing = records("fast_head_timing.jsonl")
    assert {r["env"]["machine"] for r in timing} == {"Apple M5 Max"}
    medians = []
    for tag in ("head-control", "head-fast"):
        group = [r["result"] for r in timing if r["label"] == "official" and r["name"].endswith(f"_ab-{tag}")]
        assert len(group) == 3 and {r["round"] for r in group} == {1, 2, 3}
        assert all((r["cams"], r["horizon"], r["boundary"]) == (2, 10, "end-to-end") for r in group)
        medians.append(statistics.median(r["median_ms"] for r in group))
    control, fast = medians
    timing_claim = f"{control:.2f} to {fast:.2f} ms (−{100 * (1 - fast / control):.1f}%)"

    candidate, = [r for r in records("speed_next_final_accuracy.jsonl")
                  if r["steps"] == 1 and {"0.75", "omlx-affine8"}.issubset(r["inference_argv"])]
    assert candidate["reference_steps"] == 10 and len(candidate["samples"]) == 16

    parity = records("fast_head_parity.jsonl")
    assert {r["reference_commit"][:7] for r in parity} == {candidate["env"]["git_commit"]}
    assert {r["env"]["git_commit"] for r in parity} == {r["env"]["git_commit"] for r in timing}
    assert {r["result"]["checkpoint"]["sha256"] for r in timing} == {candidate["checkpoint"]["sha256"]}
    assert all(r["checkpoint"] == candidate["checkpoint"] for r in parity)
    raw, = [r for r in parity if r["boundary"].startswith("CPU")]
    assert raw["actions"]["bitwise_equal"]
    wire, = [r["actions"] for r in parity if r["boundary"].startswith("WebSocket")]
    assert wire["shape"] == [16, 10, 7]
    assert f'{wire["max_abs"] * 1e7:.2f} × 10⁻⁷' in perf
    assert f'{wire["relative_rms"] * 1e7:.2f} × 10⁻⁷' in perf
    assert wire["max_abs"] < 1e-6 and wire["relative_rms"] < 1e-6
    rollout, = [r["result"] for r in records("speed_next_rollouts.jsonl")
                if r["name"].endswith("_combo-steps1-prune-expert")]
    baseline, = [r["result"] for r in records("libero_int8.jsonl") if r["name"].endswith("_shipped_int8")]
    assert rollout["wilson95"][1] >= baseline["wilson95"][0]
    assert baseline["wilson95"][1] >= rollout["wilson95"][0]
    for doc in (readme, perf):
        assert timing_claim in doc
        assert f'{100 * candidate["mean_rel_rms"]:.2f}% against 10-step FP32' in doc
        for run in (rollout, baseline):
            lo, hi = run["wilson95"]
            assert f'{run["successes"]}/{run["episodes"]}' in doc
            assert f"{100 * lo:.2f}–{100 * hi:.2f}%" in doc


def test_matched_flashrt_and_corrected_int8_controls():
    perf = (ROOT / "docs/PERF.md").read_text()
    runs = [r for r in records("flashrt_int8_matched.jsonl") if r["label"] == "official"]
    assert {r["env"]["mlx"] for r in runs} == {"0.32.5"}
    assert len({r["env"]["git_commit"] for r in runs}) == 1
    assert len(runs) == 72
    variants = {"mlx-bf16": "Tuned MLX BF16", "mlx-int8": "Corrected MLX INT8",
                "flashrt-bf16": "FlashRT BF16", "flashrt-int8": "FlashRT INT8"}
    for cams, horizon in ((2, 10), (2, 50), (3, 50)):
        shape = [r["result"] for r in runs if (r["result"]["cams"], r["result"]["horizon"]) == (cams, horizon)]
        assert len({r["fp32_reference_sha256"] for r in shape}) == 1
        assert len({r["checkpoint"]["sha256"] for r in shape}) == 1
        assert all((r["steps"], r["warmup"], r["iters"], r["input_seed"], r["noise_seed"]) == (10, 5, 30, 0, 0)
                   for r in shape)
        for variant, label in variants.items():
            cells = []
            for boundary in ("end-to-end", "prepared"):
                matches = [r for r in shape if r["backend"] == variant and r["boundary"] == boundary]
                assert len(matches) == 3 and {r["round"] for r in matches} == {1, 2, 3}
                times = [r["median_ms"] for r in matches]
                p90 = statistics.median(r["p90_ms"] for r in matches)
                cells.append(f"{statistics.median(times):.2f} ({min(times):.2f}–{max(times):.2f}), {p90:.2f}")
                for r in matches:
                    assert r["accuracy"]["fp32"]["rel_rms"] >= 0
                    if variant == "mlx-int8":
                        assert r["mlx_policy"]["expert_attention"] == ("split-kv" if horizon == 10 else "packed")
                        assert r["mlx_policy"]["prefill_quant"] == ("metal-int8" if horizon == 10 else "metal-int8-selective")
            assert f"| {cams} | {horizon} | {label} | {' | '.join(cells)} |" in perf


def test_rtc_archive_replays_reported_results(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from rtc_report import summarize_timing

    archive = ROOT / "results/rtc-historical"
    environments = {r["machine"] for r in records("rtc-historical/realtime_environment.jsonl")}
    runs = records("rtc-historical/realtime_runs.jsonl")
    timing = records("rtc-historical/realtime_inference.jsonl")
    for row in [*runs, *timing]:
        env = row["environment"]
        assert env["measurement_status"] == "historical_unverified"
        assert env["hardware_metadata_id"] in environments

    for row in timing:
        stats = summarize_timing(row)
        for variant in ("plain", "rtc"):
            assert 0 < stats[variant]["infer_ms"] <= stats[variant]["p90_ms"]

    for name, mode in (("realtime_libero.csv", []), ("realtime_literature.csv", ["--literature"])):
        out = tmp_path / name
        subprocess.run([
            sys.executable, str(ROOT / "bench/rtc_report.py"), *mode,
            "--records", str(archive / "realtime_runs.jsonl"), "--out", str(out),
        ], cwd=ROOT, check=True)
        assert out.read_bytes() == (archive / name).read_bytes()


def test_rtc_current_records_are_official_and_replay_the_summary(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from rtc_report import summarize_timing

    current = ROOT / "results/rtc-current"
    runs = records("rtc-current/realtime_runs.jsonl")
    timing, = records("rtc-current/realtime_inference.jsonl")
    assert {(r["phase"], r["run_id"]) for r in runs} >= {
        ("fixed", f"{suite}-{s}-{d}") for suite in ("libero_10", "libero_spatial")
        for s, d in [("sync", 0)] + [(s, d) for d in (0, 2, 4, 6, 8) for s in ("naive", "rtc")]}
    for row in runs:
        assert row["run"]["measurement_status"] == "official", (row["phase"], row["run_id"])
        assert row["run"]["system_before"]["gpu_util_pct"] == 0 and not row["env"]["git_dirty"]
        assert row["run"]["returncode"] == 0
    assert all(r["parity"]["match"] for r in runs if r["phase"] == "parity")
    assert timing["measurement_status"] == "official"
    stats = summarize_timing(timing)
    assert 0 < stats["plain"]["infer_ms"] < stats["rtc"]["infer_ms"]

    out = tmp_path / "realtime_libero.csv"
    subprocess.run([
        sys.executable, str(ROOT / "bench/rtc_report.py"), "--current",
        "--records", str(current / "realtime_runs.jsonl"),
        "--timing-records", str(current / "realtime_inference.jsonl"), "--out", str(out),
    ], cwd=ROOT, check=True, capture_output=True)
    assert out.read_bytes() == (current / "realtime_libero.csv").read_bytes()


def test_towel_training_smoke_table():
    guide = (ROOT / "docs/TRAINING.md").read_text()
    for record in records("towel_lora_m4.jsonl"):
        result = record["result"]
        header, = [event for event in result["events"] if "fit_args" in event]
        updates = [event for event in result["events"] if "seconds" in event]
        assert [r["step"] for r in updates] == list(range(1, result["warmup"] + result["iters"] + 1))
        timed = updates[result["warmup"]:]
        elapsed = sum(r["seconds"] for r in timed)
        seconds_per_update = elapsed / len(timed)
        samples_per_second = sum(r["samples"] for r in timed) / elapsed
        peak = max(r["mlx_peak_gib"] for r in updates)
        assert (seconds_per_update, samples_per_second, peak) == (
            result["mean_seconds_per_update"], result["samples_per_second"], result["peak_active_gib"])
        assert (f'| M4 Max, 40 cores | {header["batch_size"]} | {len(timed)} | {seconds_per_update:.2f} | '
                f'{samples_per_second:.2f} | {peak:.2f} | {record["label"].capitalize()} |') in guide
        for r in result["events"]:
            if "validation_loss" in r:
                assert f'{r["validation_loss"]:.4f}' in guide


def test_rtx4090_training_table():
    guide = (ROOT / "docs/TRAINING.md").read_text()
    runs = records("train_4090.jsonl")
    for record in runs:
        result = record["result"]
        events = result["events"]
        assert [r["step"] for r in events] == list(range(1, result["warmup"] + result["iters"] + 1))
        timed = events[result["warmup"]:]
        elapsed = sum(r["seconds"] for r in timed)
        assert elapsed / len(timed) == result["mean_seconds_per_update"]
        assert sum(r["samples"] for r in timed) / elapsed == result["samples_per_second"]
        assert result["trainable_parameters"] == 466_957_072
        gpu = result["gpu_during_timed_updates"]
        rate = record["env"]["host_manifest"]["dph_total"]
        cost = rate / 3600 / result["samples_per_second"] * 1000
        assert (f'| RTX 4090 | openpi JAX | {result["config"]["batch_size"]} | '
                f'{result["config"]["model"]["max_token_len"]} | {len(timed)} | '
                f'{result["mean_seconds_per_update"]:.2f} | {result["samples_per_second"]:.2f} | '
                f'{result["peak_gpu_gib"]:.1f} | {gpu["gpu_util_pct_mean"]:.0f}% | {gpu["power_w_mean"]:.0f} | '
                f'{cost:.4f} | {record["label"].capitalize()} |') in guide
        assert gpu["gpu_util_pct_mean"] >= 99 and 298 <= gpu["power_w_mean"] <= 300
        assert max(r["next_batch_seconds"] for r in timed) < 0.14
        assert (result["prompt_tokens"][0], result["prompt_tokens"][-1]) == (59, 70)
        assert f'${rate:.4f}/hour' in guide
    manifest = json.loads((ROOT / "results/hosts/rtx4090.json").read_text())
    assert all(r["env"]["host_manifest"] == manifest for r in runs)


def test_rtx4090_inference_table():
    import hashlib

    perf = (ROOT / "docs/PERF.md").read_text()
    runs = records("cuda_4090_inference.jsonl")
    manifest = json.loads((ROOT / "results/hosts/rtx4090_inference.json").read_text())
    assert len(runs) == 6 and all(r["label"] == "official" and not r["label_reasons"] for r in runs)
    for record in runs:
        result, env = record["result"], record["env"]
        assert env["host_manifest"] == manifest and env["openpi_git_commit"].startswith("215abfb")
        script = subprocess.check_output(
            ["git", "show", f'{env["git_commit"]}:bench/openpi_cuda/infer_openpi.py'], cwd=ROOT)
        assert hashlib.sha256(script).hexdigest() == env["script_sha256"]
        assert (result["config"], result["cams"], result["horizon"], result["steps"]) == ("pi05_libero", 2, 10, 10)
        assert result["prompt_tokens"] == 12 and result["text_positions"] == 200
        assert result["warmup"] == 5 and len(result["latencies_ms"]) == result["iters"] == 100
        assert result["deterministic"] and result["gpu_during_timed_calls"]["coverage_ok"]
    rows = {"two-slot": ("two-slot", 512), "three-slot": ("LIBERO layout", 768)}
    for layout, (label, tokens) in rows.items():
        group = [r["result"] for r in runs if r["result"]["layout"] == layout]
        assert len(group) == 3 and {r["round"] for r in group} == {1, 2, 3}
        assert {r["image_tokens"] for r in group} == {tokens}
        times = [r["median_ms"] for r in group]
        assert (f"| RTX 4090 | openpi JAX bf16, {label} | `pi05_libero` | {tokens} | 200 | "
                f"{statistics.median(times):.2f} ({min(times):.2f}–{max(times):.2f}) | Official |") in perf
    mac = (
        ("mlx_m5_max.jsonl", lambda r: r["name"].endswith("_ab-base"), "MLX plain bf16 | `pi05_base` | 512 | 32"),
        ("mlx_int8_corrected.jsonl", lambda r: r["name"].endswith("_ab-bf16")
         and r["env"]["git_commit"] == "e1e7206", "MLX tuned bf16 | `pi05_base` | 512 | 12"),
        ("fast_head_timing.jsonl", lambda r: r["name"].endswith("_ab-head-control"),
         "MLX corrected INT8 prefill | `pi05_libero` | 512 | 12"),
    )
    for name, select, cells in mac:
        group = [r["result"] for r in records(name) if r["label"] == "official" and select(r)
                 and (r["result"]["cams"], r["result"]["horizon"], r["result"]["steps"]) == (2, 10, 10)
                 and r["result"]["boundary"] != "prepared"]
        assert len(group) == 3 and {r["prompt_tokens"] for r in group} == {12}
        times = [r["median_ms"] for r in group]
        assert (f"| M5 Max Mac Studio | {cells} | "
                f"{statistics.median(times):.2f} ({min(times):.2f}–{max(times):.2f}) | Official |") in perf
    gpu = [r["result"]["gpu_during_timed_calls"] for r in runs]
    assert f'{min(round(g["gpu_util_pct_mean"]) for g in gpu)}–{max(round(g["gpu_util_pct_mean"]) for g in gpu)}% utilization' in perf
    assert f'{min(round(g["power_w_mean"]) for g in gpu)}–{max(round(g["power_w_mean"]) for g in gpu)} W' in perf
    assert f'${manifest["dph_total"]:.4f}/hour' in perf


def test_cuda_snapshot_failure_and_host_privacy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench/openpi_cuda"))
    import train_updates_openpi as bench

    def failed_query(**kwargs):
        raise subprocess.CalledProcessError(1, "nvidia-smi")

    monkeypatch.setattr(bench, "system_snapshot", failed_query)
    snapshot = bench.snapshot()
    assert snapshot["contended"] and snapshot["telemetry_error"] == "CalledProcessError"
    path = tmp_path / "rental.json"
    path.write_text(json.dumps({"host_id": 1, "image_uuid": "internal/example", "gpu_name": "RTX 4090"}))
    assert bench.public_host_manifest(path) == {"gpu_name": "RTX 4090"}
    path.write_text(json.dumps({"image_uuid": "nvidia/cuda:12.8.1-devel-ubuntu24.04"}))
    assert bench.public_host_manifest(path) == {"container_image": "nvidia/cuda:12.8.1-devel-ubuntu24.04"}

def test_cuda_timed_sample_coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench/openpi_cuda"))
    from train_updates_openpi import GpuSampler

    sampler = GpuSampler.__new__(GpuSampler)
    sampler.period_ms = 250
    sampler.samples = [(t / 4, [100, 300, 10000, 2500, 68]) for t in range(40)]
    assert sampler.summary(0, 10)["coverage_ok"]
    sampler.samples = sampler.samples[:1]
    partial = sampler.summary(0, 10)
    assert partial["samples"] == 1 and not partial["coverage_ok"]

def test_cuda_banner_requires_a_version(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench/openpi_cuda"))
    from train_updates_openpi import cuda_version

    assert cuda_version("| CUDA Version: 12.8 |") == "12.8"
    assert cuda_version("| CUDA UMD Version: 13.2 |") == "13.2"
    assert cuda_version("| CUDA Version: N/A |") is None
