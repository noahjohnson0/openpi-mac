"""Recompute the published table entries from their committed records."""

import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    return [json.loads(line) for line in (ROOT / "results" / name).read_text().splitlines() if line]


def test_recorded_revisions_exist():
    revisions = {record["env"]["git_commit"] for path in (ROOT / "results").glob("*.jsonl")
                 for record in records(path.name)}
    for revision in revisions:
        subprocess.run(["git", "cat-file", "-e", f"{revision}^{{commit}}"], cwd=ROOT, check=True)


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
