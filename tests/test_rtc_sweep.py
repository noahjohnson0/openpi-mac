"""The sweep packer and the paired naive-vs-RTC statistics."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import rtc_pack
import rtc_sweep


def episode(task, trial, success, jump=1.0):
    part = {"count": 2, "position_l2_sum": 2 * jump, "rotation_l2_sum": 0.0, "position_l2_sq_sum": 0.0}
    return {"suite": "libero_10", "task": task, "episode": trial, "success": success, "steps": 110, "hold_steps": 10,
            "rpc_ms": [100.0, 102.0], "delays": [2, 2], "replan_steps": 5, "guidance_weight": 5.0, "action_noise": 0.0,
            "motion": {"boundary": part, "inside": part, "hold": {**part, "count": 0}, "gripper_flips": 1,
                       "eef_accel_rms": 1.0, "eef_jerk_rms": 2.0, "path_m": 1.0}}


def stage(root, name, strategies):
    for strategy, episodes in strategies.items():
        run = root / name / f"cell-{strategy}" / f"libero_10-h10-{strategy}-d2-s5"
        run.mkdir(parents=True)
        (run.parent / "environment.json").write_text(json.dumps(
            {"git_commit": "0" * 40, "input_shape": {"action_horizon": 10, "flow_steps": 10}}))
        (run / "run.json").write_text(json.dumps({"suite": "libero_10", "strategy": strategy, "delay": 2,
                                                  "measurement_status": "official", "system_before": {"top_processes": []}}))
        (run / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    return root / name


def test_sweep_pairs_episodes_and_counts_discordant_outcomes(tmp_path):
    naive = [episode(t, 0, t >= 6, jump=1.0) for t in range(10)]
    rtc = [episode(t, 0, t != 9, jump=0.25) for t in range(10)]
    rows = rtc_pack.pack_sweep(stage(tmp_path, "confirm", {"naive": naive, "rtc": rtc}), "m5-max")
    assert [r["run_id"] for r in rows] == ["libero_10-h10-naive-d2-s5", "libero_10-h10-rtc-d2-s5"]
    assert "top_processes" not in json.dumps(rows)
    (pair,) = rtc_sweep.pairs(rows)
    out = rtc_sweep.compare(*pair)
    assert (out["pairs"], out["gained"], out["lost"]) == (10, 6, 1)
    np.testing.assert_allclose(out["difference"], 0.5)
    np.testing.assert_allclose(out["mcnemar_p"], 2 * (1 + 7) / 2**7)
    assert out["boundary_jump"]["a"] == 1.0 and out["boundary_jump"]["difference_ci95"] == [-0.75, -0.75]
    assert out["steps_both_succeed"]["pairs"] == 3 and out["steps_both_succeed"]["a"] == 100
    summary = rtc_sweep.summarize(rows[0])
    assert summary["successes"] == 4 and summary["hold_fraction"] == 0.1 and summary["task_steps"] == 100
    with pytest.raises(ValueError, match="different episodes"):
        rtc_sweep.compare(rows[0], {**rows[1], "episodes": rows[1]["episodes"][1:]})


def test_sweep_refuses_unfinished_and_duplicate_runs(tmp_path):
    root = stage(tmp_path, "screen", {"naive": [episode(0, 0, True)]})
    duplicate = root / "again" / "libero_10-h10-naive-d2-s5"
    duplicate.mkdir(parents=True)
    (root / "again" / "environment.json").write_text("{}")
    with pytest.raises(ValueError, match="no run.json"):
        rtc_pack.pack_sweep(root, "m5-max")
    (duplicate / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="run id twice"):
        rtc_pack.pack_sweep(root, "m5-max")


def test_guidance_calls_pack_one_row_each(tmp_path):
    call = tmp_path / "guidance" / "h10"
    call.mkdir(parents=True)
    (call / "guidance.json").write_text(json.dumps({"environment": {"git_commit": "0" * 40}, "calls": {"rtc": []}}))
    (row,) = rtc_pack.pack_guidance(tmp_path / "guidance", "m5-max")
    assert (row["attempt"], row["env"]["git_commit"], row["calls"]) == ("h10", "0" * 40, {"rtc": []})


def test_mcnemar_is_the_exact_binomial_tail():
    assert rtc_sweep.mcnemar(0, 0) == rtc_sweep.mcnemar(3, 3) == 1
    assert rtc_sweep.mcnemar(0, 10) == rtc_sweep.mcnemar(10, 0) == 2 / 1024
