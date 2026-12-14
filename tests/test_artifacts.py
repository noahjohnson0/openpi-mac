"""Weight-free checks for asset publication and measurement tools."""

import runpy
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_asset_integrity_and_containment(tmp_path, monkeypatch):
    fetch = runpy.run_path(str(ROOT / "scripts/fetch_openpi_assets.py"))
    root = tmp_path / "assets"
    root.mkdir()
    (root / "link").symlink_to(tmp_path)
    for name in ("../bad", "/bad", "link/bad"):
        with pytest.raises(ValueError):
            fetch["destination"](root, name)
    dst = root / "model"
    good = tmp_path / "source"
    good.write_bytes(b"good")
    dst.write_bytes(b"oops")
    obj = {"name": "model", "size": 4, "md5Hash": fetch["md5_b64"](good)}
    monkeypatch.setattr("subprocess.run", lambda cmd, check: Path(cmd[-2]).write_bytes(b"fail"))
    with pytest.raises(ValueError):
        fetch["download"]("bucket", obj, dst, True)
    assert dst.read_bytes() == b"oops"
    monkeypatch.setattr("subprocess.run", lambda cmd, check: Path(cmd[-2]).write_bytes(b"good"))
    fetch["download"]("bucket", obj, dst, True)
    assert dst.read_bytes() == b"good"


def test_nested_coreml_weights_invalidate_compiled_cache(tmp_path, monkeypatch):
    from openpi_mac.ane.export import compile_model, weight_digest

    package = tmp_path / "vision.mlpackage"
    weights = package / "model" / "weights"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"original")
    fake = SimpleNamespace(utils=SimpleNamespace(compile_model=lambda src, dst: shutil.copytree(src, dst)))
    monkeypatch.setitem(sys.modules, "coremltools", fake)
    first = compile_model(package)
    assert compile_model(package) == first
    weights.write_bytes(b"replacement")
    second = compile_model(package)
    assert second != first
    assert (second / "model/weights").read_bytes() == b"replacement"
    assert (first / "model/weights").read_bytes() == b"original"
    assert weight_digest([("a", mx.ones((2,)))]) == weight_digest([("a", np.ones(2))])
    assert weight_digest([("a", mx.ones((2,)))]) != weight_digest([("a", mx.zeros((2,)))])


def test_failed_gemma_export_leaves_no_partial_set(tmp_path, monkeypatch):
    from openpi_mac.ane import gemma

    fake = {"vlm.layers.0.mlp." + name + "_proj.weight": mx.ones((2, 2))
            for name in ("gate", "up", "down")}
    monkeypatch.setattr(gemma.mx, "load", lambda path: fake)
    monkeypatch.setattr(gemma, "save_block", lambda part, shape, path: path.mkdir())
    monkeypatch.setattr(gemma, "compile_model", lambda path: path)
    directory = tmp_path / "layers"
    with pytest.raises(KeyError):
        gemma.export(tmp_path / "model", directory, 3, 1, False)
    assert not directory.exists()


def test_benchmark_requires_known_status_and_sample_counts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    import harness

    env = {"git_commit": "abcdef1", "git_dirty": False, "machine": "test", "gpu": "test", "gpu_cores": 1,
           "mem_gb": 16, "os": "test", "python": "3.12"}
    monkeypatch.setattr(harness, "environment", lambda: env)
    before = {"other_cpu_pct": 1, "gpu_util_pct": 0, "power": "AC Power", "low_power_mode": False,
              "git_commit": "abcdef1", "git_dirty": False}
    workload = {"checkpoint": "fixture", "input_seed": 0, "noise_seed": 0, "boundary": "policy",
                "cams": 2, "prompt_tokens": 4, "horizon": 10, "steps": 10, "dtype": "float32"}

    def record(warmups=5, iters=30, cpu=1):
        return harness.record("sample", {**workload, "warmup": warmups, "iters": iters}, before,
                              {**before, "other_cpu_pct": cpu}, tmp_path / "runs")["label"]

    assert record() == "official"
    assert record(cpu=None) == record(iters=29) == record(warmups=4) == "contended"
    before["gpu_util_pct"] = None
    assert record() == "contended"
    before["gpu_util_pct"] = 0
    workload["checkpoint"] = None
    assert record() == "contended"
    workload["checkpoint"] = "fixture"
    env["git_commit"] = ""
    assert record() == "contended"
    monkeypatch.setattr(harness, "_sh", lambda cmd: "")
    assert harness.system_snapshot()["contended"]


def test_process_names_are_opt_in_and_carry_no_paths_or_login(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    import harness

    user = harness.getpass.getuser()
    ps = ("PID PPID %CPU %MEM COMM\n"
          "1 0 99.0 1.0 /opt/ci runner/bin/Runner.Worker\n"
          f"2 0 5.0 0.1 sshd-session: {user} [postauth]\n"
          "3 0 0.1 0.1 idle\n")
    monkeypatch.setattr(harness, "_sh", lambda cmd: ps if cmd.startswith("ps") else "")
    assert "top_processes" not in harness.system_snapshot()
    assert harness.system_snapshot(names=True)["top_processes"] == [
        {"name": "Runner.Worker", "cpu": 99.0}, {"name": "sshd-session", "cpu": 5.0}]


def test_torch_resize_preserves_batch_of_one():
    torch = pytest.importorskip("torch")
    from openpi_mac.image_tools import resize_with_pad_torch

    for shape in ((1, 100, 200, 3), (1, 3, 100, 200), (100, 200, 3)):
        x = torch.zeros(shape)
        y = resize_with_pad_torch(x, 224, 224)
        assert y.ndim == x.ndim
        assert y.shape == tuple(224 if n in (100, 200) else n for n in shape)


def test_ane_layernorm_low_variance():
    from openpi_mac.ane.export import EPS, LN_SCALE, SCALED_LN_EPS

    x = np.array([-0.001, 0.001], np.float32)
    scaled = x * LN_SCALE
    actual = scaled / np.sqrt(np.var(scaled) + float(SCALED_LN_EPS))
    effective_eps = float(SCALED_LN_EPS) / LN_SCALE**2
    assert effective_eps == pytest.approx(0.0001220703125)
    np.testing.assert_allclose(actual, x / np.sqrt(np.var(x) + effective_eps))
    assert np.max(np.abs(actual - x / np.sqrt(np.var(x) + EPS))) > 0.6


def test_fp16_siglip_casts_after_fp32_embeddings(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.siglip.check")
    from transformers import SiglipVisionConfig, SiglipVisionModel
    from openpi_mac.config import get_gemma_config
    from openpi_mac.torch_model import gemma_pytorch

    def tiny_model(config):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        return model

    def tiny_paligemma(config):
        model = tiny_model(config)
        vision = SiglipVisionConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                                    num_hidden_layers=1, image_size=14, patch_size=7)
        model.model.vision_tower = SiglipVisionModel(vision)
        return model

    monkeypatch.setattr(gemma_pytorch, "PaliGemmaForConditionalGeneration", tiny_paligemma)
    monkeypatch.setattr(gemma_pytorch, "GemmaForCausalLM", tiny_model)
    gemma = get_gemma_config("dummy")
    wrapped = gemma_pytorch.PaliGemmaWithExpertModel(gemma, gemma, precision="float16")
    vision = wrapped.paligemma.model.vision_tower
    assert vision.vision_model.embeddings.patch_embedding.weight.dtype == torch.float32
    with torch.inference_mode():
        out = vision(pixel_values=torch.zeros(1, 3, 14, 14)).last_hidden_state
    assert out.shape == (1, 4, 32) and torch.isfinite(out).all() and out.dtype == torch.float16
    with torch.inference_mode():
        assert vision.float()(pixel_values=torch.zeros(1, 3, 14, 14)).last_hidden_state.dtype == torch.float32


def test_ablation_hooks_follow_current_model_signatures():
    # Loading the script installs process-wide experimental forward methods.
    import subprocess

    program = """
import runpy
import mlx.core as mx
mx.set_default_device(mx.cpu)
runpy.run_path('scripts/bf16_ablate.py')
from openpi_mac.mlx_pi.model import Pi0, Prefix
from openpi_mac.mlx_pi.config import dummy_config
model = Pi0(dummy_config(dtype='float32'))
prefix = Prefix([mx.zeros((1,224,224,3))], [mx.array([True])], mx.ones((1,2), mx.int32), mx.ones((1,2), mx.bool_))
out = model.sample_actions(prefix, mx.zeros((1,32)), mx.zeros((1,8,32)), num_steps=1, dense=True)
assert out.shape == (1,8,32) and mx.all(mx.isfinite(out)).item()
"""
    subprocess.run([sys.executable, "-c", program], cwd=ROOT, check=True, timeout=30)


def test_fidelity_check_keeps_both_references(tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    import fidelity

    monkeypatch.setattr(fidelity, "OUT", tmp_path)
    monkeypatch.setattr(fidelity.harness, "environment", lambda: {"git_commit": "test"})
    reference = np.ones((1, 2, 8))
    for name in ("baseline", "torch_fp32"):
        np.save(tmp_path / f"{name}.npy", reference)
    monkeypatch.setattr(fidelity, "run_mlx", lambda args: -reference)
    monkeypatch.setattr(sys, "argv", ["fidelity.py", "check"])
    fidelity.main()
    result = json.loads((tmp_path / "fidelity.jsonl").read_text())
    for name in ("baseline", "torch_fp32"):
        np.testing.assert_array_equal(np.load(tmp_path / f"{name}.npy"), reference)
        assert result[f"vs_{name}"]["max_abs"] == 2
    assert isinstance(result["config"]["ane_model"], str)


def test_wilson_interval(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from libero_eval import wilson95
    assert wilson95(494, 500) == pytest.approx([0.97407, 0.99449], abs=0.0001)
    with pytest.raises(ValueError):
        wilson95(1, 0)


def test_rollout_log_counts_each_task(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    from libero_eval import parse_client_log

    parsed = parse_client_log("""Task: A
# episodes completed so far: 2
# successes: 1 (50%)
Current task success rate: 0.5
Task: B
# episodes completed so far: 4
# successes: 3 (75%)
Current task success rate: 1
Total success rate: 0.75
Total episodes: 4""")
    assert [(t["episodes"], t["successes"]) for t in parsed["tasks"]] == [(2, 1), (2, 2)]
    assert parsed["episodes"] == 4 and parsed["success_rate"] == 0.75
