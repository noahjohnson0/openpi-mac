"""Training checkpoints, frozen leaves, and LeRobot input boundaries."""

import dataclasses
import io
import json

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
from PIL import Image
import pytest

from openpi_mac.mlx_pi.config import dummy_config
from openpi_mac.mlx_pi.lora import merge_adapters, save_adapter
from openpi_mac.mlx_pi.model import Pi0, Prefix
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig
from openpi_mac.mlx_pi.train.data import BatchTransform, DATA_CONFIGS, LeRobotDataset, prefetch
from openpi_mac.mlx_pi.train.stats import compute_stats
from openpi_mac.mlx_pi.train.step import Schedule, Trainer, configure


class Tokenizer:
    def tokenize(self, prompt, state=None):
        self.state = state
        return np.array([1, len(prompt), 0]), np.array([True, True, False])


def test_update_freezes_backbone_and_serves_merged_and_unmerged(tmp_path):
    cfg = dummy_config(dtype="float32")
    cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, image_size=28))
    mx.random.seed(0)
    model = Pi0(cfg)
    original = list(tree_flatten(model.parameters()))
    variants = {"vlm": "gemma_2b_lora", "expert": "gemma_300m_lora"}
    configure(model, **variants)
    frozen = model.vlm.layers[0].self_attn.k_proj.weight
    vision_before = model.vision.projector.weight
    p = Prefix([mx.random.uniform(-1, 1, shape=(2, 28, 28, 3))], [mx.array([True, True])],
               mx.array([[1, 2], [3, 4]]), mx.ones((2, 2), dtype=mx.bool_))
    action = mx.zeros((2, cfg.action_horizon, cfg.action_dim))
    state = mx.zeros((2, cfg.action_dim))
    loss = Trainer(model).step([(p, state, action), (p, state, action)], mx.random.key(10))
    assert loss["samples"] == 4 and np.isfinite(loss["grad_norm"])
    assert mx.array_equal(frozen, model.vlm.layers[0].self_attn.k_proj.weight).item()
    assert not mx.array_equal(vision_before, model.vision.projector.weight).item()
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert all(p.dtype == mx.float32 for p in trainable.values())
    assert all("lora_" in key for key in trainable if key.startswith(("vlm.", "expert.")))
    path = tmp_path / "adapter.safetensors"
    save_adapter(model, path, **variants, discrete_state_input=False)

    # Use a direct prefix for the tiny vision resolution. Policy constructs the
    # model with the same unmerged checkpoint path used in serving.
    noise = mx.random.normal(action.shape)
    model.eval()
    ref = np.array(model.sample_actions(p, state, noise, num_steps=2))
    base = Pi0(dataclasses.replace(cfg, action_horizon=2))
    base.load_weights(original)
    pol = Policy(base, Tokenizer(), PolicyConfig(num_steps=2, compile=False), adapter=path)
    assert pol.cfg.discrete_state_input is False
    assert pol.model.cfg.action_horizon == cfg.action_horizon
    unmerged = np.array(pol.model.sample_actions(p, state, noise, num_steps=2))
    np.testing.assert_array_equal(unmerged, ref)
    merge_adapters(base)
    assert all("lora_" not in key for key, _ in tree_flatten(base.parameters()))
    merged = np.array(base.sample_actions(p, state, noise, num_steps=2))
    np.testing.assert_allclose(merged, unmerged, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("v3", [False, True], ids=["v2-images", "v3-video"])
def test_lerobot_chunks_prompts_and_stats(tmp_path, v3):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = tmp_path / "meta"
    meta.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    file = tmp_path / "data/0.parquet"
    info = {
        "codebase_version": "v3.0" if v3 else "v2.0",
        "data_path": "data/{file_index}.parquet" if v3 else "data/{episode_index}.parquet",
        "video_path": "{video_key}.mp4",
        "fps": 10,
        "chunks_size": 1000,
        "features": {"image": {"dtype": "video" if v3 else "image"}, "wrist_image": {"dtype": "image"}},
    }
    (meta / "info.json").write_text(json.dumps(info))
    eps = [{"episode_index": i, "length": 2, "tasks": [task]}
           for i, task in enumerate(("fold towel", "open drawer"))]
    tasks = [{"task_index": i, "task": e["tasks"][0]} for i, e in enumerate(eps)]
    if v3:
        av = pytest.importorskip("av")
        with av.open(str(tmp_path / "image.mp4"), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
            for gray in (32, 64, 128, 192):
                frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), gray, np.uint8), format="rgb24")
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        for i, e in enumerate(eps):
            e.update({"data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": 20 + i * 2,
                      "videos/image/chunk_index": 0, "videos/image/file_index": 0,
                      "videos/image/from_timestamp": i * 0.2})
        (meta / "episodes").mkdir()
        pq.write_table(pa.Table.from_pylist(eps), meta / "episodes/0.parquet")
        pq.write_table(pa.Table.from_pylist(tasks), meta / "tasks.parquet")
    else:
        for name, values in (("episodes", eps), ("tasks", tasks)):
            (meta / f"{name}.jsonl").write_text("\n".join(map(json.dumps, values)))
    png = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 72, np.uint8)).save(png, format="PNG")
    rows = [{"task_index": i // 2, "index": 20 + i, "timestamp": (i % 2) / 10,
             "state": [float(i), float(i + 1)], "actions": [float(i), 2.0],
             "wrist_image": {"bytes": png.getvalue(), "path": None}} for i in range(4)]
    if v3:
        pq.write_table(pa.Table.from_pylist(rows), file)
    else:
        for row in rows:
            row["image"] = row["wrist_image"]
        for i in range(2):
            pq.write_table(pa.Table.from_pylist(rows[2 * i:2 * i + 2]), data / f"{i}.parquet")

    cfg = DATA_CONFIGS["pi05_libero"]
    cfg = dataclasses.replace(cfg, serve=dataclasses.replace(cfg.serve, action_horizon=3, discrete_state_input=True))
    dataset = LeRobotDataset(tmp_path, cfg)
    assert len(dataset) == 4
    np.testing.assert_array_equal(dataset[0][2][:, 0], [0, 1, 1])
    np.testing.assert_array_equal(dataset[1][2][:, 0], [1, 1, 1])
    cameras, state, actions, prompt = dataset[2]
    assert prompt == "open drawer"
    assert abs(float(cameras["base_0_rgb"].mean()) - (128 if v3 else 72)) < 3
    np.testing.assert_array_equal(actions[:, 0], [2, 3, 3])
    stats = compute_stats(dataset, 2)
    np.testing.assert_allclose(stats["state"].mean, [1.5, 2.5])
    np.testing.assert_allclose(stats["actions"].mean, [11 / 6, 2])
    tok = Tokenizer()
    transform = BatchTransform(cfg.serve, dummy_config(), stats, augment=False, tokenizer=tok)
    prefix, packed_state, packed_actions = transform([(cameras, state, actions, prompt)], np.random.default_rng(1))
    assert len(prefix.images) == 2 and prefix.tokens.shape == (1, 2)
    bucketed = BatchTransform(cfg.serve, dummy_config(), stats, augment=False, tokenizer=tok, token_bucket=16)
    samples = [(cameras, state, actions, prompt)]
    cpu_batches = (bucketed.prepare(samples, np.random.default_rng(seed)) for seed in [1, 2])
    first, second = prefetch(cpu_batches)
    padded, _, padded_actions = bucketed.to_mlx(first)
    np.testing.assert_array_equal(first[-1], second[-1])
    np.testing.assert_array_equal(padded.token_mask, [[True, True, False]])
    np.testing.assert_array_equal(padded.tokens[:, :2], prefix.tokens)
    np.testing.assert_array_equal(padded_actions, packed_actions)
    assert tok.state.shape == (2,)
    assert packed_state.shape == (1, 32) and packed_actions.shape == (1, 3, 32)
    assert (np.array(packed_actions)[..., 2:] == 0).all()


@pytest.mark.parametrize("micro_sizes", [(2,), (2, 1)])
def test_compiled_adamw_matches_eager_and_rejects_nonfinite(micro_sizes):
    cfg = dummy_config(dtype="float32")
    cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, image_size=28))
    trainers = []
    for compiled in (False, True):
        mx.random.seed(14)
        model = Pi0(cfg)
        configure(model, vlm="gemma_2b_lora", expert="gemma_300m_lora", checkpoint="vlm", freeze_vision=True)
        trainers.append(Trainer(model, Schedule(warmup=0, peak=1e-4), compile=compiled))

    def batch(n):
        prefix = Prefix([mx.random.uniform(-1, 1, shape=(n, 28, 28, 3))], [mx.ones((n,), dtype=mx.bool_)],
                        mx.arange(2 * n).reshape(n, 2), mx.ones((n, 2), dtype=mx.bool_))
        return prefix, mx.random.normal((n, cfg.action_dim)), mx.random.normal((n, cfg.action_horizon, cfg.action_dim))

    initial = dict(tree_flatten(trainers[0].model.trainable_parameters()))
    batches = list(map(batch, micro_sizes))
    for i in range(2):
        key = mx.random.key(i)
        ref, got = (t.step(batches, key, batch_size=sum(micro_sizes)) for t in trainers)
        np.testing.assert_allclose([got["loss"], got["grad_norm"]], [ref["loss"], ref["grad_norm"]], rtol=2e-5)
        assert ref["lr"] == got["lr"]
    # Adam's first update is sensitive to near-zero gradients. Compare the
    # actual parameter displacement, so the starting weights cannot hide drift.
    change_squared = error_squared = 0.0
    for (k, ref), (name, got) in zip(*(tree_flatten(t.model.trainable_parameters()) for t in trainers), strict=True):
        assert name == k
        change_squared += mx.square(ref - initial[k]).sum().item()
        error_squared += mx.square(ref - got).sum().item()
        np.testing.assert_allclose(np.array(got), np.array(ref), atol=1e-5, rtol=2e-5, err_msg=k)
    assert error_squared < (0.003 ** 2) * change_squared
    for (k, ref), (name, got) in zip(*(tree_flatten(t.optimizer.state) for t in trainers), strict=True):
        assert name == k
        np.testing.assert_allclose(np.array(got), np.array(ref), atol=2e-7, rtol=3e-5, err_msg=k)

    trainer = trainers[1]
    old_params = dict(tree_flatten(trainer.model.trainable_parameters()))
    prefix, state, actions = batches[0]
    with pytest.raises(FloatingPointError):
        trainer.step([(prefix, state, actions + float("nan"))], key, batch_size=len(actions))
    assert trainer.optimizer.step.item() == 2
    for k, value in tree_flatten(trainer.model.trainable_parameters()):
        assert mx.array_equal(value, old_params[k]).item()


def test_exported_towel_dataset(tmp_path):
    from pathlib import Path
    import runpy

    pytest.importorskip("pyarrow")
    export = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/export_towel.py"))["export"]
    cfg = DATA_CONFIGS["towel_fold"]
    files = []
    for i in range(2):
        path = tmp_path / f"episode_{i}.npz"
        state = (np.arange(42, dtype=np.float32).reshape(3, 14) + 100 * i) / 100
        action = state + 0.25
        images = np.zeros((3, 224, 224, 3), np.uint8)
        np.savez(path, state=state, action=action, high=images, left_wrist=images + 1, right_wrist=images + 2)
        files.append(path)
    export(files, tmp_path / "towel")
    dataset = LeRobotDataset(tmp_path / "towel", cfg)
    cams, state, delta, prompt = dataset[1]
    assert prompt == cfg.serve.default_prompt and len(dataset) == 6
    assert [int(im[0, 0, 0]) for im in cams.values()] == [0, 1, 2]
    assert state.shape == (14,) and delta.shape == (20, 14)
    with np.load(files[0]) as raw:
        target = raw["action"][[1] + [2] * 19]
    np.testing.assert_allclose(cfg.serve.outputs(delta, state), target, atol=1e-7)
    np.testing.assert_array_equal(delta[:, [6, 13]], target[:, [6, 13]])
    np.testing.assert_allclose(delta[:, 7:13], target[:, 7:13] - state[7:13])
    stats = compute_stats(dataset, 1)
    assert stats["actions"].mean.shape == stats["state"].mean.shape == (14,)
