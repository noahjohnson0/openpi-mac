"""Calibrate on LIBERO episodes and score held-out actions with shared observations and noise."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import statistics

import mlx.core as mx
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

import harness
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.parity import metrics
from openpi_mac.mlx_pi.prefill_quant import add_prefill_quant_args
from openpi_mac.mlx_pi.prefill_quant import observe_prefill
from openpi_mac.mlx_pi.runtime import Policy, PolicyConfig, fuse_projections, kn_layout
from openpi_mac.sample import CAMERAS, PROMPT, fixed_inputs
from openpi_mac.serving.norm import load_norm_stats, normalize


def _decode(cell):
    with Image.open(io.BytesIO(cell["bytes"])) as im:
        return np.asarray(im.convert("RGB"))


def libero_samples(dataset: Path, stats: Path, split: str, horizon: int, episode_ids: list[int] | None = None):
    all_paths = sorted(dataset.glob("data/chunk-*/episode_*.parquet"))
    if episode_ids is None:
        if len(all_paths) < 4:
            raise ValueError("need at least four LIBERO parquet episodes")
        # Entire episodes stay in one partition. Spread selection throughout the dataset.
        paths = [p for i, p in enumerate(all_paths) if (i % 4 == 0) == (split == "held-out")]
        count = min(len(paths), 12)
        paths = [paths[i * len(paths) // count] for i in range(count)]
    else:
        by_episode = {int(p.stem.removeprefix("episode_")): p for p in all_paths}
        missing = set(episode_ids) - by_episode.keys()
        if missing:
            raise ValueError(f"missing LIBERO parquet episodes: {sorted(missing)}")
        paths = [by_episode[i] for i in episode_ids]
    tasks = {item["task_index"]: item["task"] for item in
             map(json.loads, (dataset / "meta/tasks.jsonl").read_text().splitlines())}
    state_stats = load_norm_stats(stats)["state"]
    for path in paths:
        table = pq.read_table(path, columns=["image", "wrist_image", "state", "task_index", "episode_index", "frame_index"])
        for offset in (0, len(table) // 2, len(table) - 1):
            row = table.slice(offset, 1).to_pylist()[0]
            images = dict(zip(CAMERAS, (_decode(row["image"]), _decode(row["wrist_image"]))))
            state = normalize(np.asarray(row["state"], dtype=np.float32), state_stats, True)
            episode, frame = row["episode_index"], row["frame_index"]
            noise = np.random.default_rng([episode, frame]).standard_normal((1, horizon, 32), dtype=np.float32)
            yield f"{episode}/{frame}", images, tasks[row["task_index"]], state, noise


def _samples(args):
    if args.synthetic:
        images, state, noise = fixed_inputs(cams=args.cams, action_horizon=args.horizon)
        return [("fixed/0", images, PROMPT, state, noise)]
    return list(libero_samples(args.dataset, args.stats, "calibration" if args.mode == "calibrate" else "held-out",
                               args.horizon, args.episodes))


def _summarize(actions, reference, ids):
    errors = [metrics(a, b) for a, b in zip(actions, reference, strict=True)]
    worst = max(range(len(errors)), key=lambda i: errors[i]["rel_rms"])
    return {"aggregate": metrics(actions, reference),
            "mean_rel_rms": statistics.fmean(e["rel_rms"] for e in errors),
            "worst_rel_rms": errors[worst]["rel_rms"],
            "worst_sample": {"id": ids[worst], "reference_rms": float(np.sqrt(np.mean(reference[worst] ** 2))),
                             **errors[worst]},
            "mean_cosine": statistics.fmean(e["cos"] for e in errors),
            "min_cosine": min(e["cos"] for e in errors)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["calibrate", "reference", "check"])
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--episodes", nargs="+", type=int, help="exact calibration or hold-out episode IDs")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="FP32 reference generated from the same samples")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cams", type=int, choices=[2, 3], default=2)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--name", default="bf16")
    ap.add_argument("--split-kv", action="store_true")
    ap.add_argument("--fuse-vlm", action="store_true")
    add_prefill_quant_args(ap)
    args = ap.parse_args()
    if args.synthetic and args.mode == "calibrate":
        ap.error("calibration requires real LIBERO episodes")
    if not args.synthetic and (args.dataset is None or args.stats is None):
        ap.error("LIBERO samples require --dataset and --stats")
    if args.mode == "reference" and os.environ.get("MLX_ENABLE_TF32") != "0":
        ap.error("set MLX_ENABLE_TF32=0 for the FP32 reference")
    samples = _samples(args)
    model = load_pretrained(args.checkpoint, dtype="float32" if args.mode == "reference" else "bfloat16",
                            action_horizon=args.horizon)
    cfg = PolicyConfig(
        token_bucket=0, discrete_state_input=args.synthetic and args.horizon != 10,
        compile=args.mode != "calibrate",
    )
    ids = [s[0] for s in samples]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "calibrate":
        with observe_prefill(model) as observers:
            policy = Policy(model, cfg=dataclasses.replace(cfg, fused_vlm_norm=True, siglip_pad_heads=True,
                                                            siglip_gelu_fp32=False))
            for _, images, prompt, state, _ in samples:
                pixels, tokens, mask, _, _ = policy.prepare(images, prompt, state)
                mx.eval(policy._prefill(pixels, tokens, mask), [site.maximum for site in observers.values()])
            mx.save_safetensors(str(args.out), {p: site.maximum for p, site in observers.items()},
                                metadata={"samples": json.dumps(ids), "checkpoint": args.checkpoint.name})
            print(json.dumps({"sites": len(observers), "samples": ids}))
        return
    if args.mode == "reference":
        if model.dtype != mx.float32:
            ap.error("the reference requires a source FP32 checkpoint")
        policy = Policy(model, cfg=cfg)
        actions = np.stack([policy(im, prompt, st, noise) for _, im, prompt, st, noise in samples])
        np.savez(args.out, actions=actions, ids=ids)
        return

    fuse_projections(model, parts=("expert",))
    kn_layout(model, parts=("vlm",))
    tuned = dataclasses.replace(cfg, fused_vlm_norm=True, fused_expert_residual=True, evaluation="overlap",
                                siglip_pad_heads=True, siglip_gelu_fp32=False, expert_attention="packed")
    baseline = Policy(model, cfg=tuned)
    plain = np.stack([baseline(im, prompt, st, nz) for _, im, prompt, st, nz in samples])
    # Quantization replaces the original projection weights, so reload the checkpoint.
    model = load_pretrained(args.checkpoint, dtype="bfloat16", action_horizon=args.horizon)
    fuse_projections(model, parts=("expert",))
    if args.fuse_vlm:
        fuse_projections(model, parts=("vlm",))
    if args.prefill_quant is None:
        kn_layout(model, parts=("vlm",))
    variant = Policy(model, cfg=dataclasses.replace(
        tuned, prefill_quant=args.prefill_quant, prefill_calibration=args.prefill_calibration,
        smooth_alpha=args.smooth_alpha, expert_attention="split-kv" if args.split_kv else "packed",
    ))
    actions = np.stack([variant(im, prompt, st, nz) for _, im, prompt, st, nz in samples])
    dims = 32 if args.synthetic else 7
    record = {"name": args.name, "sample_ids": ids, "dims": dims, "cams": args.cams, "horizon": args.horizon,
              "checkpoint": str(args.checkpoint), "reference_sha256": (
                  hashlib.sha256(args.reference.read_bytes()).hexdigest() if args.reference else None),
              "noise_seed": 0 if args.synthetic else "episode_index, frame_index",
              "policy": dataclasses.asdict(variant.cfg), "fuse_vlm": args.fuse_vlm, "env": harness.environment(),
              "vs_bf16": _summarize(actions[..., :dims], plain[..., :dims], ids)}
    if args.prefill_calibration:
        record["calibration_sha256"] = hashlib.sha256(Path(args.prefill_calibration).read_bytes()).hexdigest()
    if args.reference:
        with np.load(args.reference) as ref:
            np.testing.assert_array_equal(ref["ids"], ids)
            truth = ref["actions"][..., :dims]
        record["vs_fp32"] = _summarize(actions[..., :dims], truth, ids)
        record["bf16_vs_fp32"] = _summarize(plain[..., :dims], truth, ids)
    with args.out.open("a") as file:
        file.write(harness.redact(json.dumps(record)) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
