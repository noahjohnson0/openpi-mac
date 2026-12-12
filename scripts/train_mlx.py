"""Fine-tune pi0.5 in MLX and export the resulting adapter for serving."""

from __future__ import annotations

import argparse
import dataclasses
import json
from itertools import islice
from pathlib import Path
import resource
import shutil
import tempfile
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from openpi_mac.mlx_pi.convert import load_pretrained, save_converted
from openpi_mac.mlx_pi.lora import load_adapter, merge_adapters, save_adapter
from openpi_mac.mlx_pi.train.data import BatchTransform, LeRobotDataset, prefetch, resolve_data_config, sample_batches
from openpi_mac.mlx_pi.train.stats import compute_stats, save_stats
from openpi_mac.mlx_pi.train.step import Schedule, Trainer, configure, flow_samples
from openpi_mac.serving.norm import load_norm_stats
from openpi_mac.serving.policy import find_norm_stats
from openpi_mac.tokenizer import PaligemmaTokenizer


GIB = 1024**3
VLM = "gemma_2b_lora"
EXPERT = "gemma_300m_lora"


def emit(record):
    print(json.dumps(record), flush=True)


def save_checkpoint(model, out, step, args, stats_path, serve):
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"step-{step:06d}"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp) / "checkpoint"
        staging.mkdir()
        save_adapter(model, staging / "adapter.safetensors", vlm=VLM, expert=EXPERT,
                     discrete_state_input=serve.discrete_state_input, training_config=serve.name)
        shutil.copyfile(stats_path, staging / "norm_stats.json")
        (staging / "run.json").write_text(json.dumps({**vars(args), "step": step}, indent=2, default=str) + "\n")
        staging.rename(target)
    emit({"checkpoint": str(target), "step": step})


def batches(dataset, indexes, transform, rng, micro_batch):
    for start in range(0, len(indexes), micro_batch):
        yield transform([dataset[int(index)] for index in indexes[start:start + micro_batch]], rng)


def validation_loss(model, dataset, indices, transform, micro_batch, seed):
    rng = np.random.default_rng(seed)
    key = mx.random.key(seed)
    total = 0.0
    for prefix, state, actions in batches(dataset, indices, transform, rng, micro_batch):
        key, sample_key = mx.random.split(key)
        noise, time = flow_samples(actions, sample_key)
        total += model.loss(prefix, state, actions, noise, time).item() * len(actions)
    return total / len(indices)


def training_layout(args, model, dataset, tokenizer):
    # The measured two-camera LIBERO layout. Keep full checkpointing for longer
    # tasks, other robots, larger explicit microbatches and unmeasured devices.
    if args.checkpoint is not None and args.micro_batch is not None:
        return
    info = mx.device_info()
    device = (info.get("device_name"), info.get("memory_size", 0) // GIB)
    measured = {("Apple M4 Max", 48): (8, "mlp"), ("Apple M5 Max", 128): (16, "none")}
    limit, scope = 8, "all"
    max_tokens = (32 // args.token_bucket) * args.token_bucket
    if (args.config == "pi05_libero" and model.dtype == mx.bfloat16 and device in measured
            and args.compile and not args.profile and args.bf16_gelu and args.packed_heads
            and all(tokenizer.tokenize(task)[1].sum() <= max_tokens for task in dataset.tasks.values())):
        limit, scope = measured[device]
        if args.freeze_vision:
            scope = "none"
    if args.micro_batch is None:
        args.micro_batch = min(limit, args.batch_size)
    if args.checkpoint is None:
        args.checkpoint = scope if args.micro_batch <= limit else "all"


def fit(args, cfg, dataset):
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch size must be positive")
    if args.micro_batch is not None and not 1 <= args.micro_batch <= args.batch_size:
        raise ValueError("require 1 <= micro-batch <= batch-size")
    if args.batch_size > len(dataset):
        raise ValueError(f"batch size {args.batch_size} exceeds {len(dataset)} samples")
    if args.token_bucket < 1:
        raise ValueError("token bucket must be positive")
    if args.max_token_len < 1 or args.validation_samples < 1:
        raise ValueError("token limit and validation sample count must be positive")
    if args.cache_gib < 0 or args.validate_every < 0 or args.save_every < 0:
        raise ValueError("cache size and validation and save intervals must be nonnegative")
    stats_path = find_norm_stats(args.norm_stats, cfg.serve.asset_id)
    stats = load_norm_stats(stats_path)
    mx.set_cache_limit(1024**3)
    model = load_pretrained(args.base, action_horizon=cfg.serve.action_horizon)
    tokenizer = PaligemmaTokenizer(args.max_token_len)
    training_layout(args, model, dataset, tokenizer)
    mx.random.seed(args.seed)
    configure(model, vlm=VLM, expert=EXPERT, checkpoint=args.checkpoint, freeze_vision=args.freeze_vision,
              bf16_gelu=args.bf16_gelu, packed_heads=args.packed_heads)
    if args.init_adapter is not None:
        load_adapter(model, args.init_adapter, install=False)
    model.cfg = dataclasses.replace(model.cfg, action_horizon=cfg.serve.action_horizon, max_token_len=args.max_token_len)
    trainable = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    if args.validate_every and not args.validation_episode:
        raise ValueError("--validate-every requires --validation-episode")
    transform = BatchTransform(cfg.serve, model.cfg, stats, augment=not args.no_augment,
                               token_bucket=args.token_bucket, tokenizer=tokenizer)
    validation = None
    if args.validation_episode:
        validation = LeRobotDataset(args.dataset, cfg, tasks=args.task, episodes=set(args.validation_episode),
                                    cache_gib=args.cache_gib)
        v_transform = BatchTransform(cfg.serve, model.cfg, stats, augment=False, tokenizer=transform.tokenizer)
        v_size = min(args.validation_samples, len(validation))
        v_indices = np.random.default_rng(args.seed + 1).choice(len(validation), v_size, replace=False)
    trainer = Trainer(model, Schedule(args.warmup_steps, args.peak_lr, args.decay_steps, args.end_lr),
                      compile=args.compile)
    rng = np.random.default_rng(args.seed)
    key = mx.random.key(args.seed)
    emit({"config": cfg.serve.name, "dtype": model.cfg.dtype, "horizon": model.cfg.action_horizon,
          "norm_stats_file": str(stats_path), "fit_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
          "frames": len(dataset), "episodes": len(dataset.episodes),
          "compiled": args.compile and not args.profile, "checkpoint": args.checkpoint,
          "bf16_gelu": args.bf16_gelu, "packed_heads": args.packed_heads,
          "prefetch": args.prefetch, "token_bucket": args.token_bucket, "freeze_vision": args.freeze_vision,
          "trainable_parameters": trainable, "batch_size": args.batch_size, "micro_batch": args.micro_batch,
          "validation_episodes": len(validation.episodes) if validation is not None else 0})

    def validate(step):
        if validation is not None:
            loss = validation_loss(model, validation, v_indices, v_transform, args.micro_batch, args.seed + 2)
            emit({"step": step, "validation_loss": loss, "validation_samples": len(v_indices)})

    validate(0)

    def prepared():
        steps = 0
        while steps < args.steps:
            for indices in sample_batches(len(dataset), args.batch_size, rng):
                for start in range(0, len(indices), args.micro_batch):
                    rows = indices[start:start + args.micro_batch]
                    yield transform.prepare([dataset[int(i)] for i in rows], rng)
                steps += 1
                if steps == args.steps:
                    return

    source = prepared()
    stream = prefetch(source) if args.prefetch else source

    def microbatches(shapes):
        for batch in islice(stream, micro_count):
            if args.log_shapes:
                pixels, _, tokens, masks, _, _ = batch
                shapes.append({"cameras": len(pixels), "image_shape": list(pixels[0].shape[1:]),
                               "token_bucket": tokens.shape[1], "prompt_tokens": masks.sum(axis=1).tolist()})
            yield transform.to_mlx(batch)

    micro_count = -(-args.batch_size // args.micro_batch)
    for step in range(1, args.steps + 1):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        key, step_key = mx.random.split(key)
        shapes = []
        result = trainer.step(microbatches(shapes), step_key, profile=args.profile,
                              batch_size=args.batch_size)
        seconds = time.perf_counter() - t0
        if args.log_shapes:
            result["microbatches"] = shapes
        emit({**result, "step": step, "seconds": seconds, "steps_per_s": 1 / seconds,
              "samples_per_s": args.batch_size / seconds, "mlx_peak_gib": mx.get_peak_memory() / GIB,
              "mlx_cache_gib": mx.get_cache_memory() / GIB,
              "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB})
        if args.validate_every and (step % args.validate_every == 0 or step == args.steps):
            validate(step)
        if args.out and (step == args.steps or (args.save_every and step % args.save_every == 0)):
            save_checkpoint(model, args.out, step, args, stats_path, cfg.serve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="train or measure full updates without saving")
    norm = commands.add_parser("norm", help="compute openpi-format normalization statistics")
    for cmd in (train, norm):
        cmd.add_argument("--dataset", type=Path, required=True)
        cmd.add_argument("--config", default="pi05_libero", help="built-in config or module:DataConfig")
        cmd.add_argument("--task", action="append", default=[], help="filter by exact task string, repeatable")
        cmd.add_argument("--episode", type=int, action="append", help="include only this episode, repeatable")
        cmd.add_argument("--validation-episode", type=int, action="append", default=[],
                         help="exclude this episode from training and normalization, repeatable")
        cmd.add_argument("--batch-size", type=int, default=32 if cmd is train else 256)
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--cache-gib", type=float, default=1)
    norm.add_argument("--out", type=Path, required=True, help="path to output norm_stats.json")
    norm.add_argument("--max-frames", type=int)
    train.add_argument("--base", type=Path, required=True)
    train.add_argument("--norm-stats", type=Path, required=True)
    train.add_argument("--init-adapter", type=Path, help="start from trained adapter weights with a fresh optimizer")
    train.add_argument("--out", type=Path, help="save adapter and normalization stats here")
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--micro-batch", type=int, help="examples per gradient evaluation (automatic by default)")
    train.add_argument("--max-token-len", type=int, default=200)
    train.add_argument("--save-every", type=int, default=0)
    train.add_argument("--validate-every", type=int, default=0)
    train.add_argument("--validation-samples", type=int, default=32)
    group = train.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", choices=("all", "prefix", "vlm", "vision", "mlp", "none"),
                       help="activation checkpoint scope (automatic by default)")
    group.add_argument("--no-checkpoint", dest="checkpoint", action="store_const", const="none")
    train.add_argument("--packed-heads", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--bf16-gelu", action=argparse.BooleanOptionalAction, default=True,
                       help="compute vision GELU in the training activation dtype")
    train.add_argument("--token-bucket", type=int, default=16, help="round token length up to this multiple")
    train.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--freeze-vision", action="store_true")
    train.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--profile", action="store_true", help="synchronize and time eager update phases")
    train.add_argument("--log-shapes", action="store_true", help="record camera and token shapes per microbatch")
    train.add_argument("--no-augment", action="store_true")
    defaults = Schedule()
    train.add_argument("--warmup-steps", type=int, default=defaults.warmup)
    train.add_argument("--peak-lr", type=float, default=defaults.peak)
    train.add_argument("--decay-steps", type=int, default=defaults.decay)
    train.add_argument("--end-lr", type=float, default=defaults.end)
    merge = commands.add_parser("merge", help="export a standard MLX checkpoint")
    merge.add_argument("--base", type=Path, required=True)
    merge.add_argument("--adapter", type=Path, required=True)
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("--config", default="pi05_libero", help="built-in config or module:DataConfig")
    args = parser.parse_args()
    cfg = resolve_data_config(args.config)
    if args.command == "merge":
        adapter = args.adapter.expanduser()
        source = adapter if adapter.is_dir() else adapter.parent
        stats = find_norm_stats(source, cfg.serve.asset_id)
        out = args.out.expanduser()
        if out.exists():
            raise FileExistsError(out)
        model = load_pretrained(args.base, action_horizon=cfg.serve.action_horizon)
        load_adapter(model, adapter)
        merge_adapters(model)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            staging = Path(tmp) / "checkpoint"
            save_converted(model, staging)
            shutil.copyfile(stats, staging / "norm_stats.json")
            staging.rename(out)
        return

    args.dataset = args.dataset.expanduser()
    args.out = args.out.expanduser() if args.out else None
    excluded = set(args.validation_episode)
    available = set(args.episode) if args.episode else None
    if available is not None:
        available -= excluded
    dataset = LeRobotDataset(args.dataset, cfg, tasks=args.task, episodes=available, exclude=excluded,
                             cache_gib=args.cache_gib)
    if args.command == "norm":
        save_stats(args.out, compute_stats(dataset, args.batch_size, max_frames=args.max_frames, seed=args.seed))
        emit({"frames": len(dataset), "episodes": len(dataset.episodes), "norm_stats": str(args.out)})
    else:
        args.norm_stats = args.norm_stats.expanduser()
        fit(args, cfg, dataset)


if __name__ == "__main__":
    main()
