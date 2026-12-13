"""Time official openpi (JAX) pi0.5 LoRA training updates on a towel LeRobot export.

Runs inside an openpi checkout's environment (see setup.sh) on one CUDA GPU. The config
mirrors openpi-mac's towel_fold LoRA run as far as openpi's TrainConfig allows: pi0.5 base,
gemma_2b_lora + gemma_300m_lora with openpi's own LoRA freeze filter, three 224 px cameras,
horizon 20, bf16 activations, AdamW and the same short LR schedule. The update loop is
scripts/train.py's (same init_train_state, train_step, jit shardings and donation, and the
next batch is fetched while the step runs); this script only adds a device sync and a timer
per update. Each update's time runs from the previous update's synchronized completion to
its own, so it includes any wait for the data loader. Warmup updates (including
compilation) are excluded from the means.

    cd openpi && XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 .venv/bin/python train_updates_openpi.py \
        --repo-id local/towel --assets ASSETS --batch-size 8 --records out.jsonl --host-manifest host.json
"""

import argparse
import dataclasses
import datetime
import functools
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
import traceback

TASK = "fold the towel in four"
CAMERAS = {"cam_high": "observation.images.high", "cam_left_wrist": "observation.images.left_wrist",
           "cam_right_wrist": "observation.images.right_wrist"}
SMI_FIELDS = ["utilization.gpu", "power.draw", "memory.used", "clocks.sm", "temperature.gpu"]


def build_config(args, steps):
    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as _config
    import openpi.training.optimizer as _optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as _transforms

    model = pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
                                 action_horizon=args.horizon, max_token_len=args.max_token_len)
    repack = _transforms.Group(inputs=[_transforms.RepackTransform(
        {"images": CAMERAS, "state": "observation.state", "actions": "action", "prompt": "prompt"})])
    data = _config.LeRobotAlohaDataConfig(
        repo_id=args.repo_id,
        assets=_config.AssetsConfig(assets_dir=str(args.assets), asset_id="towel"),
        base_config=_config.DataConfig(prompt_from_task=True),
        # The export stores joints in the robot's own convention, as openpi-mac's towel_fold expects.
        adapt_to_pi=False,
        repack_transforms=repack,
    )
    return _config.TrainConfig(
        name="pi05_towel_lora_bench", exp_name=f"bench_b{args.batch_size}", model=model, data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=5, peak_lr=5e-5, decay_steps=35, decay_lr=2e-5),
        freeze_filter=model.get_freeze_filter(), ema_decay=None, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed, num_train_steps=steps, wandb_enabled=False,
        checkpoint_base_dir=str(args.scratch / "checkpoints"), assets_base_dir=str(args.scratch / "assets"),
    )


def ensure_norm_stats(config, args):
    """Compute quantile norm stats with openpi's own script functions over every frame."""
    import numpy as np

    import openpi.shared.normalize as normalize

    out = args.assets / "towel"
    if (out / "norm_stats.json").exists():
        return out / "norm_stats.json"
    sys.path.insert(0, str(Path("scripts").resolve()))
    import compute_norm_stats

    data_config = config.data.create(config.assets_dirs, config.model)
    loader, _ = compute_norm_stats.create_torch_dataloader(
        data_config, config.model.action_horizon, 1, config.model, args.num_workers, None)
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for batch in loader:
        for k in stats:
            stats[k].update(np.asarray(batch[k]))
    normalize.save(out, {k: s.get_statistics() for k, s in stats.items()})
    return out / "norm_stats.json"


class GpuSampler:
    """nvidia-smi samples with local perf_counter stamps."""

    def __init__(self, period_ms=250):
        self.period_ms = period_ms
        self.samples = []
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits",
                 f"-lms={period_ms}"], stdout=subprocess.PIPE, text=True)
        except OSError:
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                values = [float(v) for v in line.split(",")]
                if len(values) == len(SMI_FIELDS) and all(map(math.isfinite, values)):
                    self.samples.append((time.perf_counter(), values))
            except ValueError:
                pass

    def stop(self):
        """A failed sampler must not prevent publication of the training attempt."""
        if self.proc is None:
            return False
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
            self.thread.join(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return not self.thread.is_alive()

    def summary(self, start, end):
        samples = [(t, v) for t, v in self.samples if start <= t <= end]
        if not samples:
            return {"samples": 0, "coverage_ok": False, "period_ms": self.period_ms}
        timestamps, rows = zip(*samples)
        max_gap_ms = 1000 * max(b - a for a, b in zip((start, *timestamps), (*timestamps, end)))
        expected = (end - start) * 1000 / self.period_ms
        # Allow jitter and isolated missed polls, but reject a sparse or interrupted stream.
        coverage = len(rows) >= 0.9 * expected and max_gap_ms <= 3 * self.period_ms
        cols = list(zip(*rows))
        mean = lambda c: sum(c) / len(c)  # noqa: E731
        return {"samples": len(rows), "period_ms": self.period_ms, "max_gap_ms": max_gap_ms, "coverage_ok": coverage,
                "gpu_util_pct_mean": mean(cols[0]), "gpu_util_pct_min": min(cols[0]),
                "power_w_mean": mean(cols[1]), "power_w_max": max(cols[1]),
                "memory_used_mib_max": max(cols[2]), "sm_clock_mhz_mean": mean(cols[3]),
                "temperature_c_max": max(cols[4])}


def smi(*query):
    return subprocess.run(["nvidia-smi", *query], capture_output=True, text=True, check=True, timeout=10).stdout.strip()


def snapshot(*, before_updates=False):
    try:
        return system_snapshot(before_updates=before_updates)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "telemetry_error": type(exc).__name__, "contended": True,
                "contention_reasons": ["system snapshot unavailable"]}


def system_snapshot(*, before_updates):
    """Contention check: other GPU compute processes, GPU utilization and CPU use outside this process tree."""
    import psutil

    me = psutil.Process()
    mine = {me.pid, *(c.pid for c in me.children(recursive=True))}
    procs = [p for p in psutil.process_iter() if p.pid not in mine]
    for p in procs:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    total = psutil.cpu_percent(1.0)
    other = 0.0
    for p in procs:
        try:
            other += p.cpu_percent(None)
        except psutil.Error:
            pass
    other_pct = other / psutil.cpu_count()
    apps = [line for line in smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines()
            if line.strip() and int(line) not in mine]
    util = float(smi("--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"))
    if not 0 <= util <= 100:
        raise ValueError("invalid GPU utilization")
    reasons = []
    if before_updates and util > 5:
        reasons.append(f"GPU busy before training ({util:.0f}%)")
    if other_pct > 10:
        reasons.append(f"other processes use {other_pct:.0f}% CPU")
    if apps:
        reasons.append(f"{len(apps)} other GPU compute process(es)")
    return {"time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "cpu_total_pct": total,
            "other_cpu_pct": round(other_pct, 1), "other_gpu_apps": len(apps), "gpu_util_pct": util,
            "gpu_state": smi("--query-gpu=temperature.gpu,clocks.sm,power.draw,pstate,memory.used",
                             "--format=csv,noheader"),
            "contended": bool(reasons), "contention_reasons": reasons}


def public_host_manifest(path):
    manifest = json.loads(path.read_text())
    fields = (
        "provider", "gpu_name", "num_gpus", "gpu_ram", "gpu_mem_bw", "driver_version", "cpu_name",
        "cpu_cores_effective", "cpu_ram", "pcie_bw", "pci_gen", "gpu_lanes", "os_version", "dph_total",
    )
    public = {key: manifest[key] for key in fields if key in manifest}
    image = manifest.get("container_image", manifest.get("image_uuid"))
    if isinstance(image, str) and re.fullmatch(r"nvidia/cuda:[A-Za-z0-9_.-]+(?:@sha256:[a-f0-9]{64})?", image):
        public["container_image"] = image
    return public


def cuda_version(banner):
    match = re.search(r"\bCUDA (?:UMD )?Version:\s*(\d+(?:\.\d+)+)(?=\s|\||$)", banner)
    return match.group(1) if match else None


def environment(args):
    import jax

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    def identity_query(*args):
        try:
            return smi(*args)
        except (OSError, subprocess.SubprocessError):
            return None

    head = identity_query() or ""
    gpu = identity_query("--query-gpu=name,driver_version,memory.total,power.limit,pcie.link.gen.max,pcie.link.width.max",
                         "--format=csv,noheader")
    cuda = cuda_version(head)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    mem_kb = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal")))
    st = os.statvfs(".")
    return {
        # openpi-mac revision holding this script; the box runs a copy, identified by its digest.
        "git_commit": args.source_commit, "script_sha256": digest(Path(__file__)),
        "openpi_git_commit": rev, "openpi_git_dirty": dirty, "gpu": gpu, "driver_cuda_version": cuda,
        "jax_devices": [str(d) for d in jax.devices()],
        "cpu": cpu, "cpus_available": len(os.sched_getaffinity(0)), "mem_gib": round(mem_kb / 2**20, 1),
        "disk_gib": round(st.f_blocks * st.f_frsize / 2**30, 1), "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {n: version(n) for n in ["jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "flax",
                                              "optax", "orbax-checkpoint", "numpy", "torch", "lerobot",
                                              "nvidia-cudnn-cu12", "nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"]},
        "env": {k: os.environ.get(k) for k in ["XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE",
                                                "XLA_FLAGS", "JAX_PLATFORMS"]},
        "host_manifest": public_host_manifest(args.host_manifest) if args.host_manifest else None,
    }


def tree_digest(root: Path):
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(root)).encode())
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args, config, gpu):
    import jax
    import numpy as np

    import openpi.training.data_loader as _data_loader
    import openpi.training.sharding as sharding

    sys.path.insert(0, str(Path("scripts").resolve()))
    import train as _train

    count = args.warmup + args.iters
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    data_iter = iter(loader)
    batch = next(data_iter)
    state, state_sharding = _train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    trainable = sum(x.size for x in jax.tree.leaves(state.params.filter(config.trainable_filter)))
    total_params = sum(x.size for x in jax.tree.leaves(state.params))
    step_fn = jax.jit(functools.partial(_train.train_step, config),
                      in_shardings=(replicated, state_sharding, data_sharding),
                      out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    shapes = {k: list(v.shape) for k, v in batch[0].images.items()}
    events, masks = [], []
    prev = time.perf_counter()
    timed_start = None
    for step in range(count):
        if step == args.warmup:
            timed_start = prev
        masks.append(batch[0].tokenized_prompt_mask)
        with sharding.set_mesh(mesh):
            state, info = step_fn(train_rng, state, batch)
        t0 = time.perf_counter()
        batch = next(data_iter)
        fetch = time.perf_counter() - t0
        jax.block_until_ready((state, info))
        now = time.perf_counter()
        info = jax.device_get(info)
        events.append({"step": step + 1, "seconds": now - prev, "next_batch_seconds": fetch,
                       "loss": float(info["loss"]), "grad_norm": float(info["grad_norm"]),
                       "samples": config.batch_size})
        print(json.dumps(events[-1]), flush=True)
        prev = now
    timed_end = prev
    mem = jax.local_devices()[0].memory_stats() or {}
    tokens = sorted({int(n) for m in masks for n in np.asarray(m).sum(-1)})
    timed = events[args.warmup:]
    elapsed = sum(e["seconds"] for e in timed)
    return {
        "mean_seconds_per_update": elapsed / len(timed),
        "median_seconds_per_update": float(np.median([e["seconds"] for e in timed])),
        "samples_per_second": sum(e["samples"] for e in timed) / elapsed,
        "peak_gpu_gib": mem.get("peak_bytes_in_use", 0) / 2**30,
        "gpu_bytes_limit_gib": mem.get("bytes_limit", 0) / 2**30,
        "gpu_during_timed_updates": gpu.summary(timed_start, timed_end),
        "trainable_parameters": int(trainable), "total_parameters": int(total_params),
        "image_shapes": shapes, "prompt_tokens": tokens, "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="local/towel")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/openpi-bench"))
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--host-manifest", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-token-len", type=int, default=80)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--source-commit", required=True, help="openpi-mac commit this script comes from")
    parser.add_argument("--checkpoint-digest", type=Path, help="cache file for the params tree digest")
    args = parser.parse_args()

    import openpi.shared.download as download

    config = build_config(args, args.warmup + args.iters)
    norm = ensure_norm_stats(config, args)
    params = download.maybe_download("gs://openpi-assets/checkpoints/pi05_base/params")
    if args.checkpoint_digest and args.checkpoint_digest.exists():
        ckpt = args.checkpoint_digest.read_text().strip()
    else:
        ckpt = tree_digest(Path(params))
        if args.checkpoint_digest:
            args.checkpoint_digest.write_text(ckpt)
    lerobot_root = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot")) / args.repo_id
    data_files = {str(p.relative_to(lerobot_root)): digest(p) for p in sorted(lerobot_root.rglob("*")) if p.is_file()}
    m = config.model
    result = {
        "framework": "openpi-jax", "boundary": "previous synchronized update to this synchronized update "
        "(train.py loop: dispatch step, fetch next batch, block on state and metrics); excludes init and checkpoint I/O",
        "config": {"model": {"pi05": m.pi05, "paligemma_variant": m.paligemma_variant,
                             "action_expert_variant": m.action_expert_variant, "action_horizon": m.action_horizon,
                             "action_dim": m.action_dim, "max_token_len": m.max_token_len, "dtype": m.dtype,
                             "discrete_state_input": m.discrete_state_input},
                   "batch_size": config.batch_size, "num_workers": config.num_workers, "seed": config.seed,
                   "ema_decay": config.ema_decay, "optimizer": dataclasses.asdict(config.optimizer),
                   "lr_schedule": dataclasses.asdict(config.lr_schedule), "cameras": list(CAMERAS.values()),
                   "task": TASK, "adapt_to_pi": False, "delta_joint_actions": True},
        "warmup": args.warmup, "iters": args.iters,
        "checkpoint": {"source": "gs://openpi-assets/checkpoints/pi05_base/params", "tree_sha256": ckpt},
        "data_files_sha256": data_files, "norm_stats_sha256": digest(norm),
        "prepared_from": json.loads(p.read_text()) if (p := lerobot_root / "meta/prepared_from.json").exists() else None,
    }
    env = environment(args)
    gpu = GpuSampler()
    before = snapshot(before_updates=True)
    try:
        result.update(run(args, config, gpu))
        status = None
    except Exception as e:  # noqa: BLE001 - record OOM and other failures, then re-raise
        status = e
        traceback.print_exc()
        result["error"] = type(e).__name__
    after = snapshot()
    sampler_stopped = gpu.stop()
    reasons = before["contention_reasons"] + after["contention_reasons"]
    if not sampler_stopped:
        reasons.append("GPU sampler unavailable or failed to stop")
    has_gpu_data = bool(env["gpu"] and env["driver_cuda_version"] and result.get("gpu_during_timed_updates", {}).get("coverage_ok"))
    if not has_gpu_data:
        reasons.append("GPU identity or timed telemetry unavailable")
    if status is not None:
        label = "oom" if "RESOURCE_EXHAUSTED" in str(status) or "out of memory" in str(status).lower() else "failed"
    else:
        label = "contended" if reasons else "official"
    rec = {"name": f"openpi_jax_pi05_lora_b{args.batch_size}_tok{args.max_token_len}", "label": label,
           "label_reasons": reasons, "result": result, "env": env, "system_before": before, "system_after": after}
    with args.records.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    summary = {k: result.get(k) for k in ["mean_seconds_per_update", "samples_per_second", "peak_gpu_gib",
                                          "trainable_parameters", "prompt_tokens", "error"]}
    print(json.dumps({"name": rec["name"], "label": label, **summary}))
    sys.stdout.flush()
    # Skip interpreter teardown: data loader workers can keep a finished run alive for minutes.
    telemetry_failed = not sampler_stopped or not has_gpu_data or "telemetry_error" in before or "telemetry_error" in after
    os._exit(1 if status is not None or telemetry_failed else 0)


if __name__ == "__main__":
    main()
