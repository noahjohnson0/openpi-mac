"""Export batch-one SigLIP So400m/14 and its projector from an MLX checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import tempfile
import fcntl
from pathlib import Path
import time

import numpy as np

from openpi_mac.config import DATA_HOME
from openpi_mac.mlx_pi.config import GEMMA_2B
from openpi_mac.mlx_pi.config import SiglipConfig

DEFAULT_MODEL = DATA_HOME / "ane" / "pi05_base_siglip.mlpackage"
VISION = SiglipConfig()
WIDTH, DEPTH, MLP, HEADS = VISION.width, VISION.depth, VISION.mlp_dim, VISION.num_heads
LN_SCALE = 2.0**-5
PATCH, IMG, EPS = VISION.patch_size, VISION.image_size, VISION.eps
SCALED_LN_EPS = np.float16(max(EPS * LN_SCALE**2, 1e-7))
HEAD_DIM, N_PATCH, OUT_WIDTH = WIDTH // HEADS, VISION.num_patches, GEMMA_2B.width


def weight_digest(weights) -> str:
    """Fingerprint named weights in their fp32 values and original tensor layout."""
    import mlx.core as mx

    digest = hashlib.sha256()
    for name, tensor in sorted(weights, key=lambda item: item[0]):
        array = np.ascontiguousarray(tensor if isinstance(tensor, np.ndarray)
                                     else np.array(tensor.astype(mx.float32)), dtype="<f4")
        digest.update(name.encode() + b"\0" + str(array.shape).encode() + b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def load_vision_weights(checkpoint: Path) -> dict[str, np.ndarray]:
    import mlx.core as mx

    path = checkpoint.expanduser()
    if path.is_dir():
        path = path / "model.safetensors"
    with mx.stream(mx.cpu):
        raw = mx.load(str(path))
        weights = {
            name.removeprefix("vision."): np.array(weight.astype(mx.float32))
            for name, weight in raw.items() if name.startswith("vision.")
        }
    if not weights:
        raise ValueError(f"expected a converted MLX checkpoint at {path}")
    return weights


def build_program(w: dict[str, np.ndarray]):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    f16 = np.float16
    batch = 1
    # Late residuals reach |x| ~700. Scale before fp16 variance would overflow.
    ln_scale = LN_SCALE

    def c(a):
        return np.ascontiguousarray(a, dtype=f16)

    def conv1x1(x, wt, b, name):
        return mb.conv(x=x, weight=c(wt[:, :, None, None]), bias=c(b), name=name)

    def layer_norm(x, prefix, name):
        x = mb.mul(x=x, y=f16(ln_scale), name=name + "_prescale")
        return mb.layer_norm(
            x=x, axes=[1], gamma=c(w[prefix + ".weight"]), beta=c(w[prefix + ".bias"]),
            epsilon=SCALED_LN_EPS, name=name,
        )

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(batch, 3, IMG, IMG), dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(pixels):
        x = mb.conv(
            x=pixels, weight=c(w["embeddings.patch_embedding.weight"]), bias=c(w["embeddings.patch_embedding.bias"]),
            strides=[PATCH, PATCH], pad_type="valid", name="patch_embed",
        )  # [B, 1152, 16, 16]
        x = mb.reshape(x=x, shape=[batch, WIDTH, 1, N_PATCH], name="patch_flat")
        pos = w["embeddings.position_embedding.weight"].T[None, :, None, :]  # [1, 1152, 1, 256]
        x = mb.add(x=x, y=c(pos), name="pos_add")
        for i in range(DEPTH):
            p = f"layers.{i}."
            h = layer_norm(x, p + "layer_norm1", f"l{i}_ln1")
            scale = HEAD_DIM**-0.5
            q = conv1x1(h, w[p + "self_attn.q_proj.weight"] * scale, w[p + "self_attn.q_proj.bias"] * scale, f"l{i}_q")
            k = conv1x1(h, w[p + "self_attn.k_proj.weight"], w[p + "self_attn.k_proj.bias"], f"l{i}_k")
            v = conv1x1(h, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"], f"l{i}_v")
            # One matmul/softmax/matmul chain per head on (B, d, S) slices.
            qs = mb.split(x=mb.reshape(x=q, shape=[batch, WIDTH, N_PATCH]), num_splits=HEADS, axis=1, name=f"l{i}_qs")
            ks = mb.split(x=mb.reshape(x=k, shape=[batch, WIDTH, N_PATCH]), num_splits=HEADS, axis=1, name=f"l{i}_ks")
            vs = mb.split(x=mb.reshape(x=v, shape=[batch, WIDTH, N_PATCH]), num_splits=HEADS, axis=1, name=f"l{i}_vs")
            outs = []
            for hd in range(HEADS):
                # scores[b, q, k] = sum_c q[b, c, q] k[b, c, k]
                s = mb.matmul(x=qs[hd], y=ks[hd], transpose_x=True, name=f"l{i}_h{hd}_qk")
                a = mb.softmax(x=s, axis=-1, name=f"l{i}_h{hd}_softmax")
                # out[b, c, q] = sum_k v[b, c, k] a[b, q, k]
                outs.append(mb.matmul(x=vs[hd], y=a, transpose_y=True, name=f"l{i}_h{hd}_av"))
            o = mb.concat(values=outs, axis=1, name=f"l{i}_heads")
            o = mb.reshape(x=o, shape=[batch, WIDTH, 1, N_PATCH], name=f"l{i}_attn_out4d")
            o = conv1x1(o, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"], f"l{i}_o")
            x = mb.add(x=x, y=o, name=f"l{i}_res1")
            h = layer_norm(x, p + "layer_norm2", f"l{i}_ln2")
            h = conv1x1(h, w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"], f"l{i}_fc1")
            h = mb.gelu(x=h, mode="TANH_APPROXIMATION", name=f"l{i}_gelu")
            h = conv1x1(h, w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"], f"l{i}_fc2")
            x = mb.add(x=x, y=h, name=f"l{i}_res2")
        x = layer_norm(x, "post_layernorm", "post_ln")
        x = conv1x1(x, w["projector.weight"], w["projector.bias"], "projector")
        return mb.reshape(x=x, shape=[batch, OUT_WIDTH, N_PATCH], name="feats")

    return prog


def export(checkpoint: Path, path: Path = DEFAULT_MODEL) -> Path:
    import coremltools as ct

    t0 = time.perf_counter()
    path = path.expanduser()
    if path.suffix != ".mlpackage" or path.exists():
        raise ValueError("choose a new .mlpackage output path")
    weights = load_vision_weights(checkpoint)
    fingerprint = weight_digest(weights.items())
    key = "embeddings.patch_embedding.weight"
    weights[key] = weights[key].transpose(0, 3, 1, 2)
    prog = build_program(weights)
    model = ct.convert(
        prog,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="pixels", shape=(1, 3, IMG, IMG), dtype=np.float16)],
        outputs=[ct.TensorType(name="feats", dtype=np.float16)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    model.short_description = "SigLIP So400m/14-224 with PaliGemma projector"
    model.user_defined_metadata["openpi_vision_sha256"] = fingerprint
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        model.save(str(staged))
        staged.rename(path)
    print(f"exported {path} in {time.perf_counter() - t0:.1f}s")
    return path


def compile_model(path: Path) -> Path:
    """Compile an .mlpackage to .mlmodelc next to it (cached); loading the .mlmodelc skips recompiling."""
    import coremltools as ct

    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(child.relative_to(path).as_posix().encode() + b"\0")
        with child.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    out = path.with_name(f"{path.stem}-{digest.hexdigest()[:24]}.mlmodelc")
    with path.with_suffix(".compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not out.is_dir():
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                built = Path(ct.utils.compile_model(str(path), str(Path(tmp) / "model.mlmodelc")))
                built.rename(out)
    return out


def compute_plan_report(path: Path, verbose: bool = False) -> dict:
    """Which device Core ML's planner assigns each op to under CPU_AND_NE, with the estimated cost share."""
    import coremltools as ct
    from coremltools.models.compute_device import MLCPUComputeDevice
    from coremltools.models.compute_device import MLGPUComputeDevice
    from coremltools.models.compute_device import MLNeuralEngineComputeDevice
    from coremltools.models.compute_plan import MLComputePlan

    def dev_name(d):
        if isinstance(d, MLNeuralEngineComputeDevice):
            return "ANE"
        if isinstance(d, MLGPUComputeDevice):
            return "GPU"
        if isinstance(d, MLCPUComputeDevice):
            return "CPU"
        return type(d).__name__

    compiled = compile_model(path)
    plan = MLComputePlan.load_from_path(path=str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ops = plan.model_structure.program.functions["main"].block.operations
    by_dev: Counter = Counter()
    cost_by_dev: Counter = Counter()
    off_ane = []
    for op in ops:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:  # consts
            continue
        dev = dev_name(usage.preferred_compute_device)
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        wgt = cost.weight if cost is not None else 0.0
        by_dev[(dev, op.operator_name)] += 1
        cost_by_dev[dev] += wgt
        if dev != "ANE":
            supported = sorted({dev_name(d) for d in usage.supported_compute_devices})
            off_ane.append({"op": op.operator_name, "name": op.outputs[0].name if op.outputs else "?",
                            "device": dev, "supported": supported, "cost": wgt})
    total = sum(cost_by_dev.values()) or 1.0
    rep = {
        "ops_by_device": {f"{d}:{o}": n for (d, o), n in sorted(by_dev.items())},
        "cost_share_by_device": {d: round(c / total, 5) for d, c in cost_by_dev.items()},
        "n_ops": sum(by_dev.values()),
        "n_off_ane": len(off_ane),
        "off_ane": off_ane if verbose else off_ane[:20],
    }
    return rep


def main() -> None:
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, help="converted MLX checkpoint directory or safetensors file")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--plan", action="store_true", help="print the MLComputePlan device report")
    args = ap.parse_args()
    path = export(args.checkpoint, args.out)
    if args.plan:
        print(json.dumps(compute_plan_report(path), indent=1))


if __name__ == "__main__":
    main()
