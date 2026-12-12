"""Fixed-shape Core ML MLP blocks and layer-locked Gemma prefix inference."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from openpi_mac.ane.export import compile_model, weight_digest
from openpi_mac.ane.export import compute_plan_report
from openpi_mac.mlx_pi.config import GEMMA_2B
from openpi_mac.mlx_pi.layers import gated_residual


def mlp(x, weights):
    gate, up, down = weights
    return (nn.gelu_approx(x @ gate.T) * (x @ up.T)) @ down.T


def mlp_weights(layer, start, stop):
    return (layer.gate_proj.weight[start:stop], layer.up_proj.weight[start:stop], layer.down_proj.weight[:, start:stop])


def save_block(weights, shape, path):
    """Export a channel block as three fixed-weight convolutions."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    weights = [np.ascontiguousarray(np.array(w.astype(mx.float16))[:, :, None, None]) for w in weights]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(hidden):
        gate, up = (mb.conv(x=hidden, weight=w) for w in weights[:2])
        h = mb.mul(x=mb.gelu(x=gate, mode="TANH_APPROXIMATION"), y=up)
        return mb.conv(x=h, weight=weights[2], name="partial")

    model = ct.convert(
        prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16,
        outputs=[ct.TensorType(name="partial", dtype=np.float16)], skip_model_load=True,
    )
    model.save(str(path))


def _attention_for_mlp(layer, x, mask):
    h, gate = layer.input_layernorm(x, None)
    q, k, v = layer.self_attn.qkv(h, 0)
    x = gated_residual(x, layer.self_attn.attend(q, k, v, mask), gate)
    return x, layer.post_attention_layernorm(x, None)[0], k, v


def _predict(model, hidden):
    packed = np.ascontiguousarray(hidden.transpose(0, 2, 1)[:, :, None])
    out = model.predict({"hidden": packed})["partial"]
    return np.ascontiguousarray(out[:, :, 0, :].transpose(0, 2, 1))


def _block_path(directory: Path, layer: int) -> Path:
    return directory / f"layer_{layer:02}.mlpackage"


class GemmaPrefill:
    """Offload part of the expansion dimension and sum the down-projection partials."""

    def __init__(self, vlm, directory: str | Path, compile: bool):
        import coremltools as ct

        path = Path(directory).expanduser()
        meta = json.loads((path / "config.json").read_text())
        self.tokens = meta["tokens"]
        channels = meta["channels"]
        final = vlm.layers[-1]
        self._last = lambda x: final.self_attn.kv(final.input_layernorm(x, None)[0], 0)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma-ane")
        self._layers = []
        if vlm.cfg != GEMMA_2B or not 0 < channels < vlm.cfg.mlp_dim:
            raise ValueError("ANE Gemma prefill expects Gemma 2B and a proper MLP channel slice")
        for i, layer in enumerate(vlm.layers[:-1]):
            if any(type(getattr(layer.mlp, name, None)) is not nn.Linear for name in ("gate_proj", "up_proj", "down_proj")):
                raise ValueError("ANE Gemma prefill requires unfused, unquantized VLM MLP projections")
            part = mlp_weights(layer.mlp, 0, channels)
            fingerprint = weight_digest(zip(("gate", "up", "down"), part, strict=True))
            if meta.get("weight_sha256", {}).get(str(i)) != fingerprint:
                raise ValueError(f"Gemma layer {i} weights differ or fingerprint is missing; export from this checkpoint")
            ane = ct.models.CompiledMLModel(str(compile_model(_block_path(path, i))),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
            weights = tuple(mx.contiguous(w) for w in mlp_weights(layer.mlp, channels, vlm.cfg.mlp_dim))
            mx.eval(weights)
            attention = partial(_attention_for_mlp, layer)
            gpu_mlp = partial(mlp, weights=weights)
            self._layers.append((ane, mx.compile(attention) if compile else attention,
                                 mx.compile(gpu_mlp) if compile else gpu_mlp))

    def close(self):
        self._worker.shutdown(wait=True, cancel_futures=True)

    def __call__(self, hidden: mx.array, mask: mx.array | None) -> list[mx.array]:
        cache = []
        for ane, attention, gpu_mlp in self._layers:
            hidden, normed, k, v = attention(hidden, mask)
            host = np.array(normed.astype(mx.float16))
            future = self._worker.submit(_predict, ane, host)
            gpu = gpu_mlp(normed)
            mx.async_eval(gpu)
            result = gpu.astype(mx.float32) + mx.array(future.result()).astype(mx.float32)
            hidden = hidden + result.astype(hidden.dtype)
            cache.extend((k, v))
        cache.extend(self._last(hidden))
        return cache


def export(checkpoint: Path, directory: Path, tokens: int, channels: int, plan: bool):
    directory = directory.expanduser()
    if directory.exists():
        raise FileExistsError(f"choose a new Gemma export directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint.expanduser()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.safetensors"
    digests = {}
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp, mx.stream(mx.cpu):
        staged = Path(tmp) / "layers"
        staged.mkdir()
        raw = mx.load(str(checkpoint))
        width = GEMMA_2B.width
        for i in range(GEMMA_2B.depth - 1):
            base = f"vlm.layers.{i}.mlp."
            weights = [raw[base + name + "_proj.weight"] for name in ("gate", "up", "down")]
            gate, up, down = weights
            part = (gate[:channels], up[:channels], down[:, :channels])
            digests[str(i)] = weight_digest(zip(("gate", "up", "down"), part, strict=True))
            path = _block_path(staged, i)
            save_block(part, (1, width, 1, tokens), path)
            compile_model(path)
            if plan:
                print(json.dumps({"layer": i, **compute_plan_report(path)}))
        meta = {"tokens": tokens, "channels": channels, "weight_sha256": digests}
        (staged / "config.json").write_text(json.dumps(meta) + "\n")
        staged.rename(directory)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--tokens", type=int, default=832, help="prefix length including camera tokens and prompt padding")
    ap.add_argument("--channels", type=int, default=4096)
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    if args.tokens < 1 or not 0 < args.channels < GEMMA_2B.mlp_dim:
        ap.error("the prefix length and MLP slice must be positive, with channels remaining for MLX")
    export(args.checkpoint, args.directory, args.tokens, args.channels, args.plan)


if __name__ == "__main__":
    main()
