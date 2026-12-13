"""Load the engine's weights from a converted π0.5 checkpoint (model.safetensors) with NumPy only.

Layouts match what the engine's kernels expect (see vision.py, prefill.py, expert.py). The adaRMS
modulations depend only on the flow-time grid; they are computed here once, in float64 and rounded to
float32 (MLX computes them in float32, so single elements can differ in the last float32 bit).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np

from openpi_mac.metal_engine.dtypes import from_bf16, to_bf16
from openpi_mac.metal_engine.expert import ExpertWeights
from openpi_mac.metal_engine.prefill import Int8Projection, PrefixWeights
from openpi_mac.metal_engine.vision import VisionWeights

_DTYPES = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I32": np.int32, "I8": np.int8}


class Checkpoint:
    """Memory-mapped safetensors file. BF16 tensors come back as uint16 bit patterns."""

    def __init__(self, path: str | Path):
        path = Path(path)
        self.dir = path if path.is_dir() else path.parent
        self.file = self.dir / "model.safetensors" if path.is_dir() else path
        with open(self.file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.data = np.memmap(self.file, dtype=np.uint8, mode="r", offset=8 + n)
        config = self.dir / "openpi_mac_config.json"
        self.config = json.loads(config.read_text())["config"] if config.exists() else None

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def raw(self, name: str) -> np.ndarray:
        info = self.header[name]
        start, end = info["data_offsets"]
        return self.data[start:end].view(_DTYPES[info["dtype"]]).reshape(info["shape"])

    def bf16(self, name: str) -> np.ndarray:
        info = self.header[name]
        a = self.raw(name)
        return a if info["dtype"] == "BF16" else to_bf16(a.astype(np.float32))

    def f32(self, name: str) -> np.ndarray:
        info = self.header[name]
        a = self.raw(name)
        return from_bf16(a) if info["dtype"] == "BF16" else a.astype(np.float32)


def vision_weights(ck: Checkpoint) -> VisionWeights:
    cfg = ck.config["vision"]
    p = "vision.layers"
    n = cfg["depth"]

    def layer(i, name):
        return ck.bf16(f"{p}.{i}.{name}")

    return VisionWeights(
        width=cfg["width"], mlp_dim=cfg["mlp_dim"], heads=cfg["num_heads"], eps=cfg["eps"],
        patch=cfg["patch_size"], image_size=cfg["image_size"], out_width=ck.config["vlm"]["width"],
        patch_w=ck.f32("vision.embeddings.patch_embedding.weight"),
        patch_b=ck.f32("vision.embeddings.patch_embedding.bias"),
        pos=ck.f32("vision.embeddings.position_embedding.weight"),
        ln1_w=[layer(i, "layer_norm1.weight") for i in range(n)], ln1_b=[layer(i, "layer_norm1.bias") for i in range(n)],
        ln2_w=[layer(i, "layer_norm2.weight") for i in range(n)], ln2_b=[layer(i, "layer_norm2.bias") for i in range(n)],
        qkv_w=[np.concatenate([layer(i, f"self_attn.{x}_proj.weight") for x in "qkv"]) for i in range(n)],
        qkv_b=[np.concatenate([layer(i, f"self_attn.{x}_proj.bias") for x in "qkv"]) for i in range(n)],
        o_w=[layer(i, "self_attn.out_proj.weight") for i in range(n)],
        o_b=[layer(i, "self_attn.out_proj.bias") for i in range(n)],
        fc1_w=[layer(i, "mlp.fc1.weight") for i in range(n)], fc1_b=[layer(i, "mlp.fc1.bias") for i in range(n)],
        fc2_w=[layer(i, "mlp.fc2.weight") for i in range(n)], fc2_b=[layer(i, "mlp.fc2.bias") for i in range(n)],
        post_w=ck.bf16("vision.post_layernorm.weight"), post_b=ck.bf16("vision.post_layernorm.bias"),
        proj_w=ck.bf16("vision.projector.weight"), proj_b=ck.bf16("vision.projector.bias"),
    )


def prefix_weights(ck: Checkpoint, int8: str | Path | None = None) -> PrefixWeights:
    """Gemma 2B weights; with `int8` (an exported file) the quantized projections replace the BF16 ones."""
    cfg = ck.config["vlm"]
    n = cfg["depth"]
    quantized = prefix_int8(int8, n) if int8 is not None else None

    def kn(i, name):
        return np.ascontiguousarray(ck.bf16(f"vlm.layers.{i}.{name}.weight").T)

    def projections(name, module):
        if quantized is not None and (name != "down" or all("down" in q for q in quantized[:-1])):
            return [None] * n
        return [kn(i, module) for i in range(n)]

    return PrefixWeights(
        width=cfg["width"], mlp_dim=cfg["mlp_dim"], heads=cfg["num_heads"], head_dim=cfg["head_dim"], eps=cfg["eps"],
        rope_base=cfg["rope_base"],
        input_norm=[ck.f32(f"vlm.layers.{i}.input_layernorm.weight") for i in range(n)],
        post_norm=[ck.f32(f"vlm.layers.{i}.post_attention_layernorm.weight") for i in range(n)],
        q=projections("q", "self_attn.q_proj"), k=projections("k", "self_attn.k_proj"),
        v=projections("v", "self_attn.v_proj"), o=projections("o", "self_attn.o_proj"),
        gate=projections("gate", "mlp.gate_proj"), up=projections("up", "mlp.up_proj"),
        down=projections("down", "mlp.down_proj"), int8=quantized,
    )


def prefix_int8(path: str | Path, depth: int) -> list[dict[str, Int8Projection]]:
    """INT8 projections exported by openpi_mac.metal_engine.quantize, per layer and projection name."""
    ck = Checkpoint(path)
    with open(ck.file, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n)).get("__metadata__", {})
    block = int(meta["block"]) if meta.get("block") else None
    layers = []
    for i in range(depth):
        found = {}
        for name in ("q", "k", "v", "o", "gate", "up", "down"):
            prefix = f"vlm.layers.{i}.{name}"
            if f"{prefix}.codes" not in ck:
                continue
            codes = np.ascontiguousarray(ck.raw(f"{prefix}.codes"))
            inverse = ck.raw(f"{prefix}.inverse") if f"{prefix}.inverse" in ck else None
            found[name] = Int8Projection(codes=codes, scales=np.ascontiguousarray(ck.raw(f"{prefix}.scales")),
                                         inverse=None if inverse is None else np.ascontiguousarray(inverse),
                                         block=block if name == "down" else None)
        layers.append(found)
    return layers


def time_embedding(t: float, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> np.ndarray:
    """Sinusoidal flow-time embedding, float64 (as openpi_mac.mlx_pi.model.sinusoidal_time_embedding_np)."""
    frac = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** frac
    x = (2 * np.pi / period) * t
    return np.concatenate([np.sin(x), np.cos(x)]).astype(np.float32).astype(np.float64)


def modulations(ck: Checkpoint, steps: int) -> np.ndarray:
    """adaRMS scale | shift | gate for every flow step: [steps, 2 * depth + 1, 3 * width] float32."""
    cfg = ck.config["expert"]
    n, width = cfg["depth"], cfg["width"]

    def linear(name, x):
        return ck.f32(f"{name}.weight").astype(np.float64) @ x + ck.f32(f"{name}.bias").astype(np.float64)

    def silu(x):
        x = x.astype(np.float32).astype(np.float64)
        return x / (1.0 + np.exp(-x))

    norms = [f"expert.layers.{i}.{s}.dense" for i in range(n) for s in ("input_layernorm", "post_attention_layernorm")]
    norms.append("expert.norm.dense")
    out = np.empty((steps, len(norms), 3 * width), dtype=np.float32)
    for s in range(steps):
        temb = time_embedding(1.0 - s / steps, width)
        cond = silu(linear("time_mlp_out", silu(linear("time_mlp_in", temb)))).astype(np.float32).astype(np.float64)
        for j, name in enumerate(norms):
            out[s, j] = linear(name, cond)
    return out


def expert_weights(ck: Checkpoint, steps: int) -> ExpertWeights:
    cfg = ck.config["expert"]
    n = cfg["depth"]

    def w(i, name):
        return ck.bf16(f"expert.layers.{i}.{name}.weight")

    return ExpertWeights(
        width=cfg["width"], mlp_dim=cfg["mlp_dim"], heads=cfg["num_heads"], head_dim=cfg["head_dim"], eps=cfg["eps"],
        rope_base=cfg["rope_base"],
        qkv=[np.concatenate([w(i, f"self_attn.{x}_proj") for x in "qkv"]) for i in range(n)],
        o=[w(i, "self_attn.o_proj") for i in range(n)],
        gate_up=[np.concatenate([w(i, "mlp.gate_proj"), w(i, "mlp.up_proj")]) for i in range(n)],
        down=[w(i, "mlp.down_proj") for i in range(n)],
        action_in_w=ck.f32("action_in_proj.weight"), action_in_b=ck.f32("action_in_proj.bias"),
        action_out_w=ck.f32("action_out_proj.weight"), action_out_b=ck.f32("action_out_proj.bias"),
        modulations=modulations(ck, steps),
    )


def embed_tokens(ck: Checkpoint, tokens: np.ndarray) -> np.ndarray:
    """Language embeddings scaled by sqrt(width) rounded to bf16 (as scale_language), bf16 bits [n, width]."""
    width = ck.config["vlm"]["width"]
    rows = from_bf16(ck.bf16("vlm.embed_tokens.weight")[np.asarray(tokens, dtype=np.int64)])
    scale = from_bf16(to_bf16(np.array([math.sqrt(width)], dtype=np.float32)))[0]
    return to_bf16(rows * scale)
