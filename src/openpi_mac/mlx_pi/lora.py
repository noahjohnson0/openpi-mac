"""openpi Gemma LoRA projections and adapter checkpoint I/O."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map


VARIANTS = {"gemma_2b_lora": (16, 16.0), "gemma_300m_lora": (32, 32.0)}


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, scale: float, heads: int = 0, *, output: bool = False):
        super().__init__()
        self.weight = linear.weight
        self.scale = scale
        self.heads = heads
        self.packed_heads = False
        self.output = output
        out_dim, in_dim = self.weight.shape
        if heads:
            a_shape = (heads, in_dim // heads if output else in_dim, rank)
            b_shape = (heads, rank, out_dim if output else out_dim // heads)
        else:
            a_shape, b_shape = (in_dim, rank), (rank, out_dim)
        self.lora_a = mx.random.normal(a_shape, scale=0.01)
        self.lora_b = mx.random.normal(b_shape, scale=0.01)

    def __call__(self, x: mx.array) -> mx.array:
        a, b = self.lora_a.astype(x.dtype), self.lora_b.astype(x.dtype)
        if self.output:
            # openpi contracts each input head with its own adapter, then sums the heads.
            h = x.reshape(-1, self.heads, a.shape[1]).transpose(1, 0, 2) @ a
            # Contract head and rank in one GEMM. Materializing a full-width
            # output for every head also expands the backward pass.
            if self.packed_heads and self.training:
                h = h.transpose(1, 0, 2).reshape(*x.shape[:-1], -1)
                update = h @ b.reshape(-1, self.weight.shape[0])
            else:
                update = (h @ b).sum(axis=0).reshape(*x.shape[:-1], self.weight.shape[0])
        elif self.heads:
            # Each head projects the same tokens. Compute all low-rank
            # features together before the head-specific second projection.
            tokens = x.reshape(-1, x.shape[-1])
            if self.packed_heads and self.training:
                h = tokens @ a.transpose(1, 0, 2).reshape(a.shape[1], -1)
                h = h.reshape(-1, self.heads, a.shape[-1]).transpose(1, 0, 2)
            else:
                h = tokens @ a
            update = (h @ b).transpose(1, 0, 2).reshape(*x.shape[:-1], self.weight.shape[0])
        else:
            update = (x @ a) @ b
        return x @ self.weight.T + update * self.scale

    def merged_weight(self) -> mx.array:
        update = self.lora_a @ self.lora_b
        if self.output:
            update = update.reshape(self.weight.shape[1], self.weight.shape[0])
        elif self.heads:
            update = update.transpose(1, 0, 2).reshape(self.weight.shape[1], self.weight.shape[0])
        return (self.weight.astype(mx.float32) + self.scale * update.T).astype(self.weight.dtype)


def add_adapters(model, *, vlm: str | None = "gemma_2b_lora", expert: str | None = "gemma_300m_lora"):
    """Install adapters before inference layout conversion or quantization."""
    for part, variant in (("vlm", vlm), ("expert", expert)):
        if variant is None:
            continue
        rank, alpha = VARIANTS[variant]
        for layer in getattr(model, part).layers:
            attn, mlp = layer.self_attn, layer.mlp
            for name, heads in (("q_proj", attn.num_heads), ("k_proj", attn.num_kv_heads),
                                ("v_proj", attn.num_kv_heads), ("o_proj", attn.num_heads)):
                setattr(attn, name, LoRALinear(getattr(attn, name), rank, alpha / rank, heads,
                                              output=name == "o_proj"))
            for name in ("gate_proj", "up_proj", "down_proj"):
                # openpi's FeedForward does not multiply by alpha/rank.
                setattr(mlp, name, LoRALinear(getattr(mlp, name), rank, 1.0))


def merge_adapters(model) -> None:
    """Fold LoRA into the base matrices, rounding each merged weight to its original dtype."""
    def merge(module):
        linear = nn.Linear(module.weight.shape[1], module.weight.shape[0], bias=False)
        linear.weight = module.merged_weight()
        return linear

    model.update_modules(tree_map(lambda m: merge(m) if isinstance(m, LoRALinear) else m,
                                          model.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)))
    mx.eval(model.parameters())


def save_adapter(model, path: str | Path, *, vlm: str | None, expert: str | None,
                 discrete_state_input: bool | None = None, training_config: str | None = None) -> None:
    """Save the trainable leaves, including any unfrozen non-adapter weights."""
    path = Path(path).expanduser()
    params = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(path), params, metadata={
        "format": "openpi_mac.lora.v1",
        **({"training_config": training_config} if training_config else {}),
        "variants": json.dumps({"vlm": vlm, "expert": expert}),
        "max_token_len": str(model.cfg.max_token_len),
        "action_horizon": str(model.cfg.action_horizon),
        "discrete_state_input": json.dumps(discrete_state_input),
    })


def load_adapter(model, path: str | Path, *, install: bool = True) -> bool | None:
    """Load LoRA and accompanying weights. Set install=False for a configured training model."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "adapter.safetensors"
    weights, meta = mx.load(str(path), return_metadata=True)
    if meta.get("format") != "openpi_mac.lora.v1":
        raise ValueError(f"unknown adapter format in {path}")
    if install:
        add_adapters(model, **json.loads(meta["variants"]))
    base = dict(tree_flatten(model.parameters()))
    expected = {key for key in base if key.endswith((".lora_a", ".lora_b"))}
    if not expected or not expected <= weights.keys():
        raise ValueError(f"incomplete adapter in {path}: missing {sorted(expected - weights.keys())}")
    for key, value in weights.items():
        if key not in base or base[key].shape != value.shape:
            raise ValueError(f"unexpected adapter tensor {key} with shape {value.shape}")
    model.load_weights([(key, value.astype(base[key].dtype)) for key, value in weights.items()], strict=False)
    config = {key: int(meta[key]) for key in ("max_token_len", "action_horizon") if key in meta}
    model.cfg = dataclasses.replace(model.cfg, **config)
    model._training_config = meta.get("training_config")
    mx.eval(model.parameters())
    return json.loads(meta.get("discrete_state_input", "null"))
