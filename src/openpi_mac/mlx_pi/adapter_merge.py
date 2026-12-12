"""Merge MLX low-rank adapters before applying inference layouts."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

V1_FORMAT = "openpi_mac.lora.v1"
V1_RANKS = {"gemma_2b_lora": 16, "gemma_300m_lora": 32}
V1_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _adapter_delta(name, a, b, weight, expected_heads):
    out_dim, in_dim = weight.shape
    if not all(mx.issubdtype(array.dtype, mx.floating) for array in (a, b)):
        raise ValueError(f"LoRA tensors must be floating point for {name}")
    if a.ndim == 2 and a.shape[0] == in_dim and a.shape[1] and b.shape == (a.shape[1], out_dim):
        if expected_heads is None:
            return a.astype(mx.float32) @ b.astype(mx.float32)
    if a.ndim == 3 and a.shape[0] == expected_heads and a.shape[2] and b.ndim == 3:
        heads, rank = a.shape[0], a.shape[-1]
        if name.endswith(".o_proj"):
            if a.shape[1] * heads == in_dim and b.shape == (heads, rank, out_dim):
                return (a.astype(mx.float32) @ b.astype(mx.float32)).reshape(in_dim, out_dim)
        elif a.shape[1] == in_dim and b.shape == (heads, rank, out_dim // heads) and out_dim % heads == 0:
            return (a.astype(mx.float32) @ b.astype(mx.float32)).transpose(1, 0, 2).reshape(in_dim, out_dim)
    raise ValueError(f"LoRA tensor shapes do not match {name}")


def _v1_targets(model, metadata):
    variants = json.loads(metadata["variants"])
    if not isinstance(variants, dict) or variants.keys() != {"vlm", "expert"}:
        raise ValueError("unsupported LoRA variants")
    targets = {}
    for part, variant in variants.items():
        if variant is None:
            continue
        if variant not in V1_RANKS:
            raise ValueError(f"unsupported LoRA variant {variant}")
        for i, layer in enumerate(getattr(model, part).layers):
            for j, proj in enumerate(V1_PROJECTIONS):
                group = "self_attn" if j < 4 else "mlp"
                heads = None
                if j < 4:
                    heads = layer.self_attn.num_kv_heads if proj in ("k_proj", "v_proj") else layer.self_attn.num_heads
                targets[f"{part}.layers.{i}.{group}.{proj}"] = (V1_RANKS[variant], heads)
    return targets


def merge_lora(model: nn.Module, path: str | Path, alpha: float | None = None, *, state_tokens=None) -> None:
    """Merge a native factor pair file or a trainer checkpoint in openpi_mac.lora.v1 format."""
    path = Path(path).expanduser()
    if path.is_dir():
        path /= "adapter.safetensors"
    tensors, metadata = mx.load(str(path), return_metadata=True)
    names = sorted({key.rsplit(".", 1)[0] for key in tensors if key.endswith(".lora_a")})
    keys = {f"{name}.lora_{side}" for name in names for side in ("a", "b")}
    if not names or not keys <= tensors.keys():
        raise ValueError("LoRA file must contain complete module.lora_a / module.lora_b pairs")
    v1 = metadata.get("format") == V1_FORMAT
    targets = _v1_targets(model, metadata) if v1 else {}
    if v1:
        if alpha is not None or set(names) != targets.keys():
            raise ValueError("use the complete v1 adapter and its saved rank and scaling")
        if int(metadata["action_horizon"]) != model.cfg.action_horizon:
            raise ValueError("adapter horizon does not match the policy configuration")
        trained_state_tokens = json.loads(metadata.get("discrete_state_input", "null"))
        if state_tokens is not None and trained_state_tokens is not None and trained_state_tokens != state_tokens:
            raise ValueError("adapter state token mode does not match the policy configuration")
        max_token_len = int(metadata["max_token_len"])
        if max_token_len < 1:
            raise ValueError("adapter token limit must be positive")
    elif keys != tensors.keys():
        raise ValueError("additional trainable tensors require an openpi_mac.lora.v1 checkpoint")

    leaves = dict(nn.utils.tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    params = dict(nn.utils.tree_flatten(model.parameters()))
    updates = {}
    for key in tensors.keys() - keys:
        value = tensors[key]
        if key not in params or params[key].shape != value.shape or not mx.issubdtype(value.dtype, mx.floating):
            raise ValueError(f"unexpected adapter tensor {key}")
        updates[key] = value.astype(params[key].dtype)

    for name in names:
        layer = leaves.get(name)
        if type(layer) is not nn.Linear:
            raise ValueError(f"LoRA target {name} is not an unmodified linear layer")
        a, b = tensors[f"{name}.lora_a"], tensors[f"{name}.lora_b"]
        rank, heads = targets.get(name, (None, None))
        if rank is not None and (a.ndim < 2 or a.shape[-1] != rank):
            raise ValueError(f"adapter rank does not match {name}")
        key = f"{name}.weight"
        weight = updates.get(key, layer.weight)
        delta = _adapter_delta(name, a, b, weight, heads)
        if v1:
            updates[key] = (weight.astype(mx.float32) + delta.T).astype(weight.dtype)
        else:
            scale = alpha / a.shape[-1] if alpha is not None else 1.0
            updates[key] = weight + (scale * delta.T).astype(weight.dtype)

    model.load_weights(list(updates.items()), strict=False)
    if v1:
        training_config = metadata.get("training_config")
        if training_config is not None:
            model._training_config = training_config
        model.cfg = dataclasses.replace(model.cfg, max_token_len=max_token_len)
    mx.eval(model.parameters())
