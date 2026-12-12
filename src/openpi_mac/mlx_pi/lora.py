"""Merge native MLX low-rank adapters before applying inference layouts."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from openpi_mac.mlx_pi.layers import LoRALinear


def merge_lora(model: nn.Module, path: str | Path, alpha: float | None = None) -> None:
    """Merge matching module.lora_a [in, rank] and module.lora_b [rank, out] tensors.

    A missing alpha gives a unit multiplier. Supply the training alpha when
    the adapter uses alpha/rank scaling.
    """
    matrices = mx.load(str(Path(path).expanduser()))
    prefixes = sorted({key.rsplit(".", 1)[0] for key in matrices if key.endswith(".lora_a")})
    if not prefixes or set(matrices) != {f"{name}.lora_{side}" for name in prefixes for side in ("a", "b")}:
        raise ValueError("LoRA file must contain complete module.lora_a / module.lora_b pairs")
    leaves = dict(nn.utils.tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    merged = []
    for name in prefixes:
        layer = leaves.get(name)
        if type(layer) is not nn.Linear:
            raise ValueError(f"LoRA target {name} is not an unmodified linear layer")
        a, b = matrices[f"{name}.lora_a"], matrices[f"{name}.lora_b"]
        output_dim, input_dim = layer.weight.shape
        if (a.ndim != 2 or a.shape[0] != input_dim or a.shape[1] < 1 or b.shape != (a.shape[1], output_dim)
                or not all(mx.issubdtype(array.dtype, mx.floating) for array in (a, b))):
            raise ValueError(f"LoRA tensor shape or dtype does not match {name}")
        rank = a.shape[1]
        adapter = LoRALinear.wrap(layer, rank, rank if alpha is None else alpha)
        adapter.lora_a, adapter.lora_b = a.astype(mx.float32), b.astype(mx.float32)
        merged.append((name, adapter.fused()))
    model.update_modules(nn.utils.tree_unflatten(merged))
    mx.eval(model.parameters())
