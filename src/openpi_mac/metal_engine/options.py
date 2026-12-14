"""Scheduling and kernel choices of the Metal engine.

Each field is one optimization that `bench/run.py --engine-option NAME=VALUE` can switch for an A/B run.
The defaults are what the policy server runs. Every option gives the same output bits except `fused_norm` and
`score_attention`, which round intermediate values differently.
"""

from __future__ import annotations

import dataclasses
import json


@dataclasses.dataclass(frozen=True)
class EngineOptions:
    # Fold the split-KV attention reduction into the split kernel (last threadgroup of a row group reduces).
    fused_reduce: bool = False
    # Evaluate GELU through a 65536-entry bf16 table instead of its pow and tanh.
    gelu_table: bool = False
    # Run a last GEMM tile of at most 16 rows on 16-row blocks instead of 32-row ones.
    short_tail: bool = False
    # Gemma MLP tiles whose launch groups are 3 and 9 tile rows (the prefix has 9) instead of a power of two.
    mlp_tiles: bool = False
    # Dispatches in the first command buffer, committed while the host still encodes the rest (0: one buffer).
    first_commit: int = 0
    # Record a concurrent encoder with explicit barriers, so independent kernels may overlap.
    concurrent: bool = False
    # Megabytes of upcoming expert weights read into the system-level cache during each denoise attention.
    prefetch_mb: float = 0.0
    # Apply the expert's gated residual and adaptive RMSNorm inside the projections around them.
    fused_norm: bool = False
    # Run the denoise attention as float32 scores, then softmax times values with this many simdgroups
    # splitting the keys (1, 3, 4, 6 or 9); 0 runs MLX's split kernel and its reduction instead.
    score_attention: int = 0
    # Project the prefix's q, k and v in one GEMM whose epilogue applies RoPE and writes the KV cache.
    prefix_qkv: bool = False
    # Drop the zero padding of SigLIP's heads as the attention kernel stores them, not in a separate copy.
    fused_unpad: bool = False
    # Layer norm with vector loads and stores.
    vector_norm: bool = False
    # Patches per threadgroup of the SigLIP patch embedding (8, 16, 32 or 64).
    patch_rows: int = 8
    # Poll the last command buffer for completion instead of sleeping until the driver wakes the thread.
    poll: bool = False
    # Run SigLIP on one command queue per camera (two queues), so one camera's kernels fill the other's gaps.
    camera_queues: bool = False
    # Prefix layers after whose KV cache the first flow step catches up on a second command queue, joined by
    # "+" ("8+15": expert layers 0-8 once prefix layer 8 has its cache, then 9-15). Empty: no overlap.
    first_step: str = ""

    @classmethod
    def parse(cls, items: list[str] | None) -> EngineOptions:
        """Defaults with NAME=VALUE overrides (JSON values)."""
        types = {f.name: type(f.default) for f in dataclasses.fields(cls)}
        values = {}
        for item in items or []:
            name, sep, text = item.partition("=")
            if not sep or name not in types:
                raise ValueError(f"expected NAME=VALUE with NAME in {sorted(types)}, got {item!r}")
            value = text if types[name] is str else json.loads(text)
            if types[name] is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is not types[name]:
                raise ValueError(f"{name} takes a {types[name].__name__}, got {text!r}")
            values[name] = value
        return cls(**values)
