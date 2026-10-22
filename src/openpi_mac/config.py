"""Configs for the Apple Silicon port.

Gemma variant table copied from openpi/models/gemma.py (Apache-2.0) so this package
does not import JAX/Flax.
"""

import dataclasses
import os
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class GemmaConfig:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def get_gemma_config(variant: str) -> GemmaConfig:
    if variant == "dummy":
        return GemmaConfig(width=64, depth=4, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
    if variant.startswith("gemma_300m"):
        return GemmaConfig(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
    if variant.startswith("gemma_2b"):
        return GemmaConfig(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
    raise ValueError(f"Unknown variant {variant}")


@dataclasses.dataclass
class Pi0Config:
    """Subset of openpi.models.pi0_config.Pi0Config used by the PyTorch model."""

    pi05: bool = True
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    # "bfloat16" or "float32" (openpi default bf16 with norms/patch-embed kept fp32)
    dtype: str = "bfloat16"
    # None disables torch.compile (the safe default on MPS).
    pytorch_compile_mode: str | None = None
    # "eager" (upstream) or "sdpa" (torch.nn.functional.scaled_dot_product_attention).
    attn_impl: str = "sdpa"


DATA_HOME = Path(os.environ.get("OPENPI_MAC_HOME", Path.home() / ".cache" / "openpi-mac"))
CHECKPOINT_DIR = DATA_HOME / "pi05_base"
TOKENIZER_PATH = DATA_HOME / "paligemma_tokenizer.model"
