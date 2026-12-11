"""Model configuration for the MLX-native pi0 / pi0.5 implementation.

Architecture numbers follow openpi (src/openpi/models/gemma.py, siglip.py, pi0_config.py; Apache-2.0).
"""

from __future__ import annotations

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True)
class GemmaConfig:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    adarms: bool = False  # pi0.5 action expert: adaptive RMSNorm conditioned on the flow time
    eps: float = 1e-6
    rope_base: float = 10_000.0


GEMMA_2B = GemmaConfig(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
GEMMA_300M = GemmaConfig(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
GEMMA_DUMMY = GemmaConfig(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)


@dataclasses.dataclass(frozen=True)
class SiglipConfig:
    """SigLIP So400m/14 at 224px, as used by PaliGemma-3B-224."""

    width: int = 1152
    depth: int = 27
    mlp_dim: int = 4304
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 224
    eps: float = 1e-6

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


SIGLIP_DUMMY = SiglipConfig(width=32, depth=2, mlp_dim=64, num_heads=4)

DType = Literal["bfloat16", "float16", "float32"]


@dataclasses.dataclass(frozen=True)
class Pi0Config:
    pi05: bool = True
    vlm: GemmaConfig = GEMMA_2B
    expert: GemmaConfig = dataclasses.replace(GEMMA_300M, adarms=True)
    vision: SiglipConfig = SiglipConfig()
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    vocab_size: int = 257_152
    num_steps: int = 10
    # Weight dtype for the transformer stacks. Norms, patch/pos embeddings and the small
    # action/time heads stay float32 as in openpi.
    dtype: DType = "bfloat16"

    @property
    def image_keys(self) -> tuple[str, ...]:
        return ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def pi05_config(**kw) -> Pi0Config:
    return Pi0Config(**kw)


def pi0_config(**kw) -> Pi0Config:
    kw.setdefault("max_token_len", 48)
    return Pi0Config(pi05=False, expert=GEMMA_300M, **kw)


def dummy_config(pi05: bool = True, **kw) -> Pi0Config:
    return Pi0Config(
        pi05=pi05,
        vlm=GEMMA_DUMMY,
        expert=dataclasses.replace(GEMMA_DUMMY, width=32, mlp_dim=64, adarms=pi05),
        vision=SIGLIP_DUMMY,
        vocab_size=512,
        max_token_len=16,
        action_horizon=8,
        **kw,
    )
