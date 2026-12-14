"""pi0 / pi0.5 in MLX.

Mirrors openpi's PI0Pytorch (src/openpi/models_pytorch/pi0_pytorch.py, Apache-2.0):
prefix = [SigLIP image tokens per camera ; language tokens * sqrt(width)] through PaliGemma,
suffix = action tokens (+ state token in pi0) through the action expert, flow matching
with Euler integration from t=1 (noise) to t=0.
"""

from __future__ import annotations

import dataclasses
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from openpi_mac.mlx_pi.config import Pi0Config
from openpi_mac.mlx_pi.gemma import KV
from openpi_mac.mlx_pi.gemma import AttentionLayout
from openpi_mac.mlx_pi.gemma import GemmaStack
from openpi_mac.mlx_pi.siglip import SiglipVision

_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


@dataclasses.dataclass
class Prefix:
    """Model-ready prefix inputs. images: [B, 224, 224, 3] in [-1, 1], one entry per camera."""

    images: list[mx.array]
    image_masks: list[mx.array]  # [B] bool each
    tokens: mx.array  # [B, L] int32
    token_mask: mx.array  # [B, L] bool


@dataclasses.dataclass
class PrefixCache:
    kv: list[KV]
    key_mask: mx.array | None  # [B, P] bool, None when every prefix token is valid
    length: mx.array | int  # number of valid prefix tokens (RoPE offset for the suffix)
    # True when valid prefix tokens sit at positions 0..length-1 (padding only at the end),
    # so suffix positions are length + arange(S) and the fused RoPE kernel can be used.
    contiguous: bool = False


def sinusoidal_time_embedding(t: mx.array, dim: int, min_period=4e-3, max_period=4.0) -> mx.array:
    frac = mx.linspace(0.0, 1.0, dim // 2, dtype=mx.float32)
    period = min_period * (max_period / min_period) ** frac
    x = (2 * math.pi / period)[None, :] * t.astype(mx.float32)[:, None]
    return mx.concatenate([mx.sin(x), mx.cos(x)], axis=-1)


def sinusoidal_time_embedding_np(t: np.ndarray, dim: int, min_period=4e-3, max_period=4.0) -> mx.array:
    """float64 host version (openpi computes this in float64 where available)."""
    frac = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** frac
    x = (2 * np.pi / period)[None, :] * np.asarray(t, dtype=np.float64)[:, None]
    return mx.array(np.concatenate([np.sin(x), np.cos(x)], axis=-1).astype(np.float32))


def scale_language(emb: mx.array, width: int, dtype: mx.Dtype) -> mx.array:
    """Gemma's input scaling emb * sqrt(width), as in openpi's JAX model, which the checkpoints
    were trained with (src/openpi/models/gemma.py: `x *= jnp.sqrt(self.embed_dim).astype(x.dtype)`):
    the constant is rounded to the compute dtype (45.25 in bf16, not 45.2548). openpi's PyTorch
    port multiplies by the exact value instead. Over 16 inputs the JAX form is also the closer
    of the two to the fp32 result (mean action rel RMS 0.0255 vs 0.0298, scripts/bf16_ablate.py)."""
    return emb.astype(dtype) * mx.array(math.sqrt(width), dtype=dtype)


class Pi0(nn.Module):
    def __init__(self, cfg: Pi0Config):
        super().__init__()
        self.cfg = cfg
        dtype = _DTYPES[cfg.dtype]
        self.vision = SiglipVision(cfg.vision, cfg.vlm.width)
        self.vision.dtype = dtype
        self.vlm = GemmaStack(cfg.vlm, cfg.vocab_size)
        self.expert = GemmaStack(cfg.expert, None)
        w = cfg.expert.width
        self.action_in_proj = nn.Linear(cfg.action_dim, w)
        self.action_out_proj = nn.Linear(w, cfg.action_dim)
        if cfg.pi05:
            self.time_mlp_in = nn.Linear(w, w)
            self.time_mlp_out = nn.Linear(w, w)
        else:
            self.state_proj = nn.Linear(cfg.action_dim, w)
            self.action_time_mlp_in = nn.Linear(2 * w, w)
            self.action_time_mlp_out = nn.Linear(w, w)
        self.dtype = dtype
        self.set_dtype_policy(dtype)

    # ------------------------------------------------------------------ precision
    def set_dtype_policy(self, dtype: mx.Dtype) -> None:
        """openpi policy: transformer weights in `dtype`; norms, patch/pos embeddings and
        the action/time heads in float32."""
        self.dtype = dtype
        self.vision.dtype = dtype

        flat = nn.utils.tree_flatten(self.parameters())
        new = []
        for path, p in flat:
            if not mx.issubdtype(p.dtype, mx.floating):
                continue
            target = mx.float32 if _keep_fp32(path) else dtype
            if p.dtype != target:
                new.append((path, p.astype(target)))
        if new:
            self.load_weights(new, strict=False)

    # ------------------------------------------------------------------ prefix
    def embed_prefix(self, prefix: Prefix) -> tuple[mx.array, mx.array]:
        """Returns (embeddings [B, P, W], valid mask [B, P])."""
        embs, masks = [], []
        n_cam = len(prefix.images)
        if n_cam:
            imgs = mx.concatenate(prefix.images, axis=0)  # one batched vision pass for all cameras
            feats = self.vision(imgs).astype(self.dtype)
            b = prefix.images[0].shape[0]
            for c in range(n_cam):
                f = feats[c * b : (c + 1) * b]
                embs.append(f)
                masks.append(mx.broadcast_to(prefix.image_masks[c][:, None], f.shape[:2]))
        lang = self.vlm.embed_tokens(prefix.tokens).astype(self.dtype)
        lang = scale_language(lang, self.cfg.vlm.width, self.dtype)
        embs.append(lang)
        masks.append(prefix.token_mask)
        return mx.concatenate(embs, axis=1), mx.concatenate(masks, axis=1)

    def prefill(self, prefix: Prefix, dense: bool = False) -> PrefixCache:
        """Compute the PaliGemma K/V cache for the prefix.

        dense=True asserts every prefix token is valid (caller trimmed padding / missing
        cameras), enabling contiguous positions (fused RoPE) and maskless attention.
        """
        x, valid = self.embed_prefix(prefix)
        if dense:
            kv = self.vlm.prefill(x, 0, None)
            return PrefixCache(kv=kv, key_mask=None, length=x.shape[1], contiguous=True)
        positions = mx.cumsum(valid.astype(mx.int32), axis=1) - 1
        # pi0/pi0.5 prefix attention is bidirectional over valid tokens (all ar flags 0), so a
        # key-padding mask suffices (rows of padding queries are never read).
        kv = self.vlm.prefill(x, positions, valid[:, None, None, :])
        return PrefixCache(kv=kv, key_mask=valid, length=valid.astype(mx.int32).sum(axis=1))

    # ------------------------------------------------------------------ suffix
    def embed_suffix(self, state: mx.array, x_t: mx.array, time_emb: mx.array):
        """time_emb: sinusoidal embedding [B, W] float32. Returns (embs, adarms_cond)."""
        act = self.action_in_proj(x_t.astype(mx.float32))
        if self.cfg.pi05:
            c = nn.silu(self.time_mlp_in(time_emb))
            cond = nn.silu(self.time_mlp_out(c))
            return act.astype(self.dtype), cond
        st = self.state_proj(state.astype(mx.float32))[:, None, :]
        t = mx.broadcast_to(time_emb[:, None, :], act.shape)
        at = self.action_time_mlp_out(nn.silu(self.action_time_mlp_in(mx.concatenate([act, t], axis=-1))))
        return mx.concatenate([st, at], axis=1).astype(self.dtype), None

    def _suffix_mask(self, cache: PrefixCache, b: int, s: int) -> mx.array | None:
        if self.cfg.pi05 and cache.key_mask is None:
            return None
        if self.cfg.pi05:
            # Suffix tokens see every valid prefix token and each other: a key-padding mask.
            keys = mx.concatenate([cache.key_mask, mx.ones((cache.key_mask.shape[0], s), dtype=mx.bool_)], axis=1)
            return keys[:, None, None, :]
        # pi0: [state | actions]; the state token cannot see the action tokens.
        ar = mx.array([1, 1] + [0] * (s - 2), dtype=mx.int32)
        cs = mx.cumsum(ar)
        suffix_blk = cs[None, :] <= cs[:, None]
        p = cache.kv[0][0].shape[2]
        pre = (
            mx.ones((b, s, p), dtype=mx.bool_)
            if cache.key_mask is None
            else mx.broadcast_to(cache.key_mask[:, None, :], (b, s, p))
        )
        return mx.concatenate([pre, mx.broadcast_to(suffix_blk[None], (b, s, s))], axis=2)[:, None]

    def time_modulations(self, time_emb: mx.array) -> list | None:
        """pi0.5: precompute every adaRMS modulation for one flow time (inference fast path)."""
        if not self.cfg.pi05:
            return None
        cond = nn.silu(self.time_mlp_out(nn.silu(self.time_mlp_in(time_emb))))
        return self.expert.modulations(cond)

    def velocity(
        self, cache: PrefixCache, state: mx.array, x_t: mx.array, time_emb: mx.array, mods: list | None = None,
        *, pack_queries: bool = False, fused_residual: bool = False, attention_layout: AttentionLayout = "plain",
        expert=None,
    ) -> mx.array:
        """The flow velocity at x_t. `expert` replaces the action expert by an equivalent module."""
        if mods is not None:
            embs = self.action_in_proj(x_t.astype(mx.float32)).astype(self.dtype)
            cond = None
        else:
            embs, cond = self.embed_suffix(state, x_t, time_emb)
        b, s, _ = embs.shape
        positions = cache.length if cache.contiguous else cache.length[:, None] + mx.arange(s)[None, :]
        mask = self._suffix_mask(cache, b, s)
        out = (expert or self.expert).decode(embs, positions, mask, cache.kv, cond, mods,
                                 attention_layout="packed" if pack_queries else attention_layout, fused_residual=fused_residual)
        out = out[:, -self.cfg.action_horizon :].astype(mx.float32)
        return self.action_out_proj(out)

    # ------------------------------------------------------------------ inference
    def sample_actions(
        self, prefix: Prefix, state: mx.array, noise: mx.array, num_steps: int | None = None, dense: bool = False
    ) -> mx.array:
        num_steps = self.cfg.num_steps if num_steps is None else num_steps
        cache = self.prefill(prefix, dense=dense)
        return self.denoise(cache, state, noise, num_steps)

    def denoise(self, cache: PrefixCache, state: mx.array, noise: mx.array, num_steps: int) -> mx.array:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        b = noise.shape[0]
        dt = -1.0 / num_steps
        x_t = noise
        for i in range(num_steps):
            t = 1.0 + i * dt
            temb = sinusoidal_time_embedding_np(np.full((b,), t), self.cfg.expert.width)
            x_t = x_t + dt * self.velocity(cache, state, x_t, temb)
        return x_t

    # ------------------------------------------------------------------ training
    def loss(
        self,
        prefix: Prefix,
        state: mx.array,
        actions: mx.array,
        noise: mx.array,
        time: mx.array,
        action_mask: mx.array | None = None,
        knowledge_insulation: bool = False,
    ) -> mx.array:
        """Flow-matching loss, as openpi: x_t = t*noise + (1-t)*actions, target u = noise - actions.

        knowledge_insulation=True stops action-loss gradients at the prefix K/V (pi0.5 KI):
        the VLM is then only trained by whatever language/FAST loss the caller adds.
        """
        cache = self.prefill(prefix)
        if knowledge_insulation:
            cache = dataclasses.replace(cache, kv=[(mx.stop_gradient(k), mx.stop_gradient(v)) for k, v in cache.kv])
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        u_t = noise - actions
        temb = sinusoidal_time_embedding(time, self.cfg.expert.width)
        v_t = self.velocity(cache, state, x_t, temb)
        err = mx.square(v_t - u_t)
        if action_mask is not None:
            err = err * action_mask[..., None]
            return err.sum() / mx.maximum(action_mask.sum() * err.shape[-1], 1)
        return err.mean()


def _keep_fp32(path: str) -> bool:
    """Parameters that openpi keeps in float32 under bf16 precision."""
    if path.endswith((".lora_a", ".lora_b")):
        return True
    if not (path.startswith("vision.") or path.startswith("vlm.") or path.startswith("expert.")):
        return True  # action_in/out, time / state MLPs (outside PaliGemmaWithExpertModel)
    if "patch_embedding" in path or "position_embedding" in path:
        return True
    parts = path.split(".")
    # Gemma norms: input_layernorm / post_attention_layernorm / final norm (incl. adaRMS dense).
    return path.startswith(("vlm.", "expert.")) and any(
        p in ("input_layernorm", "post_attention_layernorm", "norm") for p in parts
    )
