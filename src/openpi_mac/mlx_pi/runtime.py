"""Inference runtime: preprocessing, prefix trimming, compiled denoising, optional quantization."""

from __future__ import annotations

from concurrent.futures import Future
import dataclasses
import logging
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from openpi_mac.mlx_pi.config import GEMMA_2B
from openpi_mac.mlx_pi.config import SiglipConfig
from openpi_mac.mlx_pi.expert_linear import ExpertLinear, set_expert_linears
from openpi_mac.mlx_pi.gemma import AttentionLayout
from openpi_mac.mlx_pi.model import Pi0
from openpi_mac.mlx_pi.model import Prefix
from openpi_mac.mlx_pi.model import PrefixCache
from openpi_mac.mlx_pi.model import scale_language
from openpi_mac.mlx_pi.model import sinusoidal_time_embedding_np
from openpi_mac.mlx_pi.prefill_quant import PrefillQuant
from openpi_mac.mlx_pi.prefill_quant import quantize_prefill
from openpi_mac.mlx_pi.rtc import DEFAULT_GUIDANCE_WEIGHT
from openpi_mac.mlx_pi.rtc import guidance_scale
from openpi_mac.mlx_pi.rtc import guided_velocity
from openpi_mac.mlx_pi.rtc import prefix_weights
from openpi_mac.tokenizer import PaligemmaTokenizer


if TYPE_CHECKING:
    from openpi_mac.ane.runtime import AneVision


@dataclasses.dataclass(frozen=True)
class PendingVision:
    """Submitted vision work and the views still to be encoded on the GPU."""

    encoder: AneVision
    result: Future[np.ndarray]
    gpu_pixels: np.ndarray
    camera_count: int


def resize_with_pad(img: np.ndarray, size: int = 224) -> np.ndarray:
    """openpi image_tools.resize_with_pad: keep aspect, bilinear, center-pad with black. uint8 HWC."""
    if img.ndim != 3 or img.shape[-1] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("expected a nonempty HWC RGB image")
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    ratio = max(w / size, h / size)
    rh, rw = max(1, int(h / ratio)), max(1, int(w / ratio))
    small = np.asarray(Image.fromarray(img).resize((rw, rh), Image.BILINEAR))
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = small
    return out


def to_model_pixels(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return resize_with_pad(img).astype(np.float32) / 127.5 - 1.0


def lerobot_pixels(img: np.ndarray, size: int = 224) -> np.ndarray:
    """LeRobot π0.5 float bilinear resize, with align_corners=False and no antialiasing."""
    if img.ndim != 3 or img.shape[-1] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("expected a nonempty HWC RGB image")
    h, w = img.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = max(1, int(h / ratio)), max(1, int(w / ratio))

    def coordinates(source, dest):
        points = ((np.arange(dest, dtype=np.float32) + 0.5) * (source / dest) - 0.5).clip(0, source - 1)
        left = points.astype(np.intp)
        return left, np.minimum(left + 1, source - 1), points - left.astype(np.float32)

    pixels = img.astype(np.float32) / 255.0
    i, j, weight = coordinates(w, rw)
    horizontal = pixels[:, i] * (1 - weight[:, None]) + pixels[:, j] * weight[:, None]
    i, j, weight = coordinates(h, rh)
    resized = horizontal[i] * (1 - weight[:, None, None]) + horizontal[j] * weight[:, None, None]
    out = np.full((size, size, 3), -1, dtype=np.float32)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = resized * 2.0 - 1.0
    return out


def fuse_projections(model: Pi0, parts=("vlm", "expert")) -> None:
    """Inference-only: merge q/k/v and gate/up projections into single matmuls (fewer kernels,
    better shapes for the 50-row expert matmuls). Call before quantize()."""

    def cat(*lins):
        if any("lora_a" in linear for linear in lins):
            raise ValueError("merge LoRA adapters before fusing projections")
        w = mx.concatenate([l.weight for l in lins], axis=0)
        out = nn.Linear(w.shape[1], w.shape[0], bias=False)
        out.weight = w
        return out

    for p in parts:
        for layer in getattr(model, p).layers:
            a, m = layer.self_attn, layer.mlp
            a.qkv_proj = cat(a.q_proj, a.k_proj, a.v_proj)
            for n in ("q_proj", "k_proj", "v_proj"):
                delattr(a, n)
            m.gate_up_proj = cat(m.gate_proj, m.up_proj)
            for n in ("gate_proj", "up_proj"):
                delattr(m, n)
    mx.eval(model.parameters())


class KNLinear(nn.Module):
    """Bias-free Linear with the weight stored [in, out] (K x N) instead of [out, in].

    Same math as nn.Linear (y = x @ W.T). On M5 the layout can change kernel dispatch
    for both prefill and thin expert GEMMs. See the measured trade-offs in docs/PERF.md.
    """

    def __init__(self, weight_out_in: mx.array):
        super().__init__()
        self.weight_kn = mx.contiguous(weight_out_in.T)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight_kn


def kn_layout(model: Pi0, parts=("expert",)) -> int:
    """Inference-only: store the bias-free float Linear weights of `parts` in [K, N] layout
    (KNLinear). Call after fuse_projections() and instead of quantize() on the same part.
    Returns the number of linear modules changed."""
    n = 0
    for p in parts:
        for layer in getattr(model, p).layers:
            for mod in (layer.self_attn, layer.mlp):
                for name, child in list(mod.children().items()):
                    if type(child) is nn.Linear and "bias" not in child:
                        setattr(mod, name, KNLinear(child.weight))
                        n += 1
    mx.eval(model.parameters())
    return n


def quantize(model: Pi0, bits: int = 8, group_size: int = 64, scope: str = "vlm") -> None:
    """Quantize Linear layers. scope: 'vlm' (PaliGemma LM), 'vlm+vision', 'expert', or 'all'.

    The prefill is compute-bound (quantized matmuls are slower there); the 50-row expert
    decode is bandwidth/launch-bound, so 'expert' is the scope that buys latency.

    Small heads and adaRMS modulation layers stay in float.
    """
    parts = {"vlm": ["vlm"], "vlm+vision": ["vlm", "vision"], "expert": ["expert"], "all": ["vlm", "vision", "expert"]}[scope]

    def pred(path: str, m: nn.Module) -> bool:
        if not isinstance(m, nn.Linear) or "layernorm" in path or path.endswith("norm.dense"):
            return False
        return m.weight.shape[-1] % group_size == 0

    for p in parts:
        nn.quantize(getattr(model, p), group_size=group_size, bits=bits, class_predicate=pred)
    mx.eval(model.parameters())


@dataclasses.dataclass(frozen=True)
class PolicyConfig:
    num_steps: int = 10
    compile: bool = True
    # Pad prompt tokens up to a multiple of this (masked) so compiled graphs see few shapes;
    # pi0.5 prompts change length with the discretized state. 0 = trim exactly (no mask).
    token_bucket: int = 32
    # pi0.5 puts the discretized state in the prompt ("Task: ..., State: ...;\nAction: ").
    # openpi's pi05_libero is trained with discrete_state_input=False: prompt only, state unused.
    # None = the openpi default for the model (True for pi0.5).
    discrete_state_input: bool | None = None
    expert_attention: AttentionLayout = "plain"
    expert_linear: ExpertLinear | None = None
    prefill_quant: PrefillQuant | None = None
    prefill_calibration: str | None = None
    smooth_alpha: float = 0.5
    hadamard_down: bool = False
    siglip_pad_heads: bool = False
    image_keep_ratio: float = 1.0
    # SigLIP GELU in float32 (as PyTorch computes it). False = bf16 GELU, used for the published LIBERO run.
    siglip_gelu_fp32: bool = True
    split_prefill: bool = False
    fused_prefix_attention: bool = False
    fused_vlm_norm: bool = False
    fused_expert_residual: bool = False
    evaluation: Literal["separate", "overlap"] = "separate"
    # Export this Core ML package from the same checkpoint as the MLX policy.
    ane_model: str | Path | None = None
    ane_cameras: int | None = None  # None with ane_model sends every camera to the ANE.
    ane_gemma: str | Path | None = None  # Optional directory of per-layer MLP blocks.
    lerobot_preprocessing: bool = False

    def __post_init__(self):
        if self.num_steps < 1 or self.token_bucket < 0:
            raise ValueError("steps must be positive and token bucket nonnegative")
        if not 0 < self.image_keep_ratio <= 1:
            raise ValueError("image_keep_ratio must be in (0, 1]")
        if self.split_prefill and (self.image_keep_ratio != 1 or self.ane_model or self.ane_gemma):
            raise ValueError("split prefill requires MLX prefill with full image retention")
        if self.fused_prefix_attention and self.ane_gemma:
            raise ValueError("fused prefix attention requires MLX Gemma")
        if self.image_keep_ratio != 1 and (self.ane_model is not None or self.ane_gemma is not None):
            raise ValueError("image token pruning requires MLX vision and Gemma")


class Policy:
    """Batch-1 robot policy: images + prompt + normalized state -> action chunk [H, action_dim].

    Missing cameras are dropped (openpi masks them; identical result, less compute).
    """

    def __init__(self, model: Pi0, tokenizer: PaligemmaTokenizer | None = None, cfg: PolicyConfig | None = None,
                 *, adapter: str | Path | None = None):
        self.cfg = cfg or PolicyConfig()
        if adapter is not None:
            from openpi_mac.mlx_pi.lora import load_adapter

            use_state = load_adapter(model, adapter)
            if self.cfg.discrete_state_input is None and use_state is not None:
                self.cfg = dataclasses.replace(self.cfg, discrete_state_input=use_state)
        self.model = model
        self.tok = tokenizer or PaligemmaTokenizer(model.cfg.max_token_len)
        if self.cfg.prefill_calibration is not None and self.cfg.prefill_quant is None:
            raise ValueError("prefill_calibration requires prefill_quant")
        if self.cfg.hadamard_down and self.cfg.prefill_quant is None:
            raise ValueError("Hadamard down projections require prefill quantization")
        if self.cfg.prefill_quant is not None:
            if self.cfg.ane_model is not None or self.cfg.ane_gemma is not None:
                raise ValueError("prefill quantization requires MLX vision and Gemma")
            quantize_prefill(
                model, self.cfg.prefill_calibration, self.cfg.smooth_alpha,
                grouped_down=self.cfg.prefill_quant == "metal-int8" and model.cfg.action_horizon == 10,
                hadamard_down=self.cfg.hadamard_down,
            )
            kn_layout(model, parts=("vlm",))  # The remaining BF16 linears.
        if self.cfg.expert_linear:
            if model.dtype != mx.bfloat16 and self.cfg.expert_linear != "gemv-wide":
                raise ValueError("expert projection variants require a BF16 model")
            set_expert_linears(model.expert, self.cfg.expert_linear)
        self._ane = None
        self._gemma = None
        self._reported_fallback = False
        if self.cfg.ane_cameras is not None and (self.cfg.ane_model is None or self.cfg.ane_cameras < 1):
            raise ValueError("ane_cameras requires ane_model and must be positive")
        if self.cfg.ane_model is not None:
            from openpi_mac.ane.runtime import AneVision

            if model.cfg.vision != SiglipConfig() or model.cfg.vlm.width != GEMMA_2B.width:
                raise ValueError("ANE vision expects SigLIP So400m/14-224 with a 2048-wide projector")
            self._ane = AneVision(self.cfg.ane_model, model.vision)
        if self.cfg.ane_gemma is not None:
            from openpi_mac.ane.gemma import GemmaPrefill

            self._gemma = GemmaPrefill(model.vlm, self.cfg.ane_gemma, self.cfg.compile)
        n, w = self.cfg.num_steps, model.cfg.expert.width
        self._temb = [sinusoidal_time_embedding_np(np.array([1.0 - i / n]), w) for i in range(n)]
        # pi0.5: the adaRMS modulations depend only on t, which is a fixed grid -> precompute.
        self._mods = [model.time_modulations(t) for t in self._temb] if model.cfg.pi05 else [None] * n
        mx.eval(self._mods)
        if self.cfg.split_prefill and self.cfg.compile:
            self._vision = mx.compile(self._encode)
            self._text_prefill = mx.compile(self._prefill_tokens)
            self._prefill = self._prefill_split
        else:
            self._prefill = mx.compile(self._prefill_impl) if self.cfg.compile else self._prefill_impl
        if self._ane is not None or self._gemma is not None:
            self._vision = mx.compile(self._encode) if self.cfg.compile else self._encode
            self._language = mx.compile(self._embed_language) if self.cfg.compile else self._embed_language
            self._feature_prefill = mx.compile(self._prefill_features) if self.cfg.compile else self._prefill_features
        self._denoise = mx.compile(self._denoise_impl) if self.cfg.compile else self._denoise_impl
        self.last_timing: dict[str, float] = {}

    # Pure functions of arrays so mx.compile can trace them.
    def _prefill_impl(self, images: mx.array, tokens: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        return self._prefill_embedded(images, self._embed_language(tokens), key_mask)

    def _prefill_split(self, images: mx.array, tokens: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        return self._text_prefill(self._vision(images), tokens, key_mask)

    def _prefill_tokens(self, feats: mx.array, tokens: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        return self._prefill_features(feats, self._embed_language(tokens), key_mask)

    def _embed_language(self, tokens: mx.array) -> mx.array:
        m = self.model
        embeddings = m.vlm.embed_tokens(tokens)
        if self.cfg.lerobot_preprocessing:
            return (embeddings.astype(mx.float32) * math.sqrt(m.cfg.vlm.width)).astype(m.dtype)
        return scale_language(embeddings, m.cfg.vlm.width, m.dtype)

    def _prefill_embedded(self, images: mx.array, lang: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        full = self.model.cfg.vision.num_patches
        if self.image_tokens_per_camera == full:
            return self._prefill_features(self._encode(images), lang, key_mask)
        feats, selected = self.model.vision(
            images, pad_heads=self.cfg.siglip_pad_heads, gelu_fp32=self.cfg.siglip_gelu_fp32,
            keep_tokens=self.image_tokens_per_camera,
        )
        image_positions = selected.astype(mx.int32) + full * mx.arange(images.shape[0])[:, None]
        text_positions = full * images.shape[0] + mx.arange(lang.shape[1])
        positions = mx.concatenate([image_positions.reshape(-1), text_positions])[None]
        return self._prefill_features(feats, lang, key_mask, positions)

    @property
    def image_tokens_per_camera(self) -> int:
        return max(1, round(self.model.cfg.vision.num_patches * self.cfg.image_keep_ratio))

    def _encode(self, images: mx.array) -> mx.array:
        return self.model.vision(images, pad_heads=self.cfg.siglip_pad_heads, gelu_fp32=self.cfg.siglip_gelu_fp32)

    def _prefill_features(self, feats: mx.array, lang: mx.array, key_mask: mx.array | None,
                          positions=0) -> list[mx.array]:
        img = feats.astype(self.model.dtype).reshape(1, -1, feats.shape[-1])
        x = mx.concatenate([img, lang], axis=1)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        kv = self.model.vlm.prefill(x, positions, mask, fused_norm=self.cfg.fused_vlm_norm,
                                    fused_attention=self.cfg.fused_prefix_attention)
        return [tensor for pair in kv for tensor in pair]

    def _prefill_selected(self, feats: mx.array, lang: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        if self._gemma is None:
            return self._feature_prefill(feats, lang, key_mask)
        if feats.shape[0] * feats.shape[1] + lang.shape[1] != self._gemma.tokens:
            if not self._reported_fallback:
                logging.info("Running Gemma prefix on MLX for unmatched ANE token count")
                self._reported_fallback = True
            return self._feature_prefill(feats, lang, key_mask)
        img = feats.astype(self.model.dtype).reshape(1, -1, feats.shape[-1])
        hidden = mx.concatenate([img, lang], axis=1)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        return self._gemma(hidden, mask)

    def _prefill_pending(self, pending: PendingVision, tokens: mx.array, key_mask: mx.array | None):
        lang = self._language(tokens)
        gpu_feats = self._vision(mx.array(pending.gpu_pixels)) if len(pending.gpu_pixels) else None
        # Submit independent GPU work before blocking on the ANE.
        mx.async_eval(lang, *([gpu_feats] if gpu_feats is not None else []))
        feats = mx.array(pending.result.result()).astype(self.model.dtype)
        if gpu_feats is not None:
            feats = mx.concatenate([feats, gpu_feats.astype(self.model.dtype)], axis=0)
        return self._prefill_selected(feats, lang, key_mask)

    def _denoise_impl(self, kv_flat, key_mask, length, state, noise, target=None, weights=None, scales=None):
        m = self.model
        kv = [(kv_flat[2 * i], kv_flat[2 * i + 1]) for i in range(len(kv_flat) // 2)]
        cache = PrefixCache(kv=kv, key_mask=key_mask, length=length, contiguous=True)
        dt = -1.0 / self.cfg.num_steps
        x_t = noise
        for i in range(self.cfg.num_steps):
            def velocity(x, i=i):
                return m.velocity(
                    cache, state, x, self._temb[i], self._mods[i],
                    attention_layout=self.cfg.expert_attention,
                    # The inference-only Metal residual kernel has no backward rule.
                    fused_residual=self.cfg.fused_expert_residual and target is None,
                )

            v = velocity(x_t) if target is None else guided_velocity(
                velocity, x_t, 1.0 - i / self.cfg.num_steps, target, weights, scales[i]
            )
            x_t = x_t + dt * v
        return x_t

    def _pixels(self, images: dict[str, np.ndarray]) -> np.ndarray:
        keys = [k for k in self.model.cfg.image_keys if k in images and images[k] is not None]
        if not keys:
            raise ValueError("at least one recognized camera is required")
        preprocess = lerobot_pixels if self.cfg.lerobot_preprocessing else to_model_pixels
        return np.stack([preprocess(images[k]) for k in keys])

    def submit_vision(self, images: dict[str, np.ndarray]) -> PendingVision:
        """Start encoding an available observation before calling the policy on it."""
        if self._ane is None:
            raise ValueError("submit_vision requires an ANE model")
        return self._ane.submit(self._pixels(images), self.cfg.ane_cameras)

    def prepare(self, images: dict[str, np.ndarray], prompt: str, state: np.ndarray):
        pix = mx.array(self._pixels(images))
        return pix, *self._prepare_prompt(len(pix), prompt, state)

    def _prepare_prompt(self, camera_count: int, prompt: str, state: np.ndarray):
        state = np.asarray(state)
        if state.ndim != 1 or state.size > self.model.cfg.action_dim:
            raise ValueError("expected one state vector within the model action dimension")
        padded = np.zeros(self.model.cfg.action_dim, dtype=np.float32)
        padded[: len(state)] = state
        # openpi tokenizes the *unpadded* state (TokenizePrompt runs before PadStatesAndActions).
        state_in_prompt = self.model.cfg.pi05 if self.cfg.discrete_state_input is None else self.cfg.discrete_state_input
        tokens, mask = self.tok.tokenize(prompt, state if state_in_prompt else None)
        tokens = tokens[mask.astype(bool)].astype(np.int32)
        n_tok = len(tokens)
        b = self.cfg.token_bucket
        # Suffix RoPE starts at the unpruned prefix length. The mask tracks stored keys.
        length = camera_count * self.model.cfg.vision.num_patches + n_tok
        if b:
            total = -(-n_tok // b) * b
            tokens = np.pad(tokens, (0, total - n_tok))
            n_img = camera_count * self.image_tokens_per_camera
            key_mask = np.zeros(n_img + total, dtype=bool)
            key_mask[: n_img + n_tok] = True
            key_mask = mx.array(key_mask[None])
            length = mx.array([length], dtype=mx.int32)
        else:
            key_mask = None
        return mx.array(tokens[None]), key_mask, length, mx.array(padded[None])

    def __call__(
        self, images: dict[str, np.ndarray] | PendingVision, prompt: str, state: np.ndarray,
        noise: np.ndarray | None = None, action_dim: int | None = None, *,
        previous_actions: np.ndarray | None = None, delay: int = 0, guidance_weight: float = DEFAULT_GUIDANCE_WEIGHT,
    ) -> np.ndarray:
        actions, timing = self.infer_with_timing(images, prompt, state, noise, action_dim,
                                                 previous_actions=previous_actions, delay=delay,
                                                 guidance_weight=guidance_weight)
        self.last_timing = timing
        return actions

    def close(self):
        for encoder in (self._ane, self._gemma):
            if encoder is not None:
                encoder.close()

    def infer_with_timing(self, images, prompt, state, noise=None, action_dim=None, *,
                          previous_actions=None, delay=0, guidance_weight=DEFAULT_GUIDANCE_WEIGHT):
        """Optionally guide the expert using an aligned suffix in normalized action units."""
        t0 = time.perf_counter()
        h, d = self.model.cfg.action_horizon, self.model.cfg.action_dim
        if action_dim is not None and not 1 <= action_dim <= d:
            raise ValueError("action_dim outside model output dimensions")
        if noise is not None:
            noise = np.asarray(noise, dtype=np.float32)
            if noise.shape == (h, d):
                noise = noise[None]
            if noise.shape != (1, h, d):
                raise ValueError(f"expected noise with shape {(1, h, d)} or {(h, d)}")
        if isinstance(images, PendingVision):
            if self._ane is None or images.encoder is not self._ane:
                raise ValueError("vision work must come from this policy's submit_vision")
            pending = images
        else:
            pending = None if self._ane is None else self.submit_vision(images)
        if pending is None:
            pix, tokens, key_mask, length, st = self.prepare(images, prompt, state)
        else:
            tokens, key_mask, length, st = self._prepare_prompt(pending.camera_count, prompt, state)
        nz = mx.array(noise) if noise is not None else mx.random.normal((1, h, d))
        rtc_args = ()
        frozen = 0
        if previous_actions is not None:
            prior = np.asarray(previous_actions, dtype=np.float32)
            if prior.ndim != 2 or prior.shape[0] > h or not 0 < prior.shape[1] <= d or not np.isfinite(prior).all():
                raise ValueError("previous_actions must be finite with shape [overlap <= horizon, 1..action_dim]")
            if isinstance(delay, (bool, np.bool_)) or not isinstance(delay, (int, np.integer)) or delay < 0:
                raise ValueError("RTC delay must be a nonnegative integer")
            if not math.isfinite(guidance_weight) or guidance_weight < 0:
                raise ValueError("RTC guidance_weight must be finite and nonnegative")
            overlap, dims = prior.shape
            frozen = min(delay, overlap)
            if overlap and guidance_weight:
                target = np.zeros((1, h, d), dtype=np.float32)
                target[0, :overlap, :dims] = prior
                weights = np.zeros((1, h, d), dtype=np.float32)
                weights[0, :, :dims] = prefix_weights(h, overlap, delay)[:, None]
                scales = [guidance_scale(1.0 - i / self.cfg.num_steps, guidance_weight)
                          for i in range(self.cfg.num_steps)]
                rtc_args = (mx.array(target), mx.array(weights), mx.array(scales, dtype=mx.float32))
        t1 = time.perf_counter()
        if pending is not None:
            kv = self._prefill_pending(pending, tokens, key_mask)
        elif self._gemma is not None:
            kv = self._prefill_selected(self._vision(pix), self._language(tokens), key_mask)
        else:
            kv = self._prefill(pix, tokens, key_mask)
        overlap = self.cfg.evaluation == "overlap" and not rtc_args
        if overlap:
            # Start GPU prefill while the host constructs the denoise graph.
            mx.async_eval(kv)
            actions = self._denoise(kv, key_mask, length, st, nz)
        mx.eval(kv)
        t2 = time.perf_counter()
        if not overlap:
            actions = self._denoise(kv, key_mask, length, st, nz, *rtc_args)
        mx.eval(actions)
        t3 = time.perf_counter()
        timing = {
            "prep_ms": (t1 - t0) * 1e3,
            "prefill_ms": (t2 - t1) * 1e3,
            "denoise_ms": (t3 - t2) * 1e3,
        }
        out = np.array(actions[0])
        if frozen:
            out[:frozen, :prior.shape[1]] = prior[:frozen]
        return out[:, :action_dim], timing
