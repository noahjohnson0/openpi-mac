"""Inference runtime: preprocessing, prefix trimming, compiled denoising, optional quantization."""

from __future__ import annotations

import dataclasses
import math
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from openpi_mac.mlx_pi.model import Pi0
from openpi_mac.mlx_pi.model import Prefix
from openpi_mac.mlx_pi.model import PrefixCache
from openpi_mac.mlx_pi.model import scale_language
from openpi_mac.mlx_pi.model import sinusoidal_time_embedding_np
from openpi_mac.mlx_pi.rtc import DEFAULT_GUIDANCE_WEIGHT
from openpi_mac.mlx_pi.rtc import guidance_scale
from openpi_mac.mlx_pi.rtc import guided_velocity
from openpi_mac.mlx_pi.rtc import prefix_weights
from openpi_mac.tokenizer import PaligemmaTokenizer


def resize_with_pad(img: np.ndarray, size: int = 224) -> np.ndarray:
    """openpi image_tools.resize_with_pad: keep aspect, bilinear, center-pad with black. uint8 HWC."""
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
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
    h, w = img.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)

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

    Same math as nn.Linear (y = x @ W.T). On M5, MLX sends a thin (M <= 64) x @ W.T to its
    `thin` GEMM kernel while a thin x @ W with W in [K, N] layout goes to the regular matmul-unit
    kernel, which streams the weight faster. The 50-row action-expert matmuls are such GEMMs.
    """

    def __init__(self, weight_out_in: mx.array):
        super().__init__()
        self.weight_kn = mx.contiguous(weight_out_in.T)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight_kn


def kn_layout(model: Pi0, parts=("expert",)) -> int:
    """Inference-only: store the bias-free float Linear weights of `parts` in [K, N] layout
    (KNLinear). Call after fuse_projections() and instead of quantize() on the same part.
    Returns the number of layers changed."""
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


@dataclasses.dataclass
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
    lerobot_preprocessing: bool = False


class Policy:
    """Batch-1 robot policy: images + prompt + normalized state -> action chunk [H, action_dim].

    Missing cameras are dropped (openpi masks them; identical result, less compute).
    """

    def __init__(self, model: Pi0, tokenizer: PaligemmaTokenizer | None = None, cfg: PolicyConfig | None = None):
        self.model = model
        self.cfg = cfg or PolicyConfig()
        self.tok = tokenizer or PaligemmaTokenizer(model.cfg.max_token_len)
        n, w = self.cfg.num_steps, model.cfg.expert.width
        self._temb = [sinusoidal_time_embedding_np(np.array([1.0 - i / n]), w) for i in range(n)]
        # pi0.5: the adaRMS modulations depend only on t, which is a fixed grid -> precompute.
        self._mods = [model.time_modulations(t) for t in self._temb] if model.cfg.pi05 else [None] * n
        mx.eval(self._mods)
        self._prefill = mx.compile(self._prefill_impl) if self.cfg.compile else self._prefill_impl
        self._denoise = mx.compile(self._denoise_impl) if self.cfg.compile else self._denoise_impl
        self.last_timing: dict[str, float] = {}

    # Pure functions of arrays so mx.compile can trace them.
    def _prefill_impl(self, images: mx.array, tokens: mx.array, key_mask: mx.array | None) -> list[mx.array]:
        m = self.model
        feats = m.vision(images).astype(m.dtype)  # [n_cam, 256, W], cameras batched
        img = feats.reshape(1, -1, feats.shape[-1])
        embeddings = m.vlm.embed_tokens(tokens)
        if self.cfg.lerobot_preprocessing:
            lang = (embeddings.astype(mx.float32) * math.sqrt(m.cfg.vlm.width)).astype(m.dtype)
        else:
            lang = scale_language(embeddings, m.cfg.vlm.width, m.dtype)
        x = mx.concatenate([img, lang], axis=1)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        return [t for kv in m.vlm.prefill(x, 0, mask) for t in kv]

    def _denoise_impl(self, kv_flat, key_mask, length, state, noise, target=None, weights=None, scales=None):
        m = self.model
        kv = [(kv_flat[2 * i], kv_flat[2 * i + 1]) for i in range(len(kv_flat) // 2)]
        cache = PrefixCache(kv=kv, key_mask=key_mask, length=length, contiguous=True)
        dt = -1.0 / self.cfg.num_steps
        x_t = noise
        for i in range(self.cfg.num_steps):
            def velocity(x, i=i):
                return m.velocity(cache, state, x, self._temb[i], self._mods[i])

            v = velocity(x_t) if target is None else guided_velocity(
                velocity, x_t, 1.0 - i / self.cfg.num_steps, target, weights, scales[i]
            )
            x_t = x_t + dt * v
        return x_t

    def prepare(self, images: dict[str, np.ndarray], prompt: str, state: np.ndarray):
        keys = [k for k in self.model.cfg.image_keys if k in images and images[k] is not None]
        preprocess = lerobot_pixels if self.cfg.lerobot_preprocessing else to_model_pixels
        pix = mx.array(np.stack([preprocess(images[k]) for k in keys]))
        state = np.asarray(state, dtype=np.float32)
        padded = np.zeros(self.model.cfg.action_dim, dtype=np.float32)
        padded[: len(state)] = state
        # openpi tokenizes the *unpadded* state (TokenizePrompt runs before PadStatesAndActions).
        state_in_prompt = self.model.cfg.pi05 if self.cfg.discrete_state_input is None else self.cfg.discrete_state_input
        tokens, mask = self.tok.tokenize(prompt, state if state_in_prompt else None)
        tokens = tokens[mask.astype(bool)].astype(np.int32)
        n_tok = len(tokens)
        b = self.cfg.token_bucket
        if b:
            total = -(-n_tok // b) * b
            tokens = np.pad(tokens, (0, total - n_tok))
            n_img = len(keys) * self.model.cfg.vision.num_patches
            key_mask = np.zeros(n_img + total, dtype=bool)
            key_mask[: n_img + n_tok] = True
            key_mask = mx.array(key_mask[None])
            length = mx.array([n_img + n_tok], dtype=mx.int32)
        else:
            key_mask, length = None, len(keys) * self.model.cfg.vision.num_patches + n_tok
        return pix, mx.array(tokens[None]), key_mask, length, mx.array(padded[None])

    def __call__(self, images: dict[str, np.ndarray], prompt: str, state: np.ndarray, noise: np.ndarray | None = None,
                 action_dim: int | None = None, *, previous_actions: np.ndarray | None = None,
                 delay: int = 0, guidance_weight: float = DEFAULT_GUIDANCE_WEIGHT) -> np.ndarray:
        """Sample actions, optionally with RTC from an aligned, normalized previous suffix.

        Row zero of previous_actions corresponds to the current observation. Only
        the supplied action dimensions are guided. The first delay rows (up to the
        available overlap) are copied into the final chunk to preserve them exactly.
        """
        t0 = time.perf_counter()
        pix, tokens, key_mask, length, st = self.prepare(images, prompt, state)
        h, d = self.model.cfg.action_horizon, self.model.cfg.action_dim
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
        kv = self._prefill(pix, tokens, key_mask)
        mx.eval(kv)
        t2 = time.perf_counter()
        actions = self._denoise(kv, key_mask, length, st, nz, *rtc_args)
        mx.eval(actions)
        t3 = time.perf_counter()
        self.last_timing = {"prep_ms": (t1 - t0) * 1e3, "prefill_ms": (t2 - t1) * 1e3, "denoise_ms": (t3 - t2) * 1e3}
        out = np.array(actions[0])
        if frozen:
            out[:frozen, :prior.shape[1]] = prior[:frozen]
        return out[:, :action_dim] if action_dim else out
