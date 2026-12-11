"""Layer-by-layer comparison of the MLX model against a PyTorch reference dump
(scripts/dump_reference.py)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from openpi_mac.mlx_pi.model import Pi0
from openpi_mac.mlx_pi.model import Prefix
from openpi_mac.mlx_pi.model import sinusoidal_time_embedding_np


def metrics(ours: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    a = np.asarray(ours, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    err = np.abs(a - b)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return {
        "max_abs": float(err.max()),
        "rel_max": float(err.max() / (np.abs(b).max() + 1e-30)),
        "rel_rms": float(np.sqrt((err**2).mean()) / (np.sqrt((b**2).mean()) + 1e-30)),
        "cos": cos,
    }


def prefix_from_ref(ref, dense: bool) -> Prefix:
    imgs = [mx.array(ref[f"pixels{i}"]) for i in range(3)]
    ones = mx.ones((1,), dtype=mx.bool_)
    tokens, mask = ref["tokens"], ref["token_mask"].astype(bool)
    if dense:
        n = int(ref["n_valid_tokens"])
        tokens, mask = tokens[:, :n], mask[:, :n]
    return Prefix(images=imgs, image_masks=[ones] * 3, tokens=mx.array(tokens.astype(np.int32)), token_mask=mx.array(mask))


def compare(model: Pi0, ref, dense: bool = True, num_steps: int = 10) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    n_tok = int(ref["n_valid_tokens"])
    n_img = 3 * model.cfg.vision.num_patches
    prefix = prefix_from_ref(ref, dense)

    feats = model.vision(mx.concatenate(prefix.images, axis=0))
    mx.eval(feats)
    for i in range(3):
        out[f"vision_cam{i}"] = metrics(np.array(feats[i].astype(mx.float32)), ref[f"img{i}"][0])

    cache = model.prefill(prefix, dense=dense)
    valid = np.r_[np.arange(n_img), n_img + np.arange(n_tok)]
    for i, (k, v) in enumerate(cache.kv):
        kk = np.array(k.astype(mx.float32))[:, :, : n_img + n_tok] if dense else np.array(k.astype(mx.float32))[:, :, valid]
        vv = np.array(v.astype(mx.float32))[:, :, : n_img + n_tok] if dense else np.array(v.astype(mx.float32))[:, :, valid]
        out[f"prefix_k{i}"] = metrics(kk, ref[f"k{i}"][:, :, valid])
        out[f"prefix_v{i}"] = metrics(vv, ref[f"v{i}"][:, :, valid])

    # First denoise step, layer by layer.
    state = mx.array(ref["state"])
    noise = mx.array(ref["noise"])
    temb = sinusoidal_time_embedding_np(np.ones(1), model.cfg.expert.width)
    x, cond = model.embed_suffix(state, noise, temb)
    s = x.shape[1]
    positions = cache.length if cache.contiguous else cache.length[:, None] + mx.arange(s)[None]
    mask = model._suffix_mask(cache, 1, s)
    for i, layer in enumerate(model.expert.layers):
        x, _ = layer(x, positions, mask, cond, cache.kv[i])
        out[f"expert_layer{i}"] = metrics(np.array(x.astype(mx.float32)), ref[f"exp{i}"])
    v0 = model.velocity(cache, state, noise, temb)
    out["velocity_step0"] = metrics(np.array(v0), ref["v_t0"])
    actions = model.denoise(cache, state, noise, num_steps)
    out["actions"] = metrics(np.array(actions), ref["actions"])
    return out
