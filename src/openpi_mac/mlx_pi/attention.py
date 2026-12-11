"""Inference attention variants for Gemma's single KV head."""

from __future__ import annotations

import mlx.core as mx


def pack_queries(q: mx.array) -> mx.array:
    """[B, H, L, D] -> [B, 1, L*H, D], keeping each token's heads together."""
    b, h, n, d = q.shape
    return q.transpose(0, 2, 1, 3).reshape(b, 1, n * h, d)


def segmented_attention(
    q: mx.array, prefix: tuple[mx.array, mx.array], k: mx.array, v: mx.array, mask: mx.array | None, scale: float
) -> mx.array:
    """Attend to two KV segments with one softmax over the combined logits.

    Keep the same intermediate score and probability precision as unfused
    SDPA. Accumulate the two contributions in float32 before the final cast.
    """
    p = prefix[0].shape[-2]
    q = q * scale
    prefix_scores = q @ prefix[0].swapaxes(-1, -2)
    suffix_scores = q @ k.swapaxes(-1, -2)
    scores = mx.concatenate([prefix_scores, suffix_scores], axis=-1)
    if mask is not None:
        scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
    probs = mx.softmax(scores, axis=-1, precise=True)
    pre = probs[..., :p].astype(mx.float32) @ prefix[1].astype(mx.float32)
    suf = probs[..., p:].astype(mx.float32) @ v.astype(mx.float32)
    return (pre + suf).astype(v.dtype)
