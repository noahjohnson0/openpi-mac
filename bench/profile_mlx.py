"""Time representative blocks and operators with the inference checkpoint.

Run under the GPU lock from mac/. Each probe times a compiled graph and an
evaluation boundary, so the isolated times are not additive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx

import harness
from openpi_mac.mlx_pi.convert import load_pretrained
from openpi_mac.mlx_pi.model import scale_language
from openpi_mac.mlx_pi.runtime import Policy
from openpi_mac.mlx_pi.runtime import kn_layout
from openpi_mac.sample import PROMPT
from openpi_mac.sample import fixed_inputs
from run import MLX_CKPT


def probe(name, fn, *args):
    # Use a new function identity after changing a weight layout.
    compiled = mx.compile(lambda *inputs: fn(*inputs))
    mx.eval(*args)
    print(json.dumps({"probe": name, **harness.time_it(lambda: mx.eval(compiled(*args)))}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cams", type=int, default=3)
    ap.add_argument("--capture", type=Path, help="capture one warmed policy call (set MTL_CAPTURE_ENABLED=1)")
    args = ap.parse_args()
    before = harness.system_snapshot()
    model = load_pretrained(MLX_CKPT)
    pol = Policy(model)
    images, state, noise = fixed_inputs(cams=args.cams)
    pixels, tokens, key_mask, length, _ = pol.prepare(images, PROMPT, state)
    print(json.dumps({"env": harness.environment(), "start": before}), flush=True)

    if args.capture:
        for _ in range(5):
            pol(images, PROMPT, state, noise)
        mx.metal.start_capture(str(args.capture.resolve()))
        try:
            pol(images, PROMPT, state, noise)
        finally:
            mx.metal.stop_capture()

    probe("vision", model.vision, pixels)
    im, states = model.vision(pixels), model.vision.embeddings(pixels).astype(model.dtype)
    lang = scale_language(model.vlm.embed_tokens(tokens), model.cfg.vlm.width, model.dtype)
    prefix = mx.concatenate([im.reshape(1, -1, im.shape[-1]), lang], axis=1)
    mask = None if key_mask is None else key_mask[:, None, None, :]
    probe("vlm", lambda x: model.vlm.prefill(x, 0, mask), prefix)

    vis = model.vision.layers[0]
    va = vis.self_attn
    v = vis.layer_norm1(states)
    vq, vk, vv = (
        proj(v).reshape(v.shape[0], v.shape[1], va.num_heads, va.head_dim).transpose(0, 2, 1, 3)
        for proj in (va.q_proj, va.k_proj, va.v_proj)
    )
    def vision_attention(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=va.head_dim**-0.5)

    def padded_vision_attention(q, k, v):
        pad = [(0, 0)] * 3 + [(0, 24)]
        return vision_attention(*(mx.pad(t, pad) for t in (q, k, v)))[..., :72]

    probe("vision_sdpa", vision_attention, vq, vk, vv)
    probe("vision_sdpa_padded", padded_vision_attention, vq, vk, vv)

    vl = model.vlm.layers[0]
    h, _ = vl.input_layernorm(prefix)
    pq, pk, pv = vl.self_attn.qkv(h, 0)
    probe("vlm_rmsnorm", lambda x: [layer.input_layernorm(x)[0] for layer in model.vlm.layers], prefix)
    def vlm_attention(q, k, v, force_fused=False):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=vl.self_attn.scale, mask=mask,
                                                     force_fused=force_fused)

    probe("vlm_sdpa", vlm_attention, pq, pk, pv)
    probe("vlm_sdpa_fused", lambda q, k, v: vlm_attention(q, k, v, True), pq, pk, pv)

    ex = model.expert.layers[0]
    suffix = model.action_in_proj(mx.array(noise)).astype(model.dtype)
    mod = pol._mods[0][0][0]
    sh, _ = ex.input_layernorm.apply(suffix, mod)
    sq, sk, sv = ex.self_attn.qkv(sh, length)
    keys = None if key_mask is None else mx.concatenate([key_mask, mx.ones((1, sk.shape[2]), mx.bool_)], axis=1)

    def suffix_attention(q, pk, pv, sk, sv):
        k, v = mx.concatenate([pk, sk], axis=2), mx.concatenate([pv, sv], axis=2)
        mask = None if keys is None else keys[:, None, None, :]
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=ex.self_attn.scale, mask=mask)

    probe("expert_concat_sdpa", suffix_attention, sq, pk, pv, sk, sv)
    probe("expert_concat", lambda pk, pv, sk, sv: [mx.concatenate([pk, sk], axis=2), mx.concatenate([pv, sv], axis=2)],
          pk, pv, sk, sv)
    probe("expert_adarms", ex.input_layernorm.apply, suffix, mod)

    def gate_projections(x):
        return [layer.mlp.gate_proj(x) for layer in model.expert.layers]

    probe("expert_gate_gemm", gate_projections, sh)
    kn_layout(model)
    probe("expert_gate_gemm_kn", gate_projections, sh)


if __name__ == "__main__":
    main()
