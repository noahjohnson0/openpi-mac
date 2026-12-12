"""SigLIP vision tower (So400m/14) + PaliGemma multimodal projector."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from openpi_mac.mlx_pi.config import SiglipConfig


class VisionLinear(nn.Linear):
    """Compute in the activation dtype, including with float32 training weights."""

    def __call__(self, x: mx.array) -> mx.array:
        return mx.addmm(self.bias.astype(x.dtype), x, self.weight.astype(x.dtype).T)


class VisionLayerNorm(nn.LayerNorm):
    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.weight.astype(x.dtype), self.bias.astype(x.dtype), self.eps)


class SiglipAttention(nn.Module):
    def __init__(self, cfg: SiglipConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.width // cfg.num_heads
        self.q_proj = VisionLinear(cfg.width, cfg.width)
        self.k_proj = VisionLinear(cfg.width, cfg.width)
        self.v_proj = VisionLinear(cfg.width, cfg.width)
        self.out_proj = VisionLinear(cfg.width, cfg.width)

    def __call__(self, x: mx.array, *, pad_heads: bool = False, score_tokens: bool = False):
        b, n, _ = x.shape

        def heads(t):
            return t.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        scale = self.head_dim**-0.5
        if score_tokens:
            # Rank keys by the mean-query attention distribution in each head.
            query = mx.mean(q.astype(mx.float32), axis=-2, keepdims=True)
            logits = mx.sum(query * k.astype(mx.float32), axis=-1) * scale
            scores = mx.mean(mx.softmax(logits, axis=-1), axis=1)
        if pad_heads and self.head_dim == 72 and x.dtype in (mx.bfloat16, mx.float16):
            pad = [(0, 0)] * 3 + [(0, 24)]
            q, k, v = (mx.pad(t, pad) for t in (q, k, v))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
        out = self.out_proj(o[..., : self.head_dim].transpose(0, 2, 1, 3).reshape(b, n, -1))
        return (out, scores) if score_tokens else out


class SiglipMLP(nn.Module):
    def __init__(self, cfg: SiglipConfig):
        super().__init__()
        self.checkpoint_activation = False
        self.fc1 = VisionLinear(cfg.width, cfg.mlp_dim)
        self.fc2 = VisionLinear(cfg.mlp_dim, cfg.width)

    def __call__(self, x: mx.array, *, gelu_fp32: bool = True) -> mx.array:
        h = self.fc1(x)
        if self.checkpoint_activation:
            return nn.utils.checkpoint(self.fc2, self._output)(h, gelu_fp32)
        return self._output(h, gelu_fp32)

    def _output(self, h, gelu_fp32):
        if gelu_fp32:
            # GELU in float32, rounded once to the activation dtype, as PyTorch evaluates elementwise ops on
            # bf16 tensors. In bf16 MLX's tanh-approximate GELU adds error: on an M4 Max the bf16 policy
            # missed the parity gate (mean rel RMS vs fp32 0.0368 against PyTorch MPS bf16's 0.0269).
            return self.fc2(nn.gelu_approx(h.astype(mx.float32)).astype(h.dtype))
        return self.fc2(nn.gelu_approx(h))


class SiglipLayer(nn.Module):
    def __init__(self, cfg: SiglipConfig):
        super().__init__()
        self.layer_norm1 = VisionLayerNorm(cfg.width, eps=cfg.eps)
        self.self_attn = SiglipAttention(cfg)
        self.layer_norm2 = VisionLayerNorm(cfg.width, eps=cfg.eps)
        self.mlp = SiglipMLP(cfg)

    def __call__(self, x: mx.array, *, pad_heads: bool = False, gelu_fp32: bool = True, score_tokens: bool = False):
        normed = self.layer_norm1(x)
        if score_tokens:
            out, scores = self.self_attn(normed, pad_heads=pad_heads, score_tokens=True)
        else:
            out = self.self_attn(normed, pad_heads=pad_heads)
        x = x + out
        x = x + self.mlp(self.layer_norm2(x), gelu_fp32=gelu_fp32)
        return (x, scores) if score_tokens else x


class SiglipEmbeddings(nn.Module):
    def __init__(self, cfg: SiglipConfig):
        super().__init__()
        # MLX conv weights are [out, kh, kw, in] (NHWC); the converter transposes.
        self.patch_embedding = nn.Conv2d(3, cfg.width, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.position_embedding = nn.Embedding(cfg.num_patches, cfg.width)

    def __call__(self, pixels_nhwc: mx.array) -> mx.array:
        x = self.patch_embedding(pixels_nhwc.astype(self.patch_embedding.weight.dtype))
        b, h, w, c = x.shape
        return x.reshape(b, h * w, c) + self.position_embedding.weight[None]


class SiglipVision(nn.Module):
    def __init__(self, cfg: SiglipConfig, out_width: int):
        super().__init__()
        self.embeddings = SiglipEmbeddings(cfg)
        self.layers = [SiglipLayer(cfg) for _ in range(cfg.depth)]
        self.post_layernorm = VisionLayerNorm(cfg.width, eps=cfg.eps)
        self.projector = VisionLinear(cfg.width, out_width)  # PaliGemma multi_modal_projector.linear
        self.checkpoint = False
        self.stop_gradient = False
        self.training_gelu_bf16 = False
        self.dtype = mx.bfloat16  # compute dtype for the encoder; set by Pi0

    def __call__(self, pixels_nhwc: mx.array, *, pad_heads: bool = False, gelu_fp32: bool = True,
                 keep_tokens: int | None = None):
        """pixels in [-1, 1], [N, 224, 224, 3] -> [N, 256, out_width] (no 1/sqrt(d) scaling, as openpi)."""
        if self.training and self.training_gelu_bf16:
            gelu_fp32 = False
        x = self.embeddings(pixels_nhwc)
        x = x.astype(self.dtype)
        if keep_tokens is None:
            for layer in self.layers:
                run = nn.utils.checkpoint(layer) if self.checkpoint else layer
                x = run(x, pad_heads=pad_heads, gelu_fp32=gelu_fp32)
        else:
            for layer in self.layers[:-1]:
                x = layer(x, pad_heads=pad_heads, gelu_fp32=gelu_fp32)
            x, scores = self.layers[-1](x, pad_heads=pad_heads, gelu_fp32=gelu_fp32, score_tokens=True)
            selected = mx.sort(mx.argsort(scores, axis=1)[:, -keep_tokens:], axis=1)
            x = mx.take_along_axis(x, selected[..., None], axis=1)
        features = self.projector(self.post_layernorm(x))
        if self.stop_gradient:
            features = mx.stop_gradient(features)
        return features if keep_tokens is None else (features, selected)
