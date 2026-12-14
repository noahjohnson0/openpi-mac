"""SigLIP So400m/14 vision tower and PaliGemma projector as one Metal program.

Follows the tuned MLX path (`--tuned`: 72-wide heads padded to 96 for the NAX attention kernel, bf16
GELU). Linear layers are MLX addmm: the bias joins the float accumulator before the one rounding. The
engine fuses q, k and v into one GEMM whose epilogue writes the padded head layout, the GELU into fc1 and
the residual adds into out_proj and fc2; each fusion rounds where the separate MLX operations do.
The projector writes straight into the prefix buffer of the language model.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from openpi_mac.metal_engine import ops
from openpi_mac.metal_engine.host import Buffer, Context, Program

BF16 = 2


@dataclasses.dataclass
class VisionWeights:
    width: int
    mlp_dim: int
    heads: int
    eps: float
    patch: int
    image_size: int
    out_width: int
    patch_w: np.ndarray  # float32 [width, patch, patch, 3]
    patch_b: np.ndarray  # float32 [width]
    pos: np.ndarray  # float32 [patches, width]
    ln1_w: list[np.ndarray]  # bf16 bits [width]
    ln1_b: list[np.ndarray]
    ln2_w: list[np.ndarray]
    ln2_b: list[np.ndarray]
    qkv_w: list[np.ndarray]  # bf16 bits [3 * width, width] rows q | k | v
    qkv_b: list[np.ndarray]  # [3 * width]
    o_w: list[np.ndarray]  # [width, width]
    o_b: list[np.ndarray]
    fc1_w: list[np.ndarray]  # [mlp_dim, width]
    fc1_b: list[np.ndarray]
    fc2_w: list[np.ndarray]  # [width, mlp_dim]
    fc2_b: list[np.ndarray]
    post_w: np.ndarray
    post_b: np.ndarray
    proj_w: np.ndarray  # [out_width, width]
    proj_b: np.ndarray

    @property
    def depth(self) -> int:
        return len(self.qkv_w)


class VisionEncoder:
    """pixels [images, 224, 224, 3] float32 in [-1, 1] -> projected features written to `out` rows
    [0, images * patches) of a [*, out_width] bf16 buffer. Buffers hold up to `images` cameras; `record`
    fixes the camera count of one program."""

    PAD = 96

    def __init__(self, ctx: Context, w: VisionWeights, *, images: int, out: Buffer,
                 own_program: bool = True):
        self.ctx, self.w, self.images, self.max_images, self.out = ctx, w, images, images, out
        self.patches = (w.image_size // w.patch) ** 2
        rows, wd = images * self.patches, w.width
        self.head_dim = wd // w.heads
        up = lambda a: ctx.array(np.ascontiguousarray(a))  # noqa: E731
        # Patch weights [width, 14, 14, 3] -> [14 * 14 * 3, width] for coalesced reads.
        self.patch_w = up(w.patch_w.reshape(w.width, -1).T)
        self.patch_b, self.pos = up(w.patch_b), up(w.pos)
        self.ln = [(up(a), up(b), up(c), up(d)) for a, b, c, d in zip(w.ln1_w, w.ln1_b, w.ln2_w, w.ln2_b, strict=True)]
        self.qkv = [(up(a), up(b)) for a, b in zip(w.qkv_w, w.qkv_b, strict=True)]
        self.o = [(up(a), up(b)) for a, b in zip(w.o_w, w.o_b, strict=True)]
        self.fc1 = [(up(a), up(b)) for a, b in zip(w.fc1_w, w.fc1_b, strict=True)]
        self.fc2 = [(up(a), up(b)) for a, b in zip(w.fc2_w, w.fc2_b, strict=True)]
        self.post = (up(w.post_w), up(w.post_b))
        self.proj = (up(w.proj_w), up(w.proj_b))
        self.pixels = ctx.alloc(images * w.image_size * w.image_size * 3 * 4)
        self.x = ctx.alloc(rows * wd * BF16)
        self.h = ctx.alloc(rows * wd * BF16)
        self.att = ctx.alloc(rows * wd * BF16)
        self.qkv_pad = ctx.alloc(3 * rows * w.heads * self.PAD * BF16)  # pad columns stay zero
        self.att_pad = ctx.alloc(rows * w.heads * self.PAD * BF16)
        self.act = ctx.alloc(rows * w.mlp_dim * BF16)
        self.scratch = ctx.alloc(2 * rows * wd * 4)
        self.program = self.record() if own_program else None

    def record(self, prog: Program | None = None, images: int | None = None, first: int = 0) -> Program:
        """Append this stage's dispatches for cameras [first, first + images) to `prog` (a new program if None).
        Recordings of disjoint cameras share no buffer range, so they may run at the same time."""
        if images is not None:
            if images < 1 or first < 0 or first + images > self.max_images:
                raise ValueError(f"cameras must lie within the {self.max_images} the buffers were sized for")
            self.images = images
        ctx, w = self.ctx, self.w
        rows, wd, heads, pad = self.images * self.patches, w.width, w.heads, self.PAD
        prog = ctx.program() if prog is None else prog

        def at(buf: Buffer, row_bytes: int, extra: int = 0) -> tuple[Buffer, int]:
            return buf, first * self.patches * row_bytes + extra

        x, h, att = (at(b, wd * BF16) for b in (self.x, self.h, self.att))
        act, att_pad = at(self.act, w.mlp_dim * BF16), at(self.att_pad, heads * pad * BF16)
        block = rows * heads * pad * BF16
        qkv_pad = [at(self.qkv_pad, 3 * heads * pad * BF16, j * block) for j in range(3)]
        scratch = at(self.scratch, 2 * wd * 4)
        prog.role = "vision.patch_embed"
        ops.patch_embed(ctx, prog, (self.pixels, first * w.image_size * w.image_size * 3 * 4), self.patch_w, self.patch_b,
                        self.pos, x, images=self.images, size=w.image_size, patch=w.patch, width=wd)
        per_image = self.patches * heads * pad
        strides = (per_image, pad, heads * pad)
        for i in range(w.depth):
            ln1_w, ln1_b, ln2_w, ln2_b = self.ln[i]
            prog.role = "vision.norm"
            ops.layer_norm(ctx, prog, x, ln1_w, ln1_b, h, rows, wd, w.eps)
            prog.role = "vision.qkv"
            ops.matmul(ctx, prog, h, self.qkv[i][0], qkv_pad[0], rows, 3 * wd, wd, transpose_b=True,
                       epilogue=ops.EPI_BIAS_HEADS, bias=self.qkv[i][1], heads=(self.head_dim, pad))
            prog.role = "vision.attention"
            fused = ctx.options.fused_unpad
            ops.attention(ctx, prog, *qkv_pad, att if fused else att_pad, heads=heads, kv_heads=heads,
                          q_len=self.patches, k_len=self.patches, head_dim=pad, scale=self.head_dim ** -0.5,
                          q_strides=strides, k_strides=strides, v_strides=strides,
                          o_strides=(self.patches * wd, self.head_dim, wd) if fused else strides, batch=self.images,
                          output_dims=self.head_dim if fused else 0)
            if not fused:
                prog.role = "vision.unpad"
                ops.unpad_heads(ctx, prog, att_pad, att, rows, heads, self.head_dim, pad)
            prog.role = "vision.o"
            ops.matmul(ctx, prog, att, self.o[i][0], x, rows, wd, wd, transpose_b=True,
                       epilogue=ops.EPI_BIAS_RESIDUAL, c=x, bias=self.o[i][1])
            prog.role = "vision.norm"
            ops.layer_norm(ctx, prog, x, ln2_w, ln2_b, h, rows, wd, w.eps)
            prog.role = "vision.fc1"
            ops.matmul(ctx, prog, h, self.fc1[i][0], act, rows, w.mlp_dim, wd, transpose_b=True,
                       epilogue=ops.EPI_BIAS_GELU, bias=self.fc1[i][1])
            prog.role = "vision.fc2"
            ops.matmul(ctx, prog, act, self.fc2[i][0], x, rows, wd, w.mlp_dim, transpose_b=True,
                       scratch=scratch, epilogue=ops.EPI_BIAS_RESIDUAL, c=x, bias=self.fc2[i][1])
        prog.role = "vision.norm"
        ops.layer_norm(ctx, prog, x, *self.post, h, rows, wd, w.eps)
        prog.role = "vision.projector"
        ops.matmul(ctx, prog, h, self.proj[0], at(self.out, w.out_width * BF16), rows, w.out_width, wd, transpose_b=True,
                   epilogue=ops.EPI_BIAS, bias=self.proj[1])
        return prog

    def set_pixels(self, pixels: np.ndarray) -> None:
        self.pixels.write(np.ascontiguousarray(pixels, dtype=np.float32))


def vision_weights_from_mlx(model) -> VisionWeights:
    """Read SigLIP and projector parameters from an MLX model (load time only)."""
    import mlx.core as mx

    v, cfg = model.vision, model.cfg.vision

    def bits(a):
        return np.array(a.astype(mx.bfloat16).view(mx.uint16))

    def f32(a):
        return np.array(a.astype(mx.float32))

    layers = v.layers
    attn = [l.self_attn for l in layers]
    return VisionWeights(
        width=cfg.width, mlp_dim=cfg.mlp_dim, heads=cfg.num_heads, eps=cfg.eps, patch=cfg.patch_size,
        image_size=cfg.image_size, out_width=model.cfg.vlm.width,
        patch_w=f32(v.embeddings.patch_embedding.weight), patch_b=f32(v.embeddings.patch_embedding.bias),
        pos=f32(v.embeddings.position_embedding.weight),
        ln1_w=[bits(l.layer_norm1.weight) for l in layers], ln1_b=[bits(l.layer_norm1.bias) for l in layers],
        ln2_w=[bits(l.layer_norm2.weight) for l in layers], ln2_b=[bits(l.layer_norm2.bias) for l in layers],
        qkv_w=[np.concatenate([bits(a.q_proj.weight), bits(a.k_proj.weight), bits(a.v_proj.weight)]) for a in attn],
        qkv_b=[np.concatenate([bits(a.q_proj.bias), bits(a.k_proj.bias), bits(a.v_proj.bias)]) for a in attn],
        o_w=[bits(a.out_proj.weight) for a in attn], o_b=[bits(a.out_proj.bias) for a in attn],
        fc1_w=[bits(l.mlp.fc1.weight) for l in layers], fc1_b=[bits(l.mlp.fc1.bias) for l in layers],
        fc2_w=[bits(l.mlp.fc2.weight) for l in layers], fc2_b=[bits(l.mlp.fc2.bias) for l in layers],
        post_w=bits(v.post_layernorm.weight), post_b=bits(v.post_layernorm.bias),
        proj_w=bits(v.projector.weight), proj_b=bits(v.projector.bias),
    )
