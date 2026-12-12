"""Weight conversion: openpi PyTorch / LeRobot safetensors -> MLX Pi0.

Accepted inputs (same tensor names, optional "model." prefix):
  * openpi `examples/convert_jax_model_to_pytorch.py` output (model.safetensors)
  * LeRobot `lerobot/pi05_base`, `lerobot/pi0_base` etc.
  * tokimoa/pi0-mlx (LeRobot names, bf16)
JAX/orbax checkpoints (gs://openpi-assets/...) go through openpi's own JAX->PyTorch converter first.

CLI:
  python -m openpi_mac.mlx_pi.convert SRC_DIR_OR_FILE OUT_DIR [--dtype bfloat16]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn

from openpi_mac.mlx_pi.config import GemmaConfig, SiglipConfig
from openpi_mac.mlx_pi.config import Pi0Config
from openpi_mac.mlx_pi.config import pi0_config
from openpi_mac.mlx_pi.config import pi05_config
from openpi_mac.mlx_pi.model import _DTYPES
from openpi_mac.mlx_pi.model import Pi0
from openpi_mac.mlx_pi.model import _keep_fp32

_PG = "paligemma_with_expert.paligemma."
_EX = "paligemma_with_expert.gemma_expert."
_RULES = [
    (_PG + "model.vision_tower.vision_model.encoder.layers.", "vision.layers."),
    (_PG + "model.vision_tower.vision_model.embeddings.", "vision.embeddings."),
    (_PG + "model.vision_tower.vision_model.post_layernorm.", "vision.post_layernorm."),
    (_PG + "model.multi_modal_projector.linear.", "vision.projector."),
    (_PG + "model.language_model.embed_tokens.", "vlm.embed_tokens."),
    (_PG + "model.language_model.layers.", "vlm.layers."),
    (_PG + "model.language_model.norm.", "vlm.norm."),
    (_PG + "lm_head.weight", "vlm.embed_tokens.weight"),  # tied with the input embedding
    (_EX + "model.layers.", "expert.layers."),
    (_EX + "model.norm.", "expert.norm."),
]
_DROP = (_EX + "lm_head.", _EX + "model.embed_tokens.")


def rename(name: str) -> str | None:
    if name.startswith("model."):
        name = name[len("model.") :]
    if name.startswith(_DROP):
        return None
    for src, dst in _RULES:
        if name.startswith(src):
            return dst + name[len(src) :]
    if name.startswith("paligemma_with_expert."):
        raise KeyError(f"unmapped tensor {name}")
    return name  # action_in_proj, action_out_proj, time_mlp_*, state_proj, action_time_mlp_*


def convert_tensors(src: dict[str, mx.array], dtype: mx.Dtype) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    for k, v in src.items():
        n = rename(k)
        if n is None:
            continue
        if n.endswith("patch_embedding.weight") and v.ndim == 4 and v.shape[1] == 3:
            v = v.transpose(0, 2, 3, 1)  # torch OIHW -> MLX OHWI
        if n == "vlm.embed_tokens.weight" and n in out:
            continue
        out[n] = v.astype(mx.float32 if _keep_fp32(n) else dtype)
    return out


def detect_pi05(names) -> bool:
    return any("time_mlp_in" in n and "action_time" not in n for n in names)


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p / "model.safetensors" if p.is_dir() else p


def load_pretrained(
    path: str | Path, cfg: Pi0Config | None = None, dtype: str | None = None, action_horizon: int | None = None
) -> Pi0:
    """Load from an MLX-converted dir (config.json + model.safetensors) or a PyTorch-format file.

    action_horizon: number of action tokens to denoise (openpi: 50 for the base models, 10 for
    pi05_libero, 15 for pi05_droid). It changes no weights: action tokens only get RoPE positions.
    """
    t0 = time.perf_counter()
    file = _resolve(path)
    cfg_file = file.parent / "openpi_mac_config.json"
    upstream = file.parent / "config.json"
    metadata_file = cfg_file if cfg_file.exists() else upstream
    meta = json.loads(metadata_file.read_text()) if metadata_file.is_file() else {}
    raw = mx.load(str(file))
    if cfg is None:
        if cfg_file.exists():
            if "config" in meta:
                fields = dict(meta["config"])
                for name in ("vlm", "expert"):
                    fields[name] = GemmaConfig(**fields[name])
                fields["vision"] = SiglipConfig(**fields["vision"])
                cfg = Pi0Config(**fields)
            else:
                cfg = (pi05_config if meta["pi05"] else pi0_config)(dtype=meta.get("dtype", "bfloat16"))
        else:
            cfg = (pi05_config if detect_pi05(raw) else pi0_config)(dtype=dtype or "bfloat16")
            if action_horizon is None:
                action_horizon = meta.get("action_horizon")
    if dtype is not None:
        cfg = dataclasses.replace(cfg, dtype=dtype)
    if action_horizon is not None:
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        cfg = dataclasses.replace(cfg, action_horizon=action_horizon)
    tensors = raw if cfg_file.exists() else convert_tensors(raw, _DTYPES[cfg.dtype])
    model = Pi0(cfg)
    model._training_config = meta.get("training_config")
    model.load_weights(list(tensors.items()), strict=True)
    model.set_dtype_policy(_DTYPES[cfg.dtype])
    mx.eval(model.parameters())
    model.eval()
    print(f"loaded {file} ({'pi0.5' if cfg.pi05 else 'pi0'}, {cfg.dtype}) in {time.perf_counter() - t0:.1f}s")
    return model


def save_converted(model: Pi0, out_dir: str | Path) -> None:
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), flat, metadata={"format": "openpi_mac.mlx"})
    meta = {"pi05": model.cfg.pi05, "dtype": model.cfg.dtype, "config": dataclasses.asdict(model.cfg)}
    if training_config := getattr(model, "_training_config", None):
        meta["training_config"] = training_config
    (out / "openpi_mac_config.json").write_text(json.dumps(meta, indent=2))
    (out / "NOTICE").write_text(
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms\n"
        "Converted from openpi / LeRobot pi0 weights (Physical Intelligence). Modified: renamed and cast for MLX.\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--dtype", default="bfloat16", choices=list(_DTYPES))
    args = ap.parse_args()
    model = load_pretrained(args.src, dtype=args.dtype)
    save_converted(model, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
