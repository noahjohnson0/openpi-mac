"""INT8 prefix projections for the engine, exported from MLX's `--prefill-quant metal-int8` policy.

The SmoothQuant scales and weight codes are computed once by MLX's own quantizer
(openpi_mac.mlx_pi.prefill_quant), so the engine's INT8 GEMMs see exactly the operands of the MLX
policy. Export runs in a separate process (it needs MLX); the engine only reads the file:

  python -m openpi_mac.metal_engine.quantize --checkpoint DIR --calibration FILE --horizon 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

from openpi_mac.config import DATA_HOME

PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")
_MODULES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
            "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _weights_id(checkpoint: Path) -> str:
    """Cheap identity of a converted checkpoint: its safetensors header (names, shapes, offsets) and size."""
    file = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    with file.open("rb") as stream:
        n = struct.unpack("<Q", stream.read(8))[0]
        header = stream.read(n)
    return hashlib.sha256(header + str(file.stat().st_size).encode()).hexdigest()


def cached_path(checkpoint: str | Path, calibration: str | Path, *, alpha: float, grouped_down: bool) -> Path:
    key = json.dumps([_weights_id(Path(checkpoint).expanduser()), _digest(Path(calibration).expanduser()), alpha,
                      grouped_down])
    name = hashlib.sha256(key.encode()).hexdigest()[:16]
    return DATA_HOME / "metal_engine" / f"prefill-int8-{name}.safetensors"


def ensure(checkpoint: str | Path, calibration: str | Path, *, alpha: float = 0.5, horizon: int = 10) -> Path:
    """The exported file for this checkpoint and calibration, exporting it (in a subprocess) if needed."""
    grouped = horizon == 10  # as the MLX policy: grouped down projections only at horizon 10
    out = cached_path(checkpoint, calibration, alpha=alpha, grouped_down=grouped)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "openpi_mac.metal_engine.quantize", "--checkpoint", str(checkpoint),
               "--calibration", str(calibration), "--alpha", str(alpha), "--horizon", str(horizon), "--out", str(out)]
        subprocess.run(cmd, check=True)
    return out


def export(checkpoint: Path, calibration: Path, out: Path, *, alpha: float, horizon: int) -> None:
    import mlx.core as mx

    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.prefill_quant import quantize_prefill

    model = load_pretrained(checkpoint, dtype="bfloat16", action_horizon=horizon)
    grouped = horizon == 10
    quantize_prefill(model, calibration, alpha, grouped_down=grouped)
    arrays = {}
    for i, layer in enumerate(model.vlm.layers):
        for name, path in _MODULES.items():
            module = layer
            for part in path.split("."):
                module = module[part] if isinstance(module, dict) else getattr(module, part)
            if not hasattr(module, "scales"):  # left in BF16 (last-layer q/o/MLP, or down without groups)
                continue
            prefix = f"vlm.layers.{i}.{name}"
            arrays[f"{prefix}.codes"] = module.weight
            arrays[f"{prefix}.scales"] = module.scales.astype(mx.float32)
            if module.inverse is not None:
                arrays[f"{prefix}.inverse"] = module.inverse.astype(mx.float32)
            if module.bias is not None:
                raise ValueError("Gemma projections carry no bias")
    metadata = {"alpha": str(alpha), "grouped_down": str(grouped), "block": "4096" if grouped else "",
                "calibration_sha256": _digest(calibration), "checkpoint": _weights_id(checkpoint)}
    tmp = out.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(tmp), arrays, metadata=metadata)
    tmp.rename(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    grouped = args.horizon == 10
    out = args.out or cached_path(args.checkpoint, args.calibration, alpha=args.alpha, grouped_down=grouped)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(args.checkpoint.expanduser(), args.calibration.expanduser(), out, alpha=args.alpha, horizon=args.horizon)
    print(out)


if __name__ == "__main__":
    main()
