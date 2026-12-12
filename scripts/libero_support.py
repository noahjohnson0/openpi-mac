"""Shared macOS headless setup for the two LIBERO clients."""

import os
from pathlib import Path
import struct
import sys
import types

MAIN = Path(__file__).resolve().parents[1] / "third_party/openpi/examples/libero/main.py"


def action_bytes(action):
    return struct.pack("<7d", *action)


def configure_headless():
    venv = Path(sys.prefix)
    os.environ.setdefault("MUJOCO_GL", "cgl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(venv / "libero-config"))
    if (venv / "bin" / "ffmpeg").exists():
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", str(venv / "bin" / "ffmpeg"))

    if sys.platform == "darwin" and os.environ["MUJOCO_GL"] == "cgl":
        import mujoco.cgl

        shim = types.ModuleType("mujoco.glfw")
        shim.GLContext = mujoco.cgl.GLContext
        sys.modules["mujoco.glfw"] = shim
