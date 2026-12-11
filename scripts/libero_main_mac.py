"""Run examples/libero/main.py unmodified on macOS with headless CGL rendering.

robosuite 1.4.1 renders through `mujoco.glfw.GLContext` on macOS, whatever MUJOCO_GL says.
GLFW needs the libglfw shared library and a window-server session, and fails over ssh with
"Failed to load GLFW3 shared library." MuJoCo ships an Apple CGL offscreen context
(`mujoco.cgl.GLContext`) with the same interface, so this wrapper registers it under the
module name `mujoco.glfw` before robosuite is imported, then executes main.py as __main__.

Environment defaults set here (an existing value wins):
  MUJOCO_GL=cgl
  LIBERO_CONFIG_PATH=<venv>/libero-config       written by scripts/libero_env.sh
  IMAGEIO_FFMPEG_EXE=<venv>/bin/ffmpeg           written by scripts/libero_env.sh

Optional:
  LIBERO_MAX_TASKS=N   evaluate only the first N tasks of the suite (smoke tests);
                       unset = the full suite, as upstream.
  LIBERO_TASK_IDS=a,b  evaluate only these task ids of the suite (e.g. to record videos).
  LIBERO_VIDEO_FULL=1  videos for showing, not scoring: main.py saves each frame before its action and stops at
                       success, so the last 50 ms (the moment of success) are never shown; this appends the
                       frame after the final action, held for 1 s, and names files per episode instead of
                       overwriting one file per task. Episodes and scoring are unchanged.

At exit it logs a timing summary: env.step calls and seconds (MuJoCo physics plus camera
rendering), policy calls and seconds (round trip to the policy server), and wall time.

Usage (from the repository root):
  .venv-libero/bin/python scripts/libero_main_mac.py --args.task-suite-name libero_spatial
All arguments are passed through to main.py.
"""

import atexit
import logging
import os
import pathlib
import runpy
import sys
import time
import types

REPO = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "openpi"
MAIN = REPO / "examples" / "libero" / "main.py"
VENV = pathlib.Path(sys.prefix)

os.environ.setdefault("MUJOCO_GL", "cgl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(VENV / "libero-config"))
if (VENV / "bin" / "ffmpeg").exists():
    os.environ.setdefault("IMAGEIO_FFMPEG_EXE", str(VENV / "bin" / "ffmpeg"))

if sys.platform == "darwin" and os.environ["MUJOCO_GL"] == "cgl":
    import mujoco.cgl

    shim = types.ModuleType("mujoco.glfw")
    shim.GLContext = mujoco.cgl.GLContext
    sys.modules["mujoco.glfw"] = shim

from libero.libero import benchmark  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

_max_tasks = os.environ.get("LIBERO_MAX_TASKS")
if _max_tasks:
    _get_dict = benchmark.get_benchmark_dict

    def _limited_benchmark_dict():
        out = {}
        for name, cls in _get_dict().items():

            def make(cls=cls):
                suite = cls()
                suite.n_tasks = min(suite.n_tasks, int(_max_tasks))
                return suite

            out[name] = make
        return out

    benchmark.get_benchmark_dict = _limited_benchmark_dict

_task_ids = os.environ.get("LIBERO_TASK_IDS")
if _task_ids:
    _ids = [int(i) for i in _task_ids.split(",")]
    _get_dict2 = benchmark.get_benchmark_dict

    def _selected_benchmark_dict():
        out = {}
        for name, make_suite in _get_dict2().items():

            def make(make_suite=make_suite):
                suite = make_suite()
                get_task, get_init = suite.get_task, suite.get_task_init_states
                suite.n_tasks = len(_ids)
                suite.get_task = lambda i: get_task(_ids[i])
                suite.get_task_init_states = lambda i: get_init(_ids[i])
                return suite

            out[name] = make
        return out

    benchmark.get_benchmark_dict = _selected_benchmark_dict

if os.environ.get("LIBERO_VIDEO_FULL"):
    import imageio
    import numpy as np
    from openpi_client import image_tools

    _last = {"obs": None, "n": 0}
    _step = OffScreenRenderEnv.step

    def _step_keep(self, *a, **kw):
        out = _step(self, *a, **kw)
        _last["obs"] = out[0]
        return out

    OffScreenRenderEnv.step = _step_keep
    _mimwrite = imageio.mimwrite

    def _mimwrite_full(uri, frames, *a, **kw):
        frames = list(frames)
        if _last["obs"] is not None and frames:
            img = np.ascontiguousarray(_last["obs"]["agentview_image"][::-1, ::-1])  # as main.py: rotate 180
            size = frames[-1].shape[0]
            img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, size, size))
            frames += [img] * int(kw.get("fps", 10))
        _last["n"] += 1
        uri = pathlib.Path(uri)
        uri = uri.with_name(f"{uri.stem}_ep{_last['n']:03d}{uri.suffix}")
        return _mimwrite(uri, frames, *a, **kw)

    imageio.mimwrite = _mimwrite_full

_stats = {"steps": 0, "step_s": 0.0, "infers": 0, "infer_s": 0.0, "t0": time.perf_counter()}


def _timed(cls, name, count_key, time_key):
    orig = getattr(cls, name)

    def wrapper(self, *a, **kw):
        t = time.perf_counter()
        try:
            return orig(self, *a, **kw)
        finally:
            _stats[time_key] += time.perf_counter() - t
            _stats[count_key] += 1

    setattr(cls, name, wrapper)


_timed(OffScreenRenderEnv, "step", "steps", "step_s")
_timed(websocket_client_policy.WebsocketClientPolicy, "infer", "infers", "infer_s")


@atexit.register
def _report():
    s = _stats
    wall = time.perf_counter() - s["t0"]
    rate = s["steps"] / s["step_s"] if s["step_s"] else 0.0
    logging.getLogger("libero_main_mac").info(
        "timing: env_steps=%d env_step_s=%.2f env_steps_per_s=%.1f policy_calls=%d policy_s=%.2f wall_s=%.2f",
        s["steps"], s["step_s"], rate, s["infers"], s["infer_s"], wall,
    )


sys.argv = [str(MAIN), *sys.argv[1:]]
sys.path.insert(0, str(MAIN.parent))
runpy.run_path(str(MAIN), run_name="__main__")
