"""Run examples/libero/main.py unmodified on macOS with headless CGL rendering.

robosuite 1.4.1 renders through `mujoco.glfw.GLContext` on macOS, whatever MUJOCO_GL says.
GLFW needs the libglfw shared library and a window-server session, and fails over ssh with
"Failed to load GLFW3 shared library." MuJoCo ships an Apple CGL offscreen context
(`mujoco.cgl.GLContext`) with the same interface, so this wrapper registers it under the
module name `mujoco.glfw` before robosuite is imported, then executes main.py as __main__.

Environment defaults set here (an existing value wins):
  MUJOCO_GL=cgl
  LIBERO_CONFIG_PATH=<venv>/libero-config       written by mac/scripts/libero_env.sh
  IMAGEIO_FFMPEG_EXE=<venv>/bin/ffmpeg           written by mac/scripts/libero_env.sh

Optional:
  LIBERO_MAX_TASKS=N   evaluate only the first N tasks of the suite (smoke tests);
                       unset = the full suite, as upstream.
  LIBERO_ACTION_TRACE=1   log a SHA-256 of the applied actions for parity checks.

At exit it logs a timing summary: env.step calls and seconds (MuJoCo physics plus camera
rendering), policy calls and seconds (round trip to the policy server), and wall time.

Usage (from the repository root):
  examples/libero/.venv/bin/python mac/scripts/libero_main_mac.py --args.task-suite-name libero_spatial
All arguments are passed through to main.py.
"""

import atexit
import hashlib
import logging
import os
import pathlib
import runpy
import struct
import sys
import time
import types

REPO = pathlib.Path(__file__).resolve().parents[2]
MAIN = REPO / "examples" / "libero" / "main.py"
VENV = pathlib.Path(sys.prefix)

def configure_headless():
    os.environ.setdefault("MUJOCO_GL", "cgl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(VENV / "libero-config"))
    if (VENV / "bin" / "ffmpeg").exists():
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", str(VENV / "bin" / "ffmpeg"))

    if sys.platform == "darwin" and os.environ["MUJOCO_GL"] == "cgl":
        import mujoco.cgl  # noqa: PLC0415

        shim = types.ModuleType("mujoco.glfw")
        shim.GLContext = mujoco.cgl.GLContext
        sys.modules["mujoco.glfw"] = shim


def main():
    configure_headless()
    from libero.libero import benchmark  # noqa: PLC0415
    from libero.libero.envs import OffScreenRenderEnv  # noqa: PLC0415
    from openpi_client import websocket_client_policy  # noqa: PLC0415

    max_tasks = os.environ.get("LIBERO_MAX_TASKS")
    if max_tasks:
        get_dict = benchmark.get_benchmark_dict

        def limited_benchmark_dict():
            out = {}
            for name, cls in get_dict().items():

                def make(cls=cls):
                    suite = cls()
                    suite.n_tasks = min(suite.n_tasks, int(max_tasks))
                    return suite

                out[name] = make
            return out

        benchmark.get_benchmark_dict = limited_benchmark_dict

    stats = {"steps": 0, "step_s": 0.0, "infers": 0, "infer_s": 0.0, "t0": time.perf_counter()}
    trace = hashlib.sha256() if os.environ.get("LIBERO_ACTION_TRACE") else None

    def timed(cls, name, count_key, time_key):
        original = getattr(cls, name)

        def wrapper(self, *a, **kw):
            if trace is not None and name == "step":
                trace.update(action_bytes(a[0]))
            t = time.perf_counter()
            try:
                return original(self, *a, **kw)
            finally:
                stats[time_key] += time.perf_counter() - t
                stats[count_key] += 1

        setattr(cls, name, wrapper)

    timed(OffScreenRenderEnv, "step", "steps", "step_s")
    timed(websocket_client_policy.WebsocketClientPolicy, "infer", "infers", "infer_s")

    @atexit.register
    def report():
        s = stats
        rate = s["steps"] / s["step_s"] if s["step_s"] else 0.0
        log = logging.getLogger("libero_main_mac")
        log.info(
            "timing: env_steps=%d env_step_s=%.2f env_steps_per_s=%.1f policy_calls=%d policy_s=%.2f wall_s=%.2f",
            s["steps"], s["step_s"], rate, s["infers"], s["infer_s"], time.perf_counter() - s["t0"],
        )
        if trace is not None:
            log.info("action_sha256=%s", trace.hexdigest())

    sys.argv = [str(MAIN), *sys.argv[1:]]
    sys.path.insert(0, str(MAIN.parent))
    runpy.run_path(str(MAIN), run_name="__main__")


def action_bytes(action):
    return struct.pack("<7d", *action)


if __name__ == "__main__":
    main()
