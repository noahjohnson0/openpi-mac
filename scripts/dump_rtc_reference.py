"""Run Physical Intelligence's published RTC sampler on a small nonlinear flow and save its outputs.

tests/test_rtc.py replays the saved inputs through this repository's sampler. The reference is
FlowPolicy.realtime_action from https://github.com/Physical-Intelligence/real-time-chunking-kinetix,
called unmodified with a stand-in velocity network that has no dependence on the simulator.

    git clone https://github.com/Physical-Intelligence/real-time-chunking-kinetix <dir>
    git -C <dir> checkout 9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b
    uv run --no-project --with jax==0.7.2 --with flax==0.12.0 --with einops --with numpy \
        python scripts/dump_rtc_reference.py <dir> tests/data/rtc_reference.npz
"""

from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

REVISION = "9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b"
# horizon, delay, execution horizon, flow steps, guidance clip, schedule
CASES = [
    (10, 2, 5, 10, 5.0, "exp"), (10, 0, 5, 10, 5.0, "exp"), (10, 5, 5, 10, 5.0, "exp"),
    (10, 1, 1, 10, 5.0, "exp"), (10, 4, 4, 5, 5.0, "exp"), (10, 2, 5, 10, 10.0, "exp"),
    (50, 5, 25, 10, 5.0, "exp"), (50, 20, 25, 10, 5.0, "exp"), (50, 10, 10, 5, 5.0, "exp"),
]
DIMS = 7


class Field:
    """v(x, tau) = P tanh(Q x R + tau c) S, mixing timesteps and action dimensions."""

    simulated_delay = None
    action_dim = DIMS

    def __init__(self, horizon, seed=0):
        rng = np.random.default_rng([seed, horizon])
        self.action_chunk_size = horizon
        self.q = rng.normal(0, 1 / np.sqrt(horizon), (2 * horizon, horizon)).astype(np.float32)
        self.r = rng.normal(0, 1 / np.sqrt(DIMS), (DIMS, 16)).astype(np.float32)
        self.c = rng.normal(0, 1, (2 * horizon, 16)).astype(np.float32)
        self.p = rng.normal(0, 1 / np.sqrt(horizon), (horizon, 2 * horizon)).astype(np.float32)
        self.s = rng.normal(0, 1 / np.sqrt(16), (16, DIMS)).astype(np.float32)

    def __call__(self, obs, x, tau):
        return jnp.einsum("hk,bkj,jd->bhd", self.p, jnp.tanh(jnp.einsum("kh,bhd,dj->bkj", self.q, x, self.r)
                                                             + tau * self.c), self.s)


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"expected {REVISION}, found {revision}")
    sys.path.insert(0, str(source / "src"))
    import model  # noqa: PLC0415

    saved = {"revision": np.array(REVISION), "cases": np.array([c[:5] for c in CASES], dtype=np.float64)}
    for i, (horizon, delay, execute, steps, beta, schedule) in enumerate(CASES):
        field, key = Field(horizon), jax.random.key(i)
        # The reference pads the executed rows with zeros, as here.
        previous = np.zeros((1, horizon, DIMS), np.float32)
        overlap = horizon - execute
        previous[0, :overlap] = np.random.default_rng([1, i]).normal(0, 0.7, (overlap, DIMS))
        obs = jnp.zeros((1, 1))
        common = (key, obs, steps, jnp.asarray(previous), delay, overlap, schedule)
        saved[f"guided_{i}"] = np.asarray(model.FlowPolicy.realtime_action(field, *common, beta))
        saved[f"plain_{i}"] = np.asarray(model.FlowPolicy.action(field, key, obs, steps))
        saved[f"noise_{i}"] = np.asarray(jax.random.normal(key, (1, horizon, DIMS)))
        saved[f"previous_{i}"] = previous
        saved[f"weights_{i}"] = np.asarray(model.get_prefix_weights(delay, overlap, horizon, schedule))
        for name in "qrcps":
            saved[f"{name}_{horizon}"] = getattr(field, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **saved)
    print(f"{out}: {len(CASES)} cases, jax {jax.__version__}")


if __name__ == "__main__":
    main()
