"""openpi-compatible policies on the MLX runtime.

A `ServedPolicy` takes the same observation dict as openpi's `Policy.infer` for a given
training config (e.g. pi05_libero) and returns the same output dict, applying the same
transforms in the same order:

    robot inputs (LiberoInputs / DroidInputs) -> Normalize(state) -> resize + tokenize + pad
    -> sample_actions -> Unnormalize(actions) -> robot outputs (first 7 / 8 dims)

Image masks: cameras openpi masks out (right wrist on LIBERO and DROID for pi0/pi0.5) are not
sent to the model at all. In openpi a masked camera contributes no attended keys and no RoPE
positions (positions are a cumsum over valid tokens), so dropping it gives the same result.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import time
from typing import Callable

import numpy as np

from openpi_mac.serving.norm import NormStats
from openpi_mac.serving.norm import load_lerobot_norm_stats
from openpi_mac.serving.norm import load_norm_stats
from openpi_mac.serving.norm import normalize
from openpi_mac.serving.norm import unnormalize


def _parse_image(image) -> np.ndarray:
    """openpi policies/*_policy.py _parse_image: float [0,1] -> uint8, CHW -> HWC."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


def _prompt(data: dict, default: str | None) -> str:
    p = data.get("prompt", default)
    if isinstance(p, bytes):
        p = p.decode("utf-8")
    if p is None:
        raise ValueError("observation has no 'prompt' and the config has no default prompt")
    return str(p)


def libero_inputs(data: dict) -> tuple[dict, np.ndarray]:
    """openpi LiberoInputs for pi0/pi0.5: base + left wrist; right wrist masked (dropped)."""
    images = {"base_0_rgb": _parse_image(data["observation/image"]),
              "left_wrist_0_rgb": _parse_image(data["observation/wrist_image"])}
    return images, np.asarray(data["observation/state"], dtype=np.float32)


def droid_inputs(data: dict) -> tuple[dict, np.ndarray]:
    """openpi DroidInputs for pi0/pi0.5: state = joints (7) + gripper (1)."""
    grip = np.asarray(data["observation/gripper_position"], dtype=np.float32)
    grip = grip[None] if grip.ndim == 0 else grip
    state = np.concatenate([np.asarray(data["observation/joint_position"], dtype=np.float32), grip])
    images = {"base_0_rgb": _parse_image(data["observation/exterior_image_1_left"]),
              "left_wrist_0_rgb": _parse_image(data["observation/wrist_image_left"])}
    return images, state


@dataclasses.dataclass(frozen=True)
class ServeConfig:
    """The inference-relevant part of an openpi TrainConfig."""

    name: str
    inputs: Callable[[dict], tuple[dict, np.ndarray]]
    output_dims: int
    action_horizon: int
    discrete_state_input: bool
    asset_id: str  # openpi checkpoints keep stats at assets/<asset_id>/norm_stats.json
    use_quantile_norm: bool = True
    default_prompt: str | None = None
    lerobot_preprocessing: bool = False


# Values from openpi src/openpi/training/config.py.
CONFIGS = {
    "pi05_libero": ServeConfig("pi05_libero", libero_inputs, 7, action_horizon=10, discrete_state_input=False,
                               asset_id="physical-intelligence/libero"),
    "pi05_libero_lerobot": ServeConfig("pi05_libero_lerobot", libero_inputs, 7, action_horizon=50,
                                      discrete_state_input=True, asset_id="libero", use_quantile_norm=False,
                                      lerobot_preprocessing=True),
    "pi05_droid": ServeConfig("pi05_droid", droid_inputs, 8, action_horizon=15, discrete_state_input=True,
                              asset_id="droid"),
}


class ServedPolicy:
    def __init__(self, cfg: ServeConfig, policy, norm_stats: dict[str, NormStats], seed: int | None = None):
        self.cfg = cfg
        self.policy = policy  # openpi_mac.mlx_pi.runtime.Policy
        self.norm = norm_stats
        self.rng = np.random.default_rng(seed)
        m = policy.model.cfg
        self._noise_shape = (1, m.action_horizon, m.action_dim)

    @property
    def metadata(self) -> dict:
        m = self.policy.model.cfg
        return {"config": self.cfg.name, "backend": "mlx", "dtype": m.dtype, "action_horizon": m.action_horizon,
                "num_steps": self.policy.cfg.num_steps, "rtc": True}

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Infer from an openpi observation, optionally with an `rtc` mapping.

        `rtc.previous_actions` is the overlapping suffix of the previous reply's
        actions in robot units, starting at the observation timestep. `rtc.delay`
        is the predicted number of control steps before the reply will arrive.
        `rtc.guidance_weight` optionally overrides the paper's cap.
        """
        images, state = self.cfg.inputs(obs)
        norm_eps = 1e-8 if self.cfg.lerobot_preprocessing else 1e-6
        action_eps = 0.0 if self.cfg.lerobot_preprocessing else 1e-6
        state_n = normalize(state, self.norm["state"], self.cfg.use_quantile_norm, eps=norm_eps) if (
            "state" in self.norm
        ) else state
        stats = self.norm["actions"]
        quantile = self.cfg.use_quantile_norm
        kwargs = {}
        if (rtc := obs.get("rtc")) is not None:
            prior = np.asarray(rtc["previous_actions"], dtype=np.float32)
            if prior.ndim != 2 or prior.shape[1] != self.cfg.output_dims:
                raise ValueError("RTC previous_actions must have shape [overlap, robot action dimensions]")
            kwargs = {"previous_actions": normalize(prior, stats, quantile, eps=action_eps), "delay": rtc["delay"]}
            if "guidance_weight" in rtc:
                kwargs["guidance_weight"] = rtc["guidance_weight"]
        if noise is None:
            noise = self.rng.standard_normal(self._noise_shape).astype(np.float32)
        t0 = time.monotonic()
        actions = self.policy(images, _prompt(obs, self.cfg.default_prompt), state_n, noise=noise, **kwargs)
        infer_ms = (time.monotonic() - t0) * 1000
        actions = unnormalize(actions, stats, quantile, eps=action_eps)[..., : self.cfg.output_dims]
        if kwargs:
            # The floating-point normalization round trip can round committed actions.
            frozen = min(len(prior), kwargs["delay"])
            actions[:frozen] = prior[:frozen]
        return {
            "actions": np.asarray(actions),
            "policy_timing": {"infer_ms": infer_ms, **self.policy.last_timing},
        }


def find_norm_stats(path: Path, asset_id: str) -> Path:
    """A norm_stats.json file, or a dir holding one directly, under <asset_id>/ or assets/<asset_id>/."""
    if path.is_file():
        return path
    for c in (path, path / asset_id, path / "assets" / asset_id):
        if (c / "norm_stats.json").is_file():
            return c / "norm_stats.json"
    raise FileNotFoundError(f"no norm_stats.json for {asset_id} under {path}")


def load_served_policy(config: str, checkpoint: str | Path, norm_stats: str | Path | None = None, *,
                       num_steps: int = 10, dtype: str = "bfloat16", seed: int | None = None,
                       quant: str | None = None) -> ServedPolicy:
    """checkpoint: MLX-converted dir (or PyTorch safetensors). norm_stats: a norm_stats.json or the
    openpi checkpoint dir (then assets/<asset_id>/norm_stats.json is used)."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.mlx_pi.runtime import Policy
    from openpi_mac.mlx_pi.runtime import PolicyConfig
    from openpi_mac.mlx_pi.runtime import quantize

    cfg = CONFIGS[config]
    ckpt = Path(checkpoint).expanduser()
    stats_path = Path(norm_stats or ckpt).expanduser()
    stats = (load_lerobot_norm_stats(stats_path) if cfg.lerobot_preprocessing else
             load_norm_stats(find_norm_stats(stats_path, cfg.asset_id)))
    model = load_pretrained(ckpt, dtype=dtype, action_horizon=cfg.action_horizon)
    if quant:
        scope, bits = quant.split(":")
        quantize(model, bits=int(bits), scope=scope)
    pol = Policy(model, cfg=PolicyConfig(num_steps=num_steps, discrete_state_input=cfg.discrete_state_input,
                                        lerobot_preprocessing=cfg.lerobot_preprocessing))
    return ServedPolicy(cfg, pol, stats, seed=seed)
