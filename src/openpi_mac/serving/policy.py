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
from importlib import import_module
from pathlib import Path
import time
from typing import Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openpi_mac.mlx_pi.gemma import AttentionLayout
    from openpi_mac.mlx_pi.prefill_quant import PrefillQuant

from openpi_mac.serving import towel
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


def libero_state(data: dict) -> np.ndarray:
    return np.asarray(data["observation/state"])


def libero_inputs(data: dict) -> tuple[dict, np.ndarray]:
    """openpi LiberoInputs for pi0/pi0.5: base + left wrist; right wrist masked (dropped)."""
    images = {"base_0_rgb": _parse_image(data["observation/image"]),
              "left_wrist_0_rgb": _parse_image(data["observation/wrist_image"])}
    return images, libero_state(data)


def droid_state(data: dict) -> np.ndarray:
    grip = np.asarray(data["observation/gripper_position"])
    grip = grip[None] if grip.ndim == 0 else grip
    return np.concatenate([np.asarray(data["observation/joint_position"]), grip])


def droid_inputs(data: dict) -> tuple[dict, np.ndarray]:
    """openpi DroidInputs for pi0/pi0.5: state = joints (7) + gripper (1)."""
    images = {"base_0_rgb": _parse_image(data["observation/exterior_image_1_left"]),
              "left_wrist_0_rgb": _parse_image(data["observation/wrist_image_left"])}
    return images, droid_state(data)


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
    outputs: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    state_dims: int | None = None  # Infer custom state dimensions from unpadded stats.
    lerobot_preprocessing: bool = False
    # Inverse of outputs in the current observation frame, with arguments (state, targets).
    previous_actions_to_model: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    control_hz: int | None = None


# Values from openpi src/openpi/training/config.py.
CONFIGS = {
    "pi05_libero": ServeConfig("pi05_libero", libero_inputs, 7, action_horizon=10, discrete_state_input=False,
                               asset_id="physical-intelligence/libero", state_dims=8),
    "pi05_libero_lerobot": ServeConfig("pi05_libero_lerobot", libero_inputs, 7, action_horizon=50,
                                      discrete_state_input=True, asset_id="libero", use_quantile_norm=False,
                                      lerobot_preprocessing=True, state_dims=8),
    "pi05_droid": ServeConfig("pi05_droid", droid_inputs, 8, action_horizon=15, discrete_state_input=True,
                              asset_id="droid", state_dims=8),
    "towel_fold": ServeConfig("towel_fold", towel.inputs, 14, action_horizon=20, discrete_state_input=True,
                               asset_id="towel_fold", default_prompt=towel.TASK, outputs=towel.to_absolute,
                               state_dims=14, previous_actions_to_model=towel.to_delta, control_hz=10),
}


def resolve_config(name: str) -> ServeConfig:
    if ":" not in name:
        return CONFIGS[name]
    module, attr = name.split(":", 1)
    cfg = getattr(import_module(module), attr)
    if not isinstance(cfg, ServeConfig):
        raise TypeError(f"{name} must identify a ServeConfig")
    return cfg


class ServedPolicy:
    def __init__(self, cfg: ServeConfig, policy, norm_stats: dict[str, NormStats], seed: int | None = None):
        self.cfg = cfg
        self.policy = policy  # openpi_mac.mlx_pi.runtime.Policy
        self.norm = norm_stats
        self.rng = np.random.default_rng(seed)
        m = policy.model.cfg
        training_config = getattr(policy.model, "_training_config", None)
        if training_config is not None and training_config != cfg.name:
            raise ValueError(f"checkpoint was converted for {training_config}, requested {cfg.name}")
        if not m.pi05 or cfg.action_horizon != m.action_horizon:
            raise ValueError("checkpoint does not match the configured pi0.5 policy")
        for key, dims in (("actions", cfg.output_dims), ("state", cfg.state_dims if cfg.state_dims is not None else 1)):
            stat = norm_stats.get(key)
            if stat is None:
                raise ValueError(f"missing {key} normalization stats")
            lo, hi = (stat.q01, stat.q99) if cfg.use_quantile_norm else (stat.mean, stat.std)
            if (lo is None or hi is None or lo.ndim != 1 or lo.shape != hi.shape
                    or not dims <= lo.size <= m.action_dim or not np.isfinite([lo, hi]).all()
                    or (cfg.use_quantile_norm and np.any(hi < lo))):
                raise ValueError(f"invalid {key} normalization stats for {dims} dimensions")
        self._state_dims = cfg.state_dims if cfg.state_dims is not None else norm_stats["state"].mean.size
        self._supports_rtc = (getattr(policy, "backend", "mlx") != "metal-engine"
                              and (cfg.outputs is None or cfg.previous_actions_to_model is not None))
        self._noise_shape = (1, m.action_horizon, m.action_dim)

    def close(self):
        self.policy.close()

    @property
    def metadata(self) -> dict:
        m = self.policy.model.cfg
        out = {"config": self.cfg.name, "backend": getattr(self.policy, "backend", "mlx"), "dtype": m.dtype, "action_horizon": m.action_horizon,
               "num_steps": self.policy.cfg.num_steps, "rtc": self._supports_rtc, "action_dim": self.cfg.output_dims}
        if self.cfg.control_hz is not None:
            out["control_hz"] = self.cfg.control_hz
        return out

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Infer from an openpi observation with optional RTC context.

        Send the remaining actions as `rtc.previous_actions` in robot units,
        aligned to the observation timestep. Include any hold actions the
        executor predicts it will use before the reply. `rtc.delay` gives the
        number of committed rows, with any further overlap used as soft
        guidance. The optional `rtc.guidance_weight` overrides the guidance cap.
        """
        images, state = self.cfg.inputs(obs)
        if state.shape != (self._state_dims,):
            raise ValueError(f"expected {self._state_dims} state values")
        quantile = self.cfg.use_quantile_norm
        stats = self.norm["actions"]
        norm_eps = 1e-8 if self.cfg.lerobot_preprocessing else 1e-6
        action_eps = 0.0 if self.cfg.lerobot_preprocessing else 1e-6
        if self.cfg.lerobot_preprocessing:
            state = state.astype(np.float32)
        state_n = normalize(state, self.norm["state"], quantile, eps=norm_eps)
        kwargs = {}
        if (rtc := obs.get("rtc")) is not None:
            if not self._supports_rtc:
                raise ValueError("RTC requires a transform from robot targets to model actions")
            if not isinstance(rtc, dict) or not {"previous_actions", "delay"} <= rtc.keys():
                raise ValueError("RTC requires previous_actions and delay")
            prior = np.asarray(rtc["previous_actions"], dtype=np.float32)
            if prior.ndim != 2 or prior.shape[1] != self.cfg.output_dims:
                raise ValueError("RTC previous_actions must have shape [overlap, robot action dimensions]")
            aligned = prior
            if self.cfg.previous_actions_to_model is not None:
                aligned = self.cfg.previous_actions_to_model(state, prior)
            kwargs = {"previous_actions": normalize(aligned, stats, quantile, eps=action_eps), "delay": rtc["delay"]}
            if "guidance_weight" in rtc:
                kwargs["guidance_weight"] = rtc["guidance_weight"]
        if noise is None:
            noise = self.rng.standard_normal(self._noise_shape).astype(np.float32)
        t0 = time.monotonic()
        actions, timing = self.policy.infer_with_timing(
            images, _prompt(obs, self.cfg.default_prompt), state_n, noise=noise, **kwargs
        )
        infer_ms = (time.monotonic() - t0) * 1000
        actions = unnormalize(actions, stats, quantile, eps=action_eps)[..., : self.cfg.output_dims]
        if self.cfg.outputs is not None:
            actions = self.cfg.outputs(actions, state)
        if kwargs:
            # Preserve the executed actions across the floating-point normalization round trip.
            frozen = min(len(prior), kwargs["delay"])
            actions[:frozen] = prior[:frozen]
        return {"actions": np.asarray(actions), "policy_timing": {"infer_ms": infer_ms, **timing}}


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
                       quant: str | None = None, prefill_quant: PrefillQuant | None = None,
                       prefill_calibration: str | None = None, smooth_alpha: float = 0.5,
                       tuned: bool = False, expert_attention: AttentionLayout | None = None,
                       options=None, adapter: str | Path | None = None) -> ServedPolicy:
    """checkpoint: MLX-converted dir (or PyTorch safetensors). norm_stats: a norm_stats.json or the
    openpi checkpoint dir (then assets/<asset_id>/norm_stats.json is used)."""
    from openpi_mac.mlx_pi.convert import load_pretrained
    from openpi_mac.inference_options import add_mlx_args, policy_from_options
    import argparse

    if options is None:
        parser = argparse.ArgumentParser(add_help=False)
        add_mlx_args(parser)
        options = parser.parse_args([])
        options.dtype, options.steps, options.quant = dtype, num_steps, quant
        options.prefill_quant, options.prefill_calibration = prefill_quant, prefill_calibration
        options.smooth_alpha, options.tuned, options.expert_attention = smooth_alpha, tuned, expert_attention
    cfg = resolve_config(config)
    ckpt = Path(checkpoint).expanduser()
    adapter = adapter or options.adapter
    stats_path = Path(norm_stats or adapter or ckpt).expanduser()
    if adapter is not None and norm_stats is None and stats_path.is_file():
        stats_path = stats_path.parent
    stats = (load_lerobot_norm_stats(stats_path) if cfg.lerobot_preprocessing else
             load_norm_stats(find_norm_stats(stats_path, cfg.asset_id)))
    if getattr(options, "engine", "mlx") == "metal":
        from openpi_mac.metal_engine.engine import MetalPolicy
        from openpi_mac.metal_engine.options import EngineOptions

        if adapter is not None:
            raise ValueError("the Metal engine serves merged checkpoints only")
        pol = MetalPolicy(ckpt, action_horizon=cfg.action_horizon, num_steps=options.steps,
                          discrete_state_input=cfg.discrete_state_input,
                          lerobot_preprocessing=cfg.lerobot_preprocessing,
                          options=EngineOptions.parse(getattr(options, "engine_option", None)))
    else:
        model = load_pretrained(ckpt, dtype=options.dtype, action_horizon=cfg.action_horizon)
        pol = policy_from_options(model, options, cfg.discrete_state_input,
                                  lerobot_preprocessing=cfg.lerobot_preprocessing, adapter=adapter)
    try:
        return ServedPolicy(cfg, pol, stats, seed=seed)
    except Exception:
        pol.close()
        raise
