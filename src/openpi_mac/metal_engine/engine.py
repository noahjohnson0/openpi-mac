"""The whole π0.5 action chunk on the Metal engine: SigLIP, Gemma prefix, expert flow denoising.

One program per prefix length records every stage; the host writes pixels, language embeddings and
noise into shared buffers, runs the program and reads the actions back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openpi_mac.metal_engine import weights as weights_io
from openpi_mac.metal_engine.expert import ExpertDenoiser
from openpi_mac.metal_engine.host import Context, Program, RunStats
from openpi_mac.metal_engine.prefill import PrefixEncoder
from openpi_mac.metal_engine.vision import VisionEncoder


class Pi05Engine:
    def __init__(self, checkpoint: str | Path, *, cameras: int, horizon: int, steps: int, max_text: int = 200,
                 ctx: Context | None = None, prefill_int8: str | Path | None = None, mlx_attention: bool = False):
        """`prefill_int8`: INT8 prefix projections exported by openpi_mac.metal_engine.quantize (the
        `--prefill-quant metal-int8` policy); BF16 projections otherwise. `mlx_attention` runs the prefix
        attention as MLX's unfused fallback (exact parity with the MLX policy, slower)."""
        ck = weights_io.Checkpoint(checkpoint)
        self.ck, self.cameras, self.horizon, self.steps = ck, cameras, horizon, steps
        self.ctx = ctx or Context()
        self.patches = (ck.config["vision"]["image_size"] // ck.config["vision"]["patch_size"]) ** 2
        image_tokens = cameras * self.patches
        max_prefix = image_tokens + max_text
        self.expert = ExpertDenoiser(self.ctx, weights_io.expert_weights(ck, steps), prefix_len=image_tokens,
                                     horizon=horizon, steps=steps, own_program=False, max_prefix=max_prefix)
        self.prefix = PrefixEncoder(self.ctx, weights_io.prefix_weights(ck, prefill_int8), tokens=image_tokens, kv=self.expert.kv,
                                    cache_rows=image_tokens + horizon, own_program=False, max_tokens=max_prefix,
                                    mlx_attention=mlx_attention)
        self.vision = VisionEncoder(self.ctx, weights_io.vision_weights(ck), images=cameras, out=self.prefix.x,
                                    own_program=False)
        self.width = ck.config["vlm"]["width"]
        self.action_dim = ck.config["action_dim"]
        self._programs: dict[tuple[int, int], Program] = {}

    def program(self, cameras: int, text_tokens: int) -> Program:
        """The recorded program for one camera count and prompt length (recorded on first use)."""
        key = (cameras, text_tokens)
        if key not in self._programs:
            prefix = cameras * self.patches + text_tokens
            prog = self.ctx.program()
            self.vision.record(prog, images=cameras)
            self.prefix.record(prog, tokens=prefix, cache_rows=prefix + self.horizon)
            self.expert.record(prog, prefix_len=prefix)
            self._programs[key] = prog
        return self._programs[key]

    def __call__(self, pixels: np.ndarray, tokens: np.ndarray, noise: np.ndarray) -> tuple[np.ndarray, RunStats]:
        """pixels [cameras, 224, 224, 3] float32 in [-1, 1]; tokens [n] int; noise [horizon, action_dim] float32."""
        cameras = pixels.shape[0]
        if not 1 <= cameras <= self.cameras:
            raise ValueError(f"engine holds buffers for up to {self.cameras} cameras")
        prog = self.program(cameras, len(tokens))
        self.vision.set_pixels(pixels)
        lang = weights_io.embed_tokens(self.ck, tokens)
        self.prefix.x.write(lang, cameras * self.patches * self.width * 2)
        self.expert.x_t.write(np.ascontiguousarray(noise, dtype=np.float32))
        stats = prog.run()
        return self.expert.x_t.view(np.float32, (self.horizon, self.action_dim)).copy(), stats


class _Model:
    """The parts of openpi_mac.mlx_pi.model.Pi0 that ServedPolicy reads."""

    def __init__(self, cfg, training_config):
        self.cfg = cfg
        self._training_config = training_config


class _PolicyConfig:
    def __init__(self, num_steps: int):
        self.num_steps = num_steps


class MetalPolicy:
    """Batch-1 π0.5 policy on the Metal engine with the interface of openpi_mac.mlx_pi.runtime.Policy
    (infer_with_timing), for serving. Matches the tuned BF16 MLX policy (`--tuned`, token bucket 0), or
    with a calibration file its `--prefill-quant metal-int8` variant."""

    backend = "metal-engine"

    def __init__(self, checkpoint: str | Path, *, action_horizon: int, num_steps: int = 10, cameras: int = 3,
                 discrete_state_input: bool | None = None, lerobot_preprocessing: bool = False,
                 prefill_calibration: str | Path | None = None, smooth_alpha: float = 0.5):
        import dataclasses
        import json

        from openpi_mac.mlx_pi.config import GemmaConfig, Pi0Config, SiglipConfig
        from openpi_mac.tokenizer import PaligemmaTokenizer

        path = Path(checkpoint).expanduser()
        folder = path if path.is_dir() else path.parent
        meta = json.loads((folder / "openpi_mac_config.json").read_text())
        fields = dict(meta["config"])
        for name in ("vlm", "expert"):
            fields[name] = GemmaConfig(**fields[name])
        fields["vision"] = SiglipConfig(**fields["vision"])
        cfg = dataclasses.replace(Pi0Config(**fields), action_horizon=action_horizon)
        if not cfg.pi05:
            raise ValueError("the Metal engine runs π0.5 checkpoints")
        self.model = _Model(cfg, meta.get("training_config"))
        self.cfg = _PolicyConfig(num_steps)
        int8 = None
        if prefill_calibration is not None:
            from openpi_mac.metal_engine import quantize

            int8 = quantize.ensure(folder, prefill_calibration, alpha=smooth_alpha, horizon=action_horizon)
        self.prefill_int8 = int8
        self.engine = Pi05Engine(folder, cameras=cameras, horizon=action_horizon, steps=num_steps,
                                 max_text=cfg.max_token_len, prefill_int8=int8)
        self.tok = PaligemmaTokenizer(cfg.max_token_len)
        self.discrete_state_input = cfg.pi05 if discrete_state_input is None else discrete_state_input
        self.lerobot_preprocessing = lerobot_preprocessing
        self.last_timing: dict[str, float] = {}

    def close(self):
        pass

    def prepare(self, images: dict[str, np.ndarray], prompt: str, state: np.ndarray):
        from openpi_mac.preprocess import lerobot_pixels, to_model_pixels

        keys = [k for k in self.model.cfg.image_keys if k in images and images[k] is not None]
        if not keys:
            raise ValueError("at least one recognized camera is required")
        preprocess = lerobot_pixels if self.lerobot_preprocessing else to_model_pixels
        pixels = np.stack([preprocess(images[k]) for k in keys])
        state = np.asarray(state)
        if state.ndim != 1 or state.size > self.model.cfg.action_dim:
            raise ValueError("expected one state vector within the model action dimension")
        # openpi tokenizes the unpadded state (TokenizePrompt runs before PadStatesAndActions).
        tokens, mask = self.tok.tokenize(prompt, state if self.discrete_state_input else None)
        return pixels, tokens[mask.astype(bool)].astype(np.int32)

    def infer_with_timing(self, images, prompt, state, noise=None, action_dim=None, *, previous_actions=None,
                          delay=0, guidance_weight=None):
        import time

        if previous_actions is not None:
            raise NotImplementedError("RTC guidance is not implemented on the Metal engine")
        t0 = time.perf_counter()
        h, d = self.model.cfg.action_horizon, self.model.cfg.action_dim
        if action_dim is not None and not 1 <= action_dim <= d:
            raise ValueError("action_dim outside model output dimensions")
        if noise is None:
            noise = np.random.default_rng().standard_normal((h, d)).astype(np.float32)
        noise = np.asarray(noise, dtype=np.float32).reshape(h, d)
        pixels, tokens = self.prepare(images, prompt, state)
        t1 = time.perf_counter()
        actions, stats = self.engine(pixels, tokens, noise)
        t2 = time.perf_counter()
        timing = {"prep_ms": (t1 - t0) * 1e3, "engine_ms": (t2 - t1) * 1e3, "gpu_ms": stats.gpu_ms}
        self.last_timing = timing
        return actions[:, :action_dim], timing

    def __call__(self, images, prompt, state, noise=None, action_dim=None):
        actions, _ = self.infer_with_timing(images, prompt, state, noise, action_dim)
        return actions
