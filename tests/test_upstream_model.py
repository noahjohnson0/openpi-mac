"""Direct CPU comparison with pinned openpi in the optional conversion environment."""

import dataclasses
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest


def test_upstream_fp32_model(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "third_party/openpi/src"))
    monkeypatch.syspath_prepend(str(root / "third_party/openpi/packages/openpi-client/src"))
    pytest.importorskip("flax")
    torch = pytest.importorskip("torch")
    from openpi.models_pytorch import gemma_pytorch as upstream_gemma
    from openpi.models_pytorch import pi0_pytorch as upstream_pi
    from openpi_mac.config import Pi0Config
    from openpi_mac.mlx_pi.config import dummy_config
    from openpi_mac.mlx_pi.convert import convert_tensors
    from openpi_mac.mlx_pi.model import Pi0, Prefix
    from openpi_mac.mlx_pi.parity import metrics
    from openpi_mac.torch_policy import Observation
    from transformers import PaliGemmaForConditionalGeneration, GemmaForCausalLM

    # Reduce model dimensions at construction. All forward methods are the pinned implementations.
    cfg = dataclasses.replace(dummy_config(dtype="float32"), action_horizon=10)
    def small_vlm(config):
        config.text_config.vocab_size = config._vocab_size = cfg.vocab_size
        config.vision_config.hidden_size = cfg.vision.width
        config.vision_config.intermediate_size = cfg.vision.mlp_dim
        config.vision_config.num_hidden_layers = cfg.vision.depth
        config.vision_config.num_attention_heads = cfg.vision.num_heads
        config.vision_config.projection_dim = config.projection_dim = cfg.vlm.width
        return PaliGemmaForConditionalGeneration(config)

    def small_expert(config):
        config.vocab_size = cfg.vocab_size
        return GemmaForCausalLM(config)

    monkeypatch.setattr(upstream_gemma, "PaliGemmaForConditionalGeneration", small_vlm)
    monkeypatch.setattr(upstream_gemma, "GemmaForCausalLM", small_expert)
    monkeypatch.setattr(upstream_pi._gemma, "get_config", {"vlm": cfg.vlm, "expert": cfg.expert}.__getitem__)
    torch.manual_seed(11)
    torch.set_num_threads(1)
    model = upstream_pi.PI0Pytorch(Pi0Config(paligemma_variant="vlm", action_expert_variant="expert",
                                            action_horizon=10, dtype="float32")).eval()
    # Exercise conditioning and residual gates even if a Transformers initializer zeroes them.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("norm.dense.weight", "norm.dense.bias")):
                parameter.normal_(std=0.05)
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    digest = hashlib.sha256()
    for key, arr in sorted(weights.items()):
        digest.update(key.encode() + b"\0" + arr.tobytes())

    rng = np.random.default_rng(7)
    images = rng.uniform(-1, 1, (3, 1, 224, 224, 3)).astype(np.float32)
    valid = [True, True, False]
    ids = np.array([[8, 12, 7, 19, 0, 0]], np.int64)
    noise = rng.standard_normal((1, 10, 32)).astype(np.float32)
    state = np.zeros((1, 32), np.float32)
    obs = Observation({k: torch.from_numpy(im).permute(0, 3, 1, 2) for k, im in zip(cfg.image_keys, images)},
                      {k: torch.tensor([v]) for k, v in zip(cfg.image_keys, valid)}, torch.from_numpy(state),
                      torch.from_numpy(ids), torch.from_numpy(ids != 0))
    with torch.inference_mode():
        ref = model.sample_actions(torch.device("cpu"), obs, noise=torch.from_numpy(noise), num_steps=10).numpy()
    with mx.stream(mx.cpu):
        port = Pi0(cfg)
        port.load_weights(list(convert_tensors({k: mx.array(a) for k, a in weights.items()}, mx.float32).items()))
        prefix = Prefix([mx.array(im) for im in images], [mx.array([v]) for v in valid],
                        mx.array(ids, mx.int32), mx.array(ids != 0))
        out = np.array(port.sample_actions(prefix, mx.array(state), mx.array(noise), num_steps=10))
    measured = metrics(out, ref)
    assert measured["rel_rms"] < 2e-4 and measured["max_abs"] < 1e-3, measured
    print(json.dumps({"reference": upstream_pi.__name__, "dtype": "float32", "device": "cpu",
                      "checkpoint": {"fixture": "dummy_config", "weight_seed": 11, "sha256": digest.hexdigest()},
                      "input_seed": 7, "noise_seed": 7, "cams": 2, "image_mask": valid, "prompt_tokens": 4,
                      "padded_tokens": 6, "horizon": 10, "steps": 10, "action_dims": 32,
                      "boundary": "shared prepared observation and noise to full raw action chunk",
                      "metrics": measured}))
