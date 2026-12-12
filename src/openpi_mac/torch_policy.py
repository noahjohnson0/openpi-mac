"""Load openpi PyTorch pi0 / pi0.5 on Apple Silicon (MPS) and build observations."""

import dataclasses
import time

import numpy as np
from safetensors import safe_open
import torch

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.config import Pi0Config
from openpi_mac.tokenizer import PaligemmaTokenizer
from openpi_mac.torch_model.pi0_pytorch import PI0Pytorch

IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


@dataclasses.dataclass
class Observation:
    """Mirror of the fields openpi's PyTorch preprocessing reads."""

    images: dict
    image_masks: dict
    state: torch.Tensor
    tokenized_prompt: torch.Tensor
    tokenized_prompt_mask: torch.Tensor
    token_ar_mask: torch.Tensor | None = None
    token_loss_mask: torch.Tensor | None = None


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(
    config: Pi0Config | None = None,
    checkpoint=CHECKPOINT_DIR / "model.safetensors",
    device: torch.device | str = "mps",
    key_prefix: str = "",
    tensor_source=None,
    model_factory=PI0Pytorch,
) -> PI0Pytorch:
    """Build PI0Pytorch and stream weights in key by key (keeps peak RAM near one model copy).

    `key_prefix` is stripped from checkpoint keys (lerobot/pi0 uses "model.", lerobot/pi05_base none).
    `tensor_source` optionally replaces the safetensors file with a mapping name -> torch.Tensor.
    """
    config = config or Pi0Config()
    device = torch.device(device)
    t0 = time.perf_counter()
    model = model_factory(config)
    params = dict(model.named_parameters())
    loaded = set()
    if tensor_source is None:
        f = safe_open(str(checkpoint), "pt")
        keys, get = list(f.keys()), f.get_tensor
    else:
        keys, get = list(tensor_source.keys()), tensor_source.__getitem__
    # PaliGemma ties embed_tokens to lm_head; named_parameters() lists only one of them.
    emb = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    lm = "paligemma_with_expert.paligemma.lm_head.weight"
    for k in keys:
        name = k[len(key_prefix) :] if key_prefix and k.startswith(key_prefix) else k
        if name == lm and lm not in params and emb in params:
            name = emb
        if name not in params:
            continue
        p = params[name]
        t = get(k)
        if tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"shape mismatch {name}: {tuple(t.shape)} vs {tuple(p.shape)}")
        with torch.no_grad():
            p.data = t.to(p.dtype)
        loaded.add(name)
    missing = [n for n in params if n not in loaded]
    if missing:
        raise ValueError(f"{len(missing)} params missing from checkpoint, e.g. {missing[:5]}")
    model = model.to(device).eval()
    print(f"loaded {len(loaded)} tensors in {time.perf_counter() - t0:.1f}s -> {device}")
    return model


def make_observation(
    images: dict[str, np.ndarray],
    prompt: str,
    state: np.ndarray,
    tokenizer: PaligemmaTokenizer,
    device,
    pi05: bool = True,
    action_dim: int = 32,
    discrete_state_input: bool | None = None,
) -> Observation:
    """images: HWC 224x224 uint8 or float in [0,1] (model takes BCHW in [-1,1]); state: normalized to ~[-1, 1]."""
    imgs, masks = {}, {}
    for key in IMAGE_KEYS:
        if key in images:
            im = np.asarray(images[key])
            im = im.astype(np.float32) / 255.0 if im.dtype == np.uint8 else im.astype(np.float32)
            imgs[key] = torch.from_numpy(im * 2.0 - 1.0).permute(2, 0, 1)[None].contiguous().to(device)
            masks[key] = torch.ones(1, dtype=torch.bool, device=device)
        else:
            imgs[key] = -torch.ones(1, 3, 224, 224, device=device)
            masks[key] = torch.zeros(1, dtype=torch.bool, device=device)
    padded = np.zeros(action_dim, dtype=np.float32)
    padded[: len(state)] = state
    # openpi tokenizes the unpadded state (TokenizePrompt runs before PadStatesAndActions).
    include_state = pi05 if discrete_state_input is None else discrete_state_input
    tokens, mask = tokenizer.tokenize(prompt, np.asarray(state) if include_state else None)
    return Observation(
        images=imgs,
        image_masks=masks,
        state=torch.from_numpy(padded)[None].to(device),
        tokenized_prompt=torch.from_numpy(tokens)[None].long().to(device),
        tokenized_prompt_mask=torch.from_numpy(mask)[None].to(device),
    )


def sync(device):
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
