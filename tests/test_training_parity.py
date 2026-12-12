"""FP32 training gradient parity across MLX checkpoint scopes and openpi's PyTorch forward."""

import dataclasses
import gc
import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from openpi_mac.config import CHECKPOINT_DIR
from openpi_mac.config import Pi0Config as TorchConfig
from openpi_mac.mlx_pi.config import dummy_config, pi05_config
from openpi_mac.mlx_pi.convert import convert_tensors, load_pretrained
from openpi_mac.mlx_pi.lora import LoRALinear, add_adapters
from openpi_mac.mlx_pi.model import Pi0, Prefix
from openpi_mac.mlx_pi.train.step import configure


def tiny_torch_model(torch, cfg):
    """Run the port's unmodified forward with small Hugging Face submodels."""
    from transformers import GemmaConfig, GemmaForCausalLM, PaliGemmaConfig, PaliGemmaForConditionalGeneration
    from openpi_mac.torch_model.gemma_pytorch import PaliGemmaWithExpertModel
    from openpi_mac.torch_model.pi0_pytorch import PI0Pytorch

    def gemma(c):
        return GemmaConfig(
            hidden_size=c.width, intermediate_size=c.mlp_dim, num_hidden_layers=c.depth,
            num_attention_heads=c.num_heads, num_key_value_heads=c.num_kv_heads, head_dim=c.head_dim,
            vocab_size=cfg.vocab_size, use_adarms=c.adarms, adarms_cond_dim=c.width if c.adarms else None,
            hidden_activation="gelu_pytorch_tanh",
        )

    v = cfg.vision
    pgc = PaliGemmaConfig(text_config=gemma(cfg.vlm).to_dict(), projection_dim=cfg.vlm.width, vision_config={
        "hidden_size": v.width, "intermediate_size": v.mlp_dim, "num_hidden_layers": v.depth,
        "num_attention_heads": v.num_heads, "image_size": v.image_size, "patch_size": v.patch_size,
        "layer_norm_eps": v.eps, "projection_dim": cfg.vlm.width, "hidden_act": "gelu_pytorch_tanh",
        "model_type": "siglip_vision_model", "vision_use_head": False,
    })
    pg = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    torch.nn.Module.__init__(pg)
    pg.paligemma = PaliGemmaForConditionalGeneration(pgc)
    pg.gemma_expert = GemmaForCausalLM(gemma(cfg.expert))
    pg.gemma_expert.model.embed_tokens = None
    pg.attn_impl = "eager"
    ref = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(ref)
    ref.config = TorchConfig(dtype="float32", action_dim=cfg.action_dim, action_horizon=cfg.action_horizon)
    ref.pi05 = True
    ref.gradient_checkpointing_enabled = False
    ref.paligemma_with_expert = pg
    w = cfg.expert.width
    ref.action_in_proj = torch.nn.Linear(cfg.action_dim, w)
    ref.action_out_proj = torch.nn.Linear(w, cfg.action_dim)
    ref.time_mlp_in = torch.nn.Linear(w, w)
    ref.time_mlp_out = torch.nn.Linear(w, w)
    return ref.float().eval()


def fixed_batch(cfg):
    rng = np.random.default_rng(41)
    batch = 2
    size = cfg.vision.image_size
    images = [rng.uniform(-1, 1, (batch, size, size, 3)).astype("f") for _ in range(2)]
    valid = [np.array([True, True]), np.array([False, True])]
    tokens = rng.integers(1, cfg.vocab_size, (batch, 12), dtype=np.int32)
    token_mask = np.arange(12) < np.array([7, 11])[:, None]
    shape = (batch, cfg.action_horizon, cfg.action_dim)
    state = rng.standard_normal((batch, cfg.action_dim), dtype=np.float32)
    actions = rng.standard_normal(shape, dtype=np.float32)
    actions[..., 7:] = 0
    noise = rng.standard_normal(shape, dtype=np.float32)
    time = np.array([0.183, 0.826], dtype=np.float32)
    return images, valid, tokens, token_mask, state, actions, noise, time


@pytest.mark.parametrize(
    "adapters,scope,compiled",
    [pytest.param(False, "all", False, id="cpu-dense-all"), pytest.param(True, "all", False, id="cpu-lora-all")]
    + [pytest.param(True, scope, True, id=f"compiled-lora-{scope}") for scope in ("all", "vision", "vlm", "prefix", "mlp")],
)
def test_checkpoint_parameter_gradients(adapters, scope, compiled):
    """Rematerialization must retain gradients to parameters inside each checkpoint."""
    with mx.stream(mx.default_device() if compiled else mx.cpu):
        cfg = dummy_config(dtype="float32")
        cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, image_size=28))
        mx.random.seed(17)
        model = Pi0(cfg)
        if adapters:
            configure(model, vlm="gemma_2b_lora", expert="gemma_300m_lora", checkpoint=scope)
        else:
            model.train()
            model.vision.checkpoint = model.vlm.checkpoint = model.expert.checkpoint = True
        images, valid, tokens, mask, *rest = fixed_batch(cfg)
        batch = (list(map(mx.array, images)), list(map(mx.array, valid)), *map(mx.array, (tokens, mask, *rest)))
        grad_fn = nn.value_and_grad(model, model.loss)

        def gradient(images, valid, tokens, mask, *rest):
            previous = model.trainable_parameters()
            try:
                return grad_fn(Prefix(images, valid, tokens, mask), *rest)
            finally:
                model.update(previous)

        run = mx.compile(gradient, inputs=model.state) if compiled else gradient
        loss_on, grads_on = run(*batch)
        mx.eval(loss_on, grads_on)
        model.vision.checkpoint = model.vlm.checkpoint = model.expert.checkpoint = False
        for layer in [*model.vision.layers, *model.vlm.layers]:
            layer.mlp.checkpoint_activation = False
        loss_off, grads_off = gradient(*batch)
        mx.eval(loss_off, grads_off)

    np.testing.assert_allclose(loss_on.item(), loss_off.item(), rtol=2e-6)
    expected, actual = dict(tree_flatten(grads_off)), dict(tree_flatten(grads_on))
    assert expected.keys() == actual.keys() == dict(tree_flatten(model.trainable_parameters())).keys()
    probes = ["vision.layers.0.mlp.fc1.weight", "vision.layers.0.mlp.fc2.weight"]
    for tower in ("vlm", "expert"):
        for factor in (("lora_a", "lora_b") if adapters else ("weight",)):
            probes.append(f"{tower}.layers.0.mlp.down_proj.{factor}")
    for key in probes:
        assert np.linalg.norm(np.array(expected[key])) > 0, key

    max_relative = 0.0
    max_key_bias = 0.0
    for key, ref in expected.items():
        ref, got = np.array(ref), np.array(actual[key])
        assert np.isfinite(ref).all() and np.isfinite(got).all(), key
        norm = np.linalg.norm(ref)
        if key.endswith(".self_attn.k_proj.bias"):
            # Adding a constant to every attention logit cancels in softmax.
            # The key bias gradient consists entirely of FP32 roundoff.
            magnitude = max(float(norm), float(np.linalg.norm(got)))
            assert magnitude < 1e-7, (key, magnitude)
            max_key_bias = max(max_key_bias, magnitude)
        elif norm == 0:
            np.testing.assert_array_equal(got, ref, err_msg=key)
        else:
            relative = np.linalg.norm(got - ref) / norm
            assert relative < 1e-4, (key, relative)
            max_relative = max(max_relative, float(relative))
    print(json.dumps({"adapters": adapters, "scope": scope, "compiled": compiled, "tensors": len(expected),
                      "max_tensor_relative_l2": max_relative, "max_key_bias_norm": max_key_bias,
                      "checkpointed_norms": {k: float(np.linalg.norm(np.array(actual[k]))) for k in probes}}))


def reference(torch, model, cfg, inputs):
    """Install openpi's original per-head einsums in the PyTorch Linear slots."""
    from openpi_mac.mlx_pi.convert import rename

    class TorchLoRA(torch.nn.Module):
        def __init__(self, linear, a, b, mode):
            super().__init__()
            self.weight = linear.weight
            self.a = torch.nn.Parameter(torch.from_numpy(a))
            self.b = torch.nn.Parameter(torch.from_numpy(b))
            self.mode = mode

        def forward(self, x):
            if self.mode == "input":
                low = torch.einsum("bti,hir->bthr", x, self.a)
                update = torch.einsum("bthr,hro->btho", low, self.b).flatten(-2)
            elif self.mode == "output":
                heads = x.reshape(*x.shape[:-1], self.a.shape[0], self.a.shape[1])
                low = torch.einsum("bthi,hir->bthr", heads, self.a)
                update = torch.einsum("bthr,hro->bto", low, self.b)
            else:
                update = torch.einsum("bti,ir,ro->bto", x, self.a, self.b)
            return torch.nn.functional.linear(x, self.weight) + update

    model.requires_grad_(False)
    rng = np.random.default_rng(8)
    params, wrappers = {}, {}
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, torch.nn.Linear) or not name.endswith(
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        ):
            continue
        path = rename(name + ".weight").removesuffix(".weight")
        if not path.startswith(("vlm.layers.", "expert.layers.")):
            continue
        is_vlm = path.startswith("vlm.")
        rank = 16 if is_vlm else 32
        c = cfg.vlm if is_vlm else cfg.expert
        o, i = layer.weight.shape
        if name.endswith("o_proj"):
            a_shape, b_shape = (c.num_heads, c.head_dim, rank), (c.num_heads, rank, o)
            mode = "output"
        elif ".self_attn." in name:
            h = o // c.head_dim
            a_shape, b_shape = (h, i, rank), (h, rank, c.head_dim)
            mode = "input"
        else:
            a_shape, b_shape = (i, rank), (rank, o)
            mode = "mlp"
        a = rng.normal(0, 0.01, a_shape).astype("f")
        b = rng.normal(0, 0.01, b_shape).astype("f")
        adapter = TorchLoRA(layer, a, b, mode)
        model.set_submodule(name, adapter)
        wrappers[path] = adapter
        params[path + ".lora_a"], params[path + ".lora_b"] = a, b

    images, valid, tokens, mask, state, actions, noise, time = inputs
    fixed = ([torch.from_numpy(a).permute(0, 3, 1, 2) for a in images],
             [torch.from_numpy(a) for a in valid], torch.from_numpy(tokens), torch.from_numpy(mask),
             torch.from_numpy(state))
    model._preprocess_observation = lambda observation, train: fixed
    loss = model(None, *map(torch.from_numpy, (actions, noise, time))).mean()
    loss.backward()
    gradients = {}
    for path, layer in wrappers.items():
        for name, value in (("lora_a", layer.a), ("lora_b", layer.b)):
            gradients[path + "." + name] = value.grad.numpy() if value.grad is not None else np.zeros(value.shape)
    return loss.item(), params, gradients


@pytest.mark.parametrize("full", [False, True], ids=["tiny", "pi05-base"])
def test_openpi_torch_lora_parity(full):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.siglip.check")
    torch.manual_seed(8)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")
    if full:
        if os.environ.get("OPENPI_MAC_TRAIN_FULL_PARITY") != "1":
            pytest.skip("set OPENPI_MAC_TRAIN_FULL_PARITY=1 for the fp32 checkpoint comparison")
        from openpi_mac.torch_policy import load_model

        path = CHECKPOINT_DIR / "model.safetensors"
        cfg = pi05_config(dtype="float32", action_horizon=10)
        ref = load_model(TorchConfig(dtype="float32", action_horizon=10, attn_impl="eager"),
                         checkpoint=path, device="cpu")
        torch.set_float32_matmul_precision("highest")
    else:
        cfg = dummy_config(dtype="float32")
        cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, image_size=28))
        ref = tiny_torch_model(torch, cfg)
        base = convert_tensors({k: mx.array(v.detach().numpy()) for k, v in ref.state_dict().items()}, mx.float32)
    inputs = fixed_batch(cfg)
    ref_loss, adapters, ref_grads = reference(torch, ref, cfg, inputs)
    del ref
    gc.collect()

    if full:
        model = load_pretrained(path, cfg=cfg)
    else:
        model = Pi0(cfg)
        model.load_weights(list(base.items()))
    add_adapters(model)
    model.train()
    model.freeze()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.packed_heads = True
            module.unfreeze(keys=["lora_a", "lora_b"])
    model.load_weights([(k, mx.array(v)) for k, v in adapters.items()], strict=False)

    images, valid, tokens, mask, state, actions, noise, time = inputs
    prefix = Prefix(list(map(mx.array, images)), list(map(mx.array, valid)), mx.array(tokens), mx.array(mask))
    args = (prefix, *map(mx.array, (state, actions, noise, time)))
    grad_fn = nn.value_and_grad(model, model.loss)
    def gradient(images, masks, tokens, token_mask, *rest):
        previous = model.trainable_parameters()
        try:
            return grad_fn(Prefix(images, masks, tokens, token_mask), *rest)
        finally:
            model.update(previous)

    for checkpoint, compiled in ((False, False), (True, False), (False, True), (True, True), ("mlp", True)):
        model.vision.checkpoint = model.vlm.checkpoint = model.expert.checkpoint = checkpoint is True
        for layer in [*model.vlm.layers, *model.vision.layers]:
            layer.mlp.checkpoint_activation = checkpoint == "mlp"
        if compiled:
            run = mx.compile(gradient, inputs=model.state)
            loss, gradients = run(prefix.images, prefix.image_masks, prefix.tokens, prefix.token_mask, *args[1:])
        else:
            loss, gradients = grad_fn(*args)
        mx.eval(loss, gradients)
        got = dict(tree_flatten(gradients))
        assert got.keys() == ref_grads.keys()
        diffs, norms, max_relative, max_absolute = [], [], 0.0, 0.0
        for key, want in ref_grads.items():
            actual = np.array(got[key])
            diff = float(np.linalg.norm(actual - want))
            norm = float(np.linalg.norm(want))
            diffs.append(diff)
            norms.append(norm)
            if norm > 1e-10:
                max_relative = max(max_relative, diff / norm)
            elif norm == 0:
                assert diff == 0, key
            max_absolute = max(max_absolute, float(np.max(np.abs(actual - want))))
        relative = float(np.linalg.norm(diffs) / np.linalg.norm(norms))
        print(json.dumps({"full": full, "checkpoint": checkpoint, "compiled": compiled, "torch_loss": ref_loss,
                          "mlx_loss": loss.item(), "absolute_loss_error": abs(loss.item() - ref_loss),
                          "gradient_relative_l2": relative, "max_tensor_relative_l2": max_relative,
                          "max_absolute_gradient_error": max_absolute, "gradient_tensors": len(got)}))
        np.testing.assert_allclose(loss.item(), ref_loss, rtol=2e-6, atol=1e-7)
        assert relative < 1e-4
        assert max_relative < 3e-4
