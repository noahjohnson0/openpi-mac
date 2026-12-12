"""Flow-matching sampling, openpi's freeze filter, and accumulated AdamW updates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from openpi_mac.mlx_pi.lora import LoRALinear, add_adapters
from openpi_mac.mlx_pi.model import Prefix


@dataclass(frozen=True)
class Schedule:
    warmup: int = 1_000
    peak: float = 2.5e-5
    decay: int = 30_000
    end: float = 2.5e-6

    def __post_init__(self):
        if not 0 <= self.warmup < self.decay or min(self.peak, self.end) < 0:
            raise ValueError("require 0 <= warmup < decay and nonnegative learning rates")

    def __call__(self, step):
        frac = mx.clip((step.astype(mx.float32) - self.warmup) / (self.decay - self.warmup), 0, 1)
        cosine = self.end + (self.peak - self.end) * (1 + mx.cos(mx.pi * frac)) / 2
        if self.warmup == 0:
            return cosine
        start = self.peak / (self.warmup + 1)
        linear = start + (self.peak - start) * step / self.warmup
        return mx.where(step < self.warmup, linear, cosine)


def configure(model, *, vlm, expert, checkpoint=True, freeze_vision=False, bf16_gelu=True, packed_heads=True):
    if not model.cfg.pi05 or (vlm is None and expert is None):
        raise ValueError("training requires pi0.5 and at least one LoRA variant")
    if checkpoint is True:
        checkpoint = "all"
    elif checkpoint is False:
        checkpoint = "none"
    if checkpoint not in ("all", "prefix", "vlm", "vision", "mlp", "none"):
        raise ValueError(f"unknown checkpoint scope: {checkpoint}")
    add_adapters(model, vlm=vlm, expert=expert)
    for stack, variant in ((model.vlm, vlm), (model.expert, expert)):
        if variant is not None:
            stack.freeze()
            for module in stack.modules():
                if isinstance(module, LoRALinear):
                    module.packed_heads = packed_heads
                    module.unfreeze(keys=["lora_a", "lora_b"])
        stack.checkpoint = checkpoint == "all" or (stack is model.vlm and checkpoint in ("prefix", "vlm"))
    if checkpoint == "mlp":
        for layer in model.vlm.layers:
            layer.mlp.checkpoint_activation = True
        for layer in model.vision.layers:
            layer.mlp.checkpoint_activation = not freeze_vision
    model.vision.training_gelu_bf16 = bf16_gelu
    if freeze_vision:
        model.vision.freeze()
    model.vision.stop_gradient = freeze_vision
    model.vision.checkpoint = checkpoint in ("vision", "prefix", "all") and not freeze_vision
    # openpi keeps trainable master parameters in fp32. Cast vision weights on use.
    model.load_weights([(key, value.astype(mx.float32)) for key, value in
                        tree_flatten(model.trainable_parameters()) if value.dtype != mx.float32], strict=False)
    model.train()
    mx.eval(model.parameters())


def flow_samples(actions: mx.array, key: mx.array):
    noise_key, time_key = mx.random.split(key)
    noise = mx.random.normal(actions.shape, key=noise_key)
    # Beta(3/2, 1) has CDF t**(3/2).
    time = mx.random.uniform(shape=(actions.shape[0],), key=time_key) ** (2 / 3)
    return noise, time * 0.999 + 0.001


def _adamw(schedule):
    return optim.AdamW(schedule, betas=[0.9, 0.95], eps=1e-8, weight_decay=1e-10, bias_correction=True)


class Trainer:
    def __init__(self, model, schedule=Schedule(), *, compile=False):
        self.model = model
        self.optimizer = _adamw(schedule)
        self.optimizer.init(model.trainable_parameters())
        self._value_and_grad = nn.value_and_grad(model, model.loss)
        mx.eval(self.optimizer.state)

        self.compile = compile
        if compile:
            # Only publish weights and moments after checking the gradient norm.
            # MLX traces model parameters as inputs, including frozen weights.
            def update(grad, opt_state):
                grad, norm = optim.clip_grad_norm(grad, 1.0)
                optimizer = _adamw(schedule)
                optimizer.state = tree_map(lambda x: x, opt_state)
                params = optimizer.apply_gradients(grad, model.trainable_parameters())
                return params, optimizer.state, norm

            def differentiate(batch, key):
                images, masks, tokens, token_mask, state, actions = batch
                noise, time = flow_samples(actions, key)
                # value_and_grad and layer checkpointing substitute parameter
                # tracers during autodiff. Restore the captured inputs even when
                # the caller accumulates this gradient without an optimizer step.
                previous = model.trainable_parameters()
                try:
                    return self._value_and_grad(Prefix(images, masks, tokens, token_mask), state, actions, noise, time)
                finally:
                    model.update(previous)

            def full_update(batch, key, opt_state):
                loss, grad = differentiate(batch, key)
                return loss, *update(grad, opt_state)

            def accumulate(batch, key, total, previous):
                loss, grad = differentiate(batch, key)
                n = len(batch[-1])
                if previous is None:
                    weighted = tree_map(lambda g: g * n, grad)
                else:
                    weighted = tree_map(lambda prev, g: prev + g * n, previous, grad)
                return total + loss * n, weighted

            self._full_update = mx.compile(full_update, inputs=model.state)
            self._accumulate = mx.compile(accumulate, inputs=model.state)
            self._update = mx.compile(update, inputs=model.state)

    def step(self, batches, key, *, profile=False, batch_size=None):
        if self.compile and not profile:
            return self._compiled_step(batches, key, batch_size)
        return self._eager_step(batches, key, profile)

    def _compiled_step(self, batches, key, batch_size):
        total, examples, grads = mx.array(0.0), 0, None
        batches = iter(batches)
        for prefix, state, actions in batches:
            batch = (prefix.images, prefix.image_masks, prefix.tokens, prefix.token_mask, state, actions)
            key, sample_key = mx.random.split(key)
            n = len(actions)
            if n == batch_size and examples == 0:
                if next(batches, None) is not None:
                    raise ValueError(f"more than {batch_size} examples supplied")
                loss, params, opt_state, norm = self._full_update(batch, sample_key, self.optimizer.state)
                examples = n
                break
            total, grads = self._accumulate(batch, sample_key, total, grads)
            examples += n
            if examples != batch_size:
                mx.eval(total, grads)  # release activations before the next microbatch
        else:
            if not examples or (batch_size is not None and examples != batch_size):
                raise ValueError(f"unexpected number of examples: {examples}")
            loss = total / examples
            params, opt_state, norm = self._update(tree_map(lambda g: g / examples, grads), self.optimizer.state)
        mx.eval(loss, norm, params, opt_state)
        grad_norm = norm.item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"nonfinite gradient norm at step {self.optimizer.step.item()}")
        self.model.update(params)
        self.optimizer.state = opt_state
        return {"loss": loss.item(), "grad_norm": grad_norm, "lr": self.optimizer.learning_rate.item(),
                "samples": examples}

    def _eager_step(self, batches, key, profile):
        gradients = None
        loss_total, examples = 0.0, 0
        times = dict(data=0., dispatch=0., forward=0., backward=0., clip=0., optimizer=0., readback=0.)
        start = perf_counter()
        for prefix, state, actions in batches:
            times["data"] += perf_counter() - start
            start = perf_counter()
            key, sample_key = mx.random.split(key)
            noise, time = flow_samples(actions, sample_key)
            loss, grad = self._value_and_grad(prefix, state, actions, noise, time)
            n = actions.shape[0]
            grad = tree_map(lambda g: g * n, grad)
            gradients = grad if gradients is None else tree_map(mx.add, gradients, grad)
            if profile:
                times["dispatch"] += perf_counter() - start
                start = perf_counter()
                mx.eval(loss)
                times["forward"] += perf_counter() - start
                start = perf_counter()
            mx.eval(loss, gradients)
            times["backward"] += perf_counter() - start
            start = perf_counter()
            loss_total += loss.item() * n
            examples += n
            times["readback"] += perf_counter() - start
            start = perf_counter()
        if not examples:
            raise ValueError("empty training batch")
        gradients = tree_map(lambda g: g / examples, gradients)
        gradients, norm = optim.clip_grad_norm(gradients, 1.0)
        if not mx.isfinite(norm).item():
            raise FloatingPointError(f"nonfinite gradient norm at step {self.optimizer.step.item()}")
        times["clip"] = perf_counter() - start
        start = perf_counter()
        self.optimizer.update(self.model, gradients)
        mx.eval(self.model.trainable_parameters(), self.optimizer.state)
        times["optimizer"] = perf_counter() - start
        start = perf_counter()
        result = {"loss": loss_total / examples, "grad_norm": norm.item(),
                  "lr": self.optimizer.learning_rate.item(), "samples": examples}
        if profile:
            times["readback"] += perf_counter() - start
            result["profile_seconds"] = times
        return result
