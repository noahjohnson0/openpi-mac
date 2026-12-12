"""Test-wide settings, applied before MLX is imported.

MLX >= 0.32 runs float32 matmuls as TF32 on GPUs with matmul units (M5), which is ~1e-3
relative error: far above the 2e-4 fp32 parity tolerance. Parity is about the model code,
so the tests compare in true float32. Inference speed runs keep MLX's default.
"""

import os

os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402

# Hosted CI runners have no Metal device: run the weight-free tests on the MLX CPU backend.
if os.getenv("OPENPI_MAC_TEST_DEVICE") == "cpu" or not mx.metal.is_available():
    mx.set_default_device(mx.cpu)
