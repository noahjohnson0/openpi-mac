"""ctypes binding of the engine host library (native/metal_engine/host/engine.h).

The libraries are built by native/metal_engine/build.sh. Set OPENPI_MAC_METAL_ENGINE to a different build
directory to use another build. A context picks its kernels by GPU family: tensor-unit kernels on Apple family 10
(M5), simdgroup_matrix kernels on earlier GPUs. OPENPI_MAC_METAL_KERNELS=simd forces the second set.
"""

from __future__ import annotations

import ctypes
import dataclasses
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get("OPENPI_MAC_METAL_ENGINE", ROOT / "native" / "metal_engine" / "build"))


# MTLGPUFamilyApple10, the first GPU family with tensor units (Metal 4 tensor operations).
FAMILY_TENSOR_UNITS = 1010
LIBRARIES = {"tensor": "pi05.metallib", "simd": "pi05_simd.metallib"}


class _Binding(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("buffer", ctypes.c_int64), ("offset", ctypes.c_uint64)]


class _Bytes(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


class _Stats(ctypes.Structure):
    _fields_ = [("gpu_ms", ctypes.c_double), ("wall_ms", ctypes.c_double), ("encode_ms", ctypes.c_double),
                ("command_buffers", ctypes.c_int32)]


@dataclasses.dataclass(frozen=True)
class RunStats:
    gpu_ms: float
    wall_ms: float
    encode_ms: float
    command_buffers: int


def _load(path: Path):
    lib = ctypes.CDLL(str(path))
    p, i64, i32, u32, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64
    err = ctypes.c_char_p
    sig = {
        "pe_create": (p, [ctypes.c_char_p, err, ctypes.c_size_t]),
        "pe_destroy": (None, [p]),
        "pe_device_name": (ctypes.c_char_p, [p]),
        "pe_default_device_supports_family": (i32, [i32]),
        "pe_device_allocated": (u64, [p]),
        "pe_default_device_allocated": (u64, []),
        "pe_alloc": (i64, [p, u64]),
        "pe_contents": (p, [p, i64]),
        "pe_size": (u64, [p, i64]),
        "pe_free": (None, [p, i64]),
        "pe_pipeline": (i64, [p, ctypes.c_char_p, ctypes.c_char_p, err, ctypes.c_size_t]),
        "pe_pipeline_max_threads": (u32, [p, i64]),
        "pe_program": (i64, [p]),
        "pe_program_clear": (None, [p, i64]),
        "pe_program_size": (i32, [p, i64]),
        "pe_dispatch": (i32, [p, i64, i64, ctypes.POINTER(_Binding), i32, ctypes.POINTER(_Bytes), i32, u32,
                              ctypes.POINTER(u32), ctypes.POINTER(u32)]),
        "pe_split": (None, [p, i64, i32]),
        "pe_program_set_concurrent": (None, [p, i64, i32]),
        "pe_barrier": (None, [p, i64]),
        "pe_run": (ctypes.c_int, [p, i64, i32, i32, i32, ctypes.POINTER(_Stats), err, ctypes.c_size_t]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name, None)
        if fn is None:
            raise RuntimeError(f"{path} is out of date: run native/metal_engine/build.sh")
        fn.restype, fn.argtypes = res, args
    return lib


def default_device_allocated(build: Path | None = None) -> int | None:
    """MTLDevice.currentAllocatedSize of this process's default Metal device (MLX's allocations included),
    or None if the engine library is not built."""
    path = Path(build or BUILD) / "libpi05engine.dylib"
    if not path.exists():
        return None
    return int(_load(path).pe_default_device_allocated())


class Buffer:
    """A shared-storage Metal buffer with a NumPy view of its contents."""

    def __init__(self, ctx: Context, handle: int, nbytes: int):
        self.ctx, self.handle, self.nbytes = ctx, handle, nbytes
        address = ctx.lib.pe_contents(ctx.ptr, handle)
        self.raw = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(address))

    def view(self, dtype, shape=None, offset: int = 0) -> np.ndarray:
        dtype = np.dtype(dtype)
        count = (self.nbytes - offset) // dtype.itemsize if shape is None else int(np.prod(shape))
        out = self.raw[offset:offset + count * dtype.itemsize].view(dtype)
        return out if shape is None else out.reshape(shape)

    def write(self, array: np.ndarray, offset: int = 0) -> None:
        data = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
        if offset + data.size > self.nbytes:
            raise ValueError("write past the end of the buffer")
        self.raw[offset:offset + data.size] = data


class Context:
    """A device with one of the two kernel libraries: `kernels` is "tensor" or "simd" (default: by GPU family)."""

    def __init__(self, build: Path | None = None, kernels: str | None = None):
        build = Path(build or BUILD)
        self.lib = _load(build / "libpi05engine.dylib")
        err = ctypes.create_string_buffer(1024)
        tensor_units = bool(self.lib.pe_default_device_supports_family(FAMILY_TENSOR_UNITS))
        self.kernels = kernels or os.environ.get("OPENPI_MAC_METAL_KERNELS") or ("tensor" if tensor_units else "simd")
        if self.kernels not in LIBRARIES:
            raise ValueError(f"unknown kernel set {self.kernels!r}; choose from {', '.join(LIBRARIES)}")
        if self.kernels == "tensor" and not tensor_units:
            raise RuntimeError("Metal engine: the tensor-unit kernels need an Apple family 10 GPU (M5)")
        self.library_path = build / LIBRARIES[self.kernels]
        self.ptr = self.lib.pe_create(str(self.library_path).encode(), err, 1024)
        if not self.ptr:
            raise RuntimeError(f"Metal engine: {err.value.decode()}")
        self.device = self.lib.pe_device_name(self.ptr).decode()
        self._buffers: list[Buffer] = []
        self.pipeline_names: dict[int, str] = {}
        # Buffer bytes by origin: uploaded data (weights and derived tables) and working buffers
        # (activations, KV cache, scratch).
        self.uploaded_bytes = 0
        self.working_bytes = 0
        self._gelu_table: Buffer | None = None
        self.tables: dict[tuple, Buffer] = {}  # other derived tables, by shape

    def device_allocated(self) -> int:
        """MTLDevice.currentAllocatedSize: every Metal allocation of this process, in bytes."""
        return int(self.lib.pe_device_allocated(self.ptr))

    @property
    def simd(self) -> bool:
        return self.kernels == "simd"

    def close(self):
        if self.ptr:
            self.lib.pe_destroy(self.ptr)
            self.ptr = None

    def alloc(self, nbytes: int) -> Buffer:
        nbytes = max(16, int(nbytes))
        handle = self.lib.pe_alloc(self.ptr, nbytes)
        if handle < 0:
            raise MemoryError(f"cannot allocate {nbytes} bytes")
        buf = Buffer(self, handle, nbytes)
        self._buffers.append(buf)
        self.working_bytes += nbytes
        return buf

    def array(self, array: np.ndarray) -> Buffer:
        buf = self.alloc(array.nbytes)
        buf.write(array)
        self.working_bytes -= buf.nbytes
        self.uploaded_bytes += buf.nbytes
        return buf

    def pipeline(self, function: str, constants: dict[int, bool | int | float] | None = None) -> int:
        spec = []
        for index, value in sorted((constants or {}).items()):
            kind = "b" if isinstance(value, (bool, np.bool_)) else "i" if isinstance(value, (int, np.integer)) else "f"
            spec.append(f"{index}:{kind}:{int(value) if kind != 'f' else float(value)}")
        err = ctypes.create_string_buffer(4096)
        handle = self.lib.pe_pipeline(self.ptr, function.encode(), ";".join(spec).encode(), err, 4096)
        if handle < 0:
            raise RuntimeError(f"pipeline {function}: {err.value.decode()}")
        self.pipeline_names[handle] = function
        return handle

    def gelu_table(self) -> Buffer:
        """gelu_approx of every bf16 bit pattern, computed once by the kernels' own gelu_approx_bf16."""
        if self._gelu_table is None:
            self._gelu_table = self.alloc(65536 * 2)
            prog = self.program()
            prog.dispatch(self.pipeline("pe_gelu_table"), {0: self._gelu_table}, grid=(65536 // 32, 1, 1),
                          threadgroup=(32, 1, 1))
            prog.run()
        return self._gelu_table

    def program(self, concurrent: bool = False) -> Program:
        prog = Program(self, self.lib.pe_program(self.ptr))
        if concurrent:
            self.lib.pe_program_set_concurrent(self.ptr, prog.handle, 1)
        return prog


class Program:
    def __init__(self, ctx: Context, handle: int):
        self.ctx, self.handle = ctx, handle
        self._keep: list = []
        self.labels: list[str] = []  # pipeline function per dispatch, for profiling
        self.role = ""  # set by recorders before each operation; kept per dispatch in `roles`
        self.roles: list[str] = []

    def __len__(self) -> int:
        return self.ctx.lib.pe_program_size(self.ctx.ptr, self.handle)

    def clear(self):
        self.ctx.lib.pe_program_clear(self.ctx.ptr, self.handle)
        self._keep.clear()
        self.labels.clear()
        self.roles.clear()

    def dispatch(self, pipeline: int, buffers: dict[int, Buffer | tuple[Buffer, int]], grid, threadgroup,
                 constants: dict[int, bytes | np.ndarray] | None = None, threadgroup_memory: int = 0) -> int:
        bindings = []
        for index, value in buffers.items():
            buf, offset = value if isinstance(value, tuple) else (value, 0)
            bindings.append(_Binding(index, buf.handle, offset))
        blobs = []
        for index, value in (constants or {}).items():
            data = value.tobytes() if isinstance(value, np.ndarray) else bytes(value)
            holder = ctypes.create_string_buffer(data, len(data))
            self._keep.append(holder)
            blobs.append(_Bytes(index, len(data), ctypes.cast(holder, ctypes.c_void_p)))
        g = (ctypes.c_uint32 * 3)(*(list(grid) + [1] * (3 - len(grid))))
        t = (ctypes.c_uint32 * 3)(*(list(threadgroup) + [1] * (3 - len(threadgroup))))
        b = (_Binding * len(bindings))(*bindings)
        c = (_Bytes * len(blobs))(*blobs)
        index = self.ctx.lib.pe_dispatch(self.ctx.ptr, self.handle, pipeline, b, len(bindings), c, len(blobs),
                                         threadgroup_memory, g, t)
        if index < 0:
            raise RuntimeError("invalid dispatch")
        self.labels.append(self.ctx.pipeline_names.get(pipeline, "?"))
        self.roles.append(self.role)
        return index

    def barrier(self):
        """Order the next dispatch after every earlier one (concurrent programs)."""
        self.ctx.lib.pe_barrier(self.ctx.ptr, self.handle)

    def split(self, after: int):
        """End a command buffer after the first `after` dispatches."""
        self.ctx.lib.pe_split(self.ctx.ptr, self.handle, after)

    def run(self, repeat: int = 1, first: int = 0, last: int = -1) -> RunStats:
        stats = _Stats()
        err = ctypes.create_string_buffer(1024)
        if self.ctx.lib.pe_run(self.ctx.ptr, self.handle, first, last, repeat, ctypes.byref(stats), err, 1024):
            raise RuntimeError(f"Metal engine run failed: {err.value.decode()}")
        return RunStats(stats.gpu_ms, stats.wall_ms, stats.encode_ms, stats.command_buffers)


def u32(*values) -> bytes:
    return np.array(values, dtype=np.uint32).tobytes()


def i32(*values) -> bytes:
    return np.array(values, dtype=np.int32).tobytes()


def f32(*values) -> bytes:
    return np.array(values, dtype=np.float32).tobytes()
