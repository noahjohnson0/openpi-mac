"""openpi's wire format: msgpack with NumPy arrays as tagged maps.

Byte-compatible with packages/openpi-client/src/openpi_client/msgpack_numpy.py, so the
unmodified openpi client (and every robot example built on it) can talk to this server.
Reimplemented here to avoid openpi-client's numpy<2 and dm-tree pins.
"""

from __future__ import annotations

import functools
import math

import msgpack
import numpy as np


MAX_FRAME = 16 * 1024 * 1024
_DTYPES = {np.dtype(order + kind).str for order in "<>" for kind in
           ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8")}


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.str not in _DTYPES:
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    array = b"__ndarray__" in obj
    if not array and b"__npgeneric__" not in obj:
        return obj
    if obj.get(b"dtype") not in _DTYPES:
        raise ValueError("unsupported array dtype")
    dtype = np.dtype(obj[b"dtype"])
    data = obj[b"data"]
    if not array:
        if type(data) not in (bool, int, float):
            raise ValueError("expected a numeric scalar")
        return dtype.type(data)
    shape = obj.get(b"shape")
    if not isinstance(shape, (tuple, list)) or len(shape) > 8 or any(
        type(n) is not int or not 0 <= n <= MAX_FRAME for n in shape
    ):
        raise ValueError("invalid array dimensions")
    size = math.prod(shape) * dtype.itemsize
    if type(data) is not bytes or size != len(data) or size > MAX_FRAME:
        raise ValueError("array size does not match its buffer")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
def unpackb(data):
    if type(data) is not bytes or len(data) > MAX_FRAME:
        raise ValueError("expected a bounded binary observation")
    return msgpack.unpackb(data, object_hook=unpack_array, max_map_len=4096, max_array_len=65536)
