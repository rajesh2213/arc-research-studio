"""Binary vector codec for persistent chunk embeddings.

Storage format
--------------
- Contiguous little-endian IEEE-754 float32 values.
- Length in bytes must equal ``dimension * 4``.
- Host endianness is irrelevant: encoding always uses ``<f4``.
- Values must be finite (no NaN / ±Inf).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_DTYPE = np.dtype("<f4")  # little-endian float32


def encode_float32_le(vector: Any) -> tuple[bytes, int]:
    """Serialize a 1-d vector to little-endian float32 bytes.

    Returns ``(payload, dimension)``.
    """
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Embedding vector must be one-dimensional")
    if arr.size == 0:
        raise ValueError("Embedding vector must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding vector must contain only finite values")

    encoded = np.asarray(arr, dtype=_DTYPE)
    payload = encoded.tobytes(order="C")
    dimension = int(encoded.shape[0])
    if len(payload) != dimension * 4:
        raise ValueError("Encoded vector byte length does not match dimension")
    return payload, dimension


def decode_float32_le(payload: bytes | bytearray | memoryview, dimension: int) -> NDArray[np.float32]:
    """Deserialize little-endian float32 bytes into a 1-d float32 array."""
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    raw = bytes(payload)
    expected = dimension * 4
    if len(raw) != expected:
        raise ValueError(
            f"Malformed vector bytes: expected {expected} bytes for dimension "
            f"{dimension}, got {len(raw)}"
        )
    arr = np.frombuffer(raw, dtype=_DTYPE).copy()
    if arr.shape != (dimension,):
        raise ValueError("Decoded vector shape does not match dimension")
    if not np.isfinite(arr).all():
        raise ValueError("Decoded embedding contains non-finite values")
    return arr.astype(np.float32, copy=False)
