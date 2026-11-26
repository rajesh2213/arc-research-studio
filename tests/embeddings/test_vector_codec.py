"""Offline tests for little-endian float32 embedding codec."""

from __future__ import annotations

import numpy as np
import pytest

from embeddings.vector_codec import decode_float32_le, encode_float32_le


def test_round_trip_preserves_values() -> None:
    original = np.asarray([0.0, -1.5, 2.25, 1e-3], dtype=np.float32)
    payload, dimension = encode_float32_le(original)
    assert dimension == 4
    assert len(payload) == 16
    decoded = decode_float32_le(payload, dimension)
    assert decoded.dtype == np.float32
    assert decoded.shape == (4,)
    np.testing.assert_allclose(decoded, original, rtol=0, atol=0)


def test_encode_forces_little_endian_layout() -> None:
    payload, dimension = encode_float32_le([1.0, 2.0])
    assert dimension == 2
                                                  
    expected = np.asarray([1.0, 2.0], dtype="<f4").tobytes()
    assert payload == expected


def test_rejects_empty_and_non_1d() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        encode_float32_le([])
    with pytest.raises(ValueError, match="one-dimensional"):
        encode_float32_le([[1.0, 2.0]])


def test_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        encode_float32_le([1.0, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        encode_float32_le([1.0, float("inf")])


def test_decode_rejects_wrong_length_and_dimension() -> None:
    payload, dimension = encode_float32_le([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="Malformed"):
        decode_float32_le(payload, dimension + 1)
    with pytest.raises(ValueError, match="positive integer"):
        decode_float32_le(payload, 0)
    with pytest.raises(ValueError, match="Malformed"):
        decode_float32_le(payload[:-1], dimension)
