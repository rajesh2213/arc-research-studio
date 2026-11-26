
from __future__ import annotations

from typing import Any

__all__ = [
    "EmbeddingModel",
    "decode_float32_le",
    "encode_float32_le",
]


def __getattr__(name: str) -> Any:
    if name == "EmbeddingModel":
        from .encoder import EmbeddingModel

        return EmbeddingModel
    if name in {"encode_float32_le", "decode_float32_le"}:
        from . import vector_codec

        return getattr(vector_codec, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
