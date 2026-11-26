from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise OSError(
                f"Local model is unavailable: {model_name} ({type(exc).__name__})"
            ) from None

    def encode(self, texts: str | Sequence[str]) -> NDArray[np.floating]:
        if isinstance(texts, str):
            texts = [texts]
        return self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def similarity(self, a: NDArray[np.floating], b: NDArray[np.floating]) -> float:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        b = np.asarray(b, dtype=np.float32).reshape(-1)
        return float(np.dot(a, b))
