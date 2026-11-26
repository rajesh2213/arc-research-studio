"""Offline smoke and execution checks for the two local retrieval models.

These tests show that the named cache directories load with hub traffic disabled,
that a missing cache fails with the model name, and that one process repeats
finite outputs. They do not show that an embedding or a reranker score is
semantically correct. Repeating the same call is not an independent reference.

``REPEAT_ATOL`` is the absolute tolerance between two CPU outputs of the same
input in one process. ``NORM_ATOL`` is the absolute tolerance for an L2 norm of
1. ``EmbeddingModel.encode`` sets ``normalize_embeddings=True``, so that norm
check follows the encoder configuration. Neither tolerance is a semantic bound.
"""

from __future__ import annotations

import numpy as np
import pytest

REPEAT_ATOL = 1e-5
NORM_ATOL = 1e-5
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_PASSAGE = "LoRA trains a low-rank update while the pretrained weights stay frozen."


def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    import huggingface_hub.constants as constants
    from huggingface_hub.errors import OfflineModeIsEnabled
    from huggingface_hub.utils._http import hf_request_event_hook
    import httpx

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert constants.is_offline_mode() is True
    with pytest.raises(OfflineModeIsEnabled):
        hf_request_event_hook(httpx.Request("GET", "https://huggingface.co/api/models"))


def _empty_cache(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import huggingface_hub.constants as constants

    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(constants, "HUGGINGFACE_HUB_CACHE", str(hub))


@pytest.mark.embeddings
def test_embedding_model_missing_cache_names_the_model(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from embeddings.encoder import EmbeddingModel

    _offline(monkeypatch)
    _empty_cache(monkeypatch, tmp_path)

    with pytest.raises(OSError, match=rf"Local model is unavailable: {EMBEDDING_MODEL} \("):
        EmbeddingModel(EMBEDDING_MODEL)


@pytest.mark.embeddings
def test_cross_encoder_missing_cache_names_the_model(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from retrieval.reranker import ResearchReranker

    _offline(monkeypatch)
    _empty_cache(monkeypatch, tmp_path)

    with pytest.raises(OSError, match=rf"Local model is unavailable: {RERANKER_MODEL} \("):
        ResearchReranker(RERANKER_MODEL, device="cpu")


@pytest.mark.local_retrieval_models
def test_cached_embedding_model_encodes_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    from embeddings.encoder import EmbeddingModel

    _offline(monkeypatch)
    model = EmbeddingModel(EMBEDDING_MODEL)
    first = np.asarray(model.encode([_PASSAGE, "unrelated catalog text"]), dtype=np.float32)
    second = np.asarray(model.encode([_PASSAGE, "unrelated catalog text"]), dtype=np.float32)

    assert model.model_name == EMBEDDING_MODEL
    assert first.shape == (2, 384)
    assert np.isfinite(first).all()
    norms = np.linalg.norm(first, axis=1)
    assert norms == pytest.approx([1.0, 1.0], abs=NORM_ATOL)
    assert second.shape == first.shape
    assert second == pytest.approx(first, abs=REPEAT_ATOL)


@pytest.mark.local_retrieval_models
def test_cached_cross_encoder_scores_offline_and_breaks_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    from retrieval.reranker import ResearchReranker

    _offline(monkeypatch)
    reranker = ResearchReranker(RERANKER_MODEL, device="cpu")
    pairs = [("What does LoRA train?", _PASSAGE), ("What does LoRA train?", "A recipe for bread.")]
    first = np.asarray(reranker.model.predict(pairs), dtype=np.float32).reshape(-1)
    second = np.asarray(reranker.model.predict(pairs), dtype=np.float32).reshape(-1)
    tied = reranker.rerank(
        "What does LoRA train?",
        [
            {"chunk_id": "b", "text": _PASSAGE},
            {"chunk_id": "a", "text": _PASSAGE},
        ],
        top_k=2,
    )

    assert reranker.model_name == RERANKER_MODEL
    assert first.shape == (2,)
    assert np.isfinite(first).all()
    assert second == pytest.approx(first, abs=REPEAT_ATOL)
    assert [hit["chunk_id"] for hit in tied] == ["a", "b"]
    assert tied[0]["score"] == pytest.approx(tied[1]["score"], abs=REPEAT_ATOL)
