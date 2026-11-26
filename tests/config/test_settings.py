from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.settings import (
    RetrievalSettings,
    Settings,
    clear_settings_cache,
    get_settings,
    load_env,
    production_retrieval_kwargs,
)
from knowledge_graph.database import create_database_engine


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    clear_settings_cache()
    yield
    clear_settings_cache()


def test_load_env_returns_default_path():
    path = load_env()
    assert path.name == ".env"


def test_settings_accepts_psycopg_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://user:pass@localhost:5432/arc",
    )
    clear_settings_cache()
    settings = get_settings()
    assert settings.database_url is not None
    assert settings.database_url.startswith("postgresql+psycopg://")


def test_settings_rejects_non_psycopg_scheme(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/arc")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_create_engine_requires_url_when_unset(monkeypatch: pytest.MonkeyPatch):
    empty = Settings.model_construct(database_url=None)
    monkeypatch.setattr("config.settings.get_settings", lambda: empty)
    with pytest.raises(ValueError, match="DATABASE_URL is not set"):
        create_database_engine()


def test_retrieval_defaults_match_the_selected_experiment(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "ARC_RETRIEVAL_MODE",
        "ARC_RETRIEVAL_PRE_FUSION_K",
        "ARC_RETRIEVAL_RERANK_POOL",
        "ARC_RETRIEVAL_RRF_K0",
        "ARC_RETRIEVAL_BM25_WEIGHT",
        "ARC_RETRIEVAL_VECTOR_WEIGHT",
        "ARC_RETRIEVAL_EXPAND",
    ):
        monkeypatch.delenv(name, raising=False)

    kwargs = production_retrieval_kwargs()

    assert kwargs == {
        "mode": "hybrid_rrf_rerank",
        "candidate_k": 20,
        "pre_fusion_k": 30,
        "k0": 60,
        "bm25_weight": 1.0,
        "vector_weight": 1.0,
        "expand": False,
    }
    assert RetrievalSettings().embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert RetrievalSettings().reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert RetrievalSettings().reranker_device == "cpu"


def test_retrieval_env_override_changes_only_the_named_knob(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ARC_RETRIEVAL_RERANK_POOL", "15")
    settings = RetrievalSettings()
    assert settings.rerank_pool == 15
    assert settings.k0 == 60
    assert settings.pre_fusion_k == 30
    monkeypatch.setenv("ARC_RETRIEVAL_PRE_FUSION_K", "0")
    with pytest.raises(ValidationError):
        RetrievalSettings()


def test_create_engine_accepts_explicit_url():
    pytest.importorskip("psycopg", reason='needs the postgres extra: pip install -e ".[postgres]"')
    # Do not connect — only construct the Engine object.
    engine = create_database_engine(
        "postgresql+psycopg://user:pass@localhost:5432/arc"
    )
    try:
        assert str(engine.url).startswith("postgresql+psycopg://")
    finally:
        engine.dispose()
