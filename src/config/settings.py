"""Application settings.

Call ``load_env()`` once at process entrypoints (CLI, scripts, app startup).
Library code should read ``get_settings()`` or accept an explicit URL — it must
not load ``.env`` on its own.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = ROOT / ".env"
RETRIEVAL_MODES = ("hybrid_rrf", "hybrid_rrf_rerank")


def load_env(path: Path | str | None = None) -> Path:
    """Load a ``.env`` file into ``os.environ`` without overriding existing vars.

    Returns the path that was loaded (or attempted). Missing files are a no-op.
    """
    from dotenv import load_dotenv

    env_path = Path(path) if path is not None else DEFAULT_ENV_FILE
    load_dotenv(env_path, override=False)
    return env_path


class Settings(BaseSettings):
    """Typed settings from the process environment (after ``load_env`` if needed)."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str | None = Field(default=None, validation_alias="DATABASE_URL")
    # OPENAI_API_KEY is not a Settings field (MP-02). Use CredentialManager /
    # resolve_openai_api_key; opt-in env fallback is ARC_ALLOW_OPENAI_API_KEY_ENV=1.
    arc_eval_model: str | None = Field(default=None, validation_alias="ARC_EVAL_MODEL")
    arc_answer_model: str | None = Field(
        default=None, validation_alias="ARC_ANSWER_MODEL"
    )

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not value.startswith("postgresql+psycopg://"):
            raise ValueError(
                "DATABASE_URL must start with postgresql+psycopg:// "
                "(SQLAlchemy + Psycopg 3)"
            )
        return value

    @property
    def answer_model(self) -> str | None:
        return self.arc_eval_model or self.arc_answer_model


class RetrievalSettings(BaseSettings):
    """Selected research-corpus retrieval configuration.

    Defaults match the depth-30 hybrid plus reranker experiment. ``k0=10`` was
    measured and rejected. These values were chosen on
    ``datasets/research/research_eval.json``, which is a development set, not
    a held-out test. Environment variables override the defaults for a run;
    they do not by themselves create a new evaluated configuration.
    """

    model_config = SettingsConfigDict(
        env_file=None,
        extra="ignore",
        case_sensitive=False,
    )

    mode: str = Field(default="hybrid_rrf_rerank", validation_alias="ARC_RETRIEVAL_MODE")
    pre_fusion_k: int = Field(default=30, validation_alias="ARC_RETRIEVAL_PRE_FUSION_K")
    rerank_pool: int = Field(default=20, validation_alias="ARC_RETRIEVAL_RERANK_POOL")
    k0: int = Field(default=60, validation_alias="ARC_RETRIEVAL_RRF_K0")
    bm25_weight: float = Field(default=1.0, validation_alias="ARC_RETRIEVAL_BM25_WEIGHT")
    vector_weight: float = Field(default=1.0, validation_alias="ARC_RETRIEVAL_VECTOR_WEIGHT")
    expand: bool = Field(default=False, validation_alias="ARC_RETRIEVAL_EXPAND")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    final_k: int = 5

    @field_validator("mode")
    @classmethod
    def _mode(cls, value: str) -> str:
        if value not in RETRIEVAL_MODES:
            raise ValueError("ARC_RETRIEVAL_MODE must be hybrid_rrf or hybrid_rrf_rerank")
        return value

    @field_validator("pre_fusion_k", "rerank_pool", "k0", "final_k")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("retrieval cutoff must be greater than 0")
        return value

    @field_validator("bm25_weight", "vector_weight")
    @classmethod
    def _weight(cls, value: float) -> float:
        if value < 0:
            raise ValueError("fusion weights must be >= 0")
        return value


def production_retrieval_kwargs(
    settings: RetrievalSettings | None = None,
) -> dict[str, Any]:
    """Keyword arguments for ``RetrievalFacade.retrieve``."""
    cfg = settings if settings is not None else RetrievalSettings()
    return {
        "mode": cfg.mode,
        "candidate_k": cfg.rerank_pool,
        "pre_fusion_k": cfg.pre_fusion_k,
        "k0": cfg.k0,
        "bm25_weight": cfg.bm25_weight,
        "vector_weight": cfg.vector_weight,
        "expand": cfg.expand,
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings snapshot. Call ``load_env()`` first in entrypoints."""
    return Settings()


def clear_settings_cache() -> None:
    """Drop cached settings (tests / after changing env)."""
    clear = getattr(get_settings, "cache_clear", None)
    if callable(clear):
        clear()
