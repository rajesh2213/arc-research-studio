"""PostgreSQL engine/session helpers.

Reads ``DATABASE_URL`` from the process environment / settings. Call
``config.load_env()`` at the process entrypoint before using these helpers
when developing with a local ``.env`` file.
"""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker


def create_database_engine(url: str | None = None) -> Engine:
    database_url = url
    if database_url is None:
        from config.settings import get_settings

        database_url = get_settings().database_url

    if not database_url:
        raise ValueError(
            "DATABASE_URL is not set. Export it in the environment, or call "
            "config.load_env() at process startup when using a local .env file."
        )

    if not database_url.startswith("postgresql+psycopg://"):
        raise ValueError(
            "DATABASE_URL must start with postgresql+psycopg:// "
            "(SQLAlchemy + Psycopg 3)"
        )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
    )


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=engine,
        class_=Session,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )


def get_session(factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    with factory() as session:
        yield session
