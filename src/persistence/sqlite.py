"""Isolated SQLite session factory for research-run tests.

This helper refuses a PostgreSQL URL. It does not read environment variables.
"""

from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from persistence.errors import PersistenceUnavailable
from persistence.models import ResearchPersistenceBase


def isolated_sqlite_factory(url: str) -> tuple[sessionmaker[Session], str]:
    """Create tables on one SQLite database and return its session factory.

    A file URL can be reopened by another factory. An in-memory URL cannot.
    """
    if url.startswith("postgresql"):
        raise PersistenceUnavailable("PostgreSQL is not opened by the isolated research-run helper")
    if not url.startswith("sqlite"):
        raise PersistenceUnavailable("The isolated research-run helper accepts a SQLite URL")
    memory = url in {"sqlite://", "sqlite:///:memory:"}
    if memory:
        engine = create_engine(
            "sqlite://",
            future=True,
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
        label = "sqlite-memory"
    else:
        engine = create_engine(url, future=True)
        label = "sqlite-file"

    @event.listens_for(engine, "connect")
    def _foreign_keys(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    ResearchPersistenceBase.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, class_=Session, expire_on_commit=False, autoflush=False, autocommit=False)
    return factory, label
