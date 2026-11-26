"""Pytest fixtures for knowledge-graph tests."""

from __future__ import annotations

from typing import Any

import pytest

from tests.knowledge_graph.helpers import CHUNK_A, CHUNK_B


@pytest.fixture
def sample_chunks() -> list[dict[str, Any]]:
    return [CHUNK_A, CHUNK_B]
