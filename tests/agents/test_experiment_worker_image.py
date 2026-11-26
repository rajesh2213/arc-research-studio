"""Offline checks for the worker image definition. These tests do not build or run it."""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_DOCKERFILE = _ROOT / "docker" / "experiment-worker" / "Dockerfile"
_REQUIREMENTS = _ROOT / "docker" / "experiment-worker" / "requirements.txt"
_BASE_DIGEST = "sha256:eb769d88622468aea09986df8172151981bf6622b5eec58dc38301e20673ff84"
_PINS = {
    "annotated-types": "0.8.0",
    "numpy": "1.26.4",
    "pydantic": "2.14.0",
    "pydantic-core": "2.50.0",
    "rank-bm25": "0.2.2",
    "typing-extensions": "4.16.0",
    "typing-inspection": "0.4.4",
}
_FORBIDDEN = ("torch", "sentence-transformers", "transformers", "openai")


def test_base_image_is_pinned_and_install_is_offline() -> None:
    text = _DOCKERFILE.read_text(encoding="utf-8")
    from_lines = [line.strip() for line in text.splitlines() if line.startswith("FROM ")]

    assert from_lines == [
        "FROM python:3.11.17-slim-bookworm@" + _BASE_DIGEST
    ]
    assert "--no-index" in text
    assert "--find-links=/tmp/wheelhouse" in text
    assert "USER 10001:10001" in text
    assert "pip install --no-cache-dir --no-index" in text
    assert (_ROOT / "docker" / "experiment-worker" / "wheelhouse").is_dir()
    instructions = "\n".join(line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    for name in _FORBIDDEN:
        assert name not in instructions


def test_worker_dependencies_are_exact_and_minimal() -> None:
    pins = {}
    for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        name, version = body.split("==")
        pins[name] = version

    assert pins == _PINS
    for name in _FORBIDDEN:
        assert name not in pins


def test_mounted_packages_contain_the_worker_entry_point() -> None:
    from agents.experiment_container import SOURCE_DEST, _PACKAGES

    source = _ROOT / "src"
    for package in _PACKAGES:
        assert (source / package).is_dir()
    worker = source / "agents" / "experiment_worker.py"
    module = ast.parse(worker.read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(module)
        if isinstance(node, ast.ImportFrom) and node.module
    }

    assert (source / "agents" / "__init__.py").exists() is False
    assert "agents.experiment_worker" not in imported
    assert "agents.corpus_identity" in imported
    assert "agents.experiment_registry" in imported
    assert "agents.research_schemas" in imported
    assert "evaluation.retrieval_metrics" in imported
    assert "retrieval.facade" in imported
    assert SOURCE_DEST == "/opt/arc/src"
    for name in ("sentence_transformers", "torch", "openai"):
        assert name not in imported


def test_package_import_side_effects_do_not_require_model_libraries() -> None:
    for relative in (
        "src/evaluation/__init__.py",
        "src/retrieval/__init__.py",
        "src/embeddings/__init__.py",
        "src/agents/experiment_worker.py",
    ):
        module = ast.parse((_ROOT / relative).read_text(encoding="utf-8"))
        imported = []
        for node in module.body:
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for name in _FORBIDDEN:
            assert all(name not in item for item in imported)
