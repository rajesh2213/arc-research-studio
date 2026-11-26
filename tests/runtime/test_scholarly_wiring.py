"""Scholarly fabric is wired into composed runs; grants stay fail-closed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.workspace import init_workspace, validate_config
from connectors.fabric import ConnectorFabric
from runtime import compose_runtime
from runtime.scholarly import with_scholarly_dependencies
from tools.executor import ToolDependencies


def _config(*, sources: list[str] | None = None) -> Any:
    literature_sources = list(sources or [])
    source_actions = {name: ["search", "fetch_metadata"] for name in literature_sources}
    return validate_config(
        {
            "schema_version": 1,
            "providers": {"lab": {"kind": "scripted", "locality": "local"}},
            "routing": {
                "default": {
                    "provider": "lab",
                    "model": "local-7b",
                    "context_length": 8192,
                    "max_output_tokens": 256,
                }
            },
            "permissions": {
                "providers": ["lab"],
                "capability_classes": ["literature"],
                "literature_sources": literature_sources,
                "source_actions": source_actions,
            },
            "budgets": {
                "max_spend_usd": 0,
                "max_model_calls": 4,
                "max_input_tokens": 10_000,
                "max_output_tokens": 2_000,
                "max_capability_calls": 20,
                "max_retries": 0,
                "wall_clock_seconds": 60,
            },
            "capabilities": {"enabled": ["literature_review"]},
            "corpus": {"catalog": "corpus/catalog.json"} if not literature_sources else {},
        }
    )


def test_with_scholarly_dependencies_injects_authorizer_and_fabric() -> None:
    class _Auth:
        def check_literature_source(self, source: str, action: str) -> Any:
            return type("D", (), {"allowed": False, "reason": "no_grant"})()

    deps = with_scholarly_dependencies(ToolDependencies(), authorizer=_Auth())
    assert deps.literature_authorizer is not None
    assert isinstance(deps.connector_fabric, ConnectorFabric)


def test_compose_wires_fabric_and_defaults_registry(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config(sources=["arxiv"]))
    runtime = compose_runtime(
        workspace,
        scripts={("lab", "local-7b"): []},
        evidence_judgement=False,
    )
    prepared = runtime.prepare_run(run_id="run-scholarly01")
    assert prepared.executor is not None
    deps = prepared.executor.dependencies
    assert deps.literature_authorizer is not None
    assert isinstance(deps.connector_fabric, ConnectorFabric)
    assert "federated_scholarly_search" in prepared.executor.registry


def test_federated_search_refuses_without_grants(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config(sources=[]))
    runtime = compose_runtime(
        workspace,
        scripts={("lab", "local-7b"): []},
        evidence_judgement=False,
    )
    prepared = runtime.prepare_run(run_id="run-nogrant01")
    assert prepared.executor is not None
    envelope = prepared.executor.execute(
        "federated_scholarly_search",
        {"query": "LoRA", "limit": 3},
    )
    assert envelope["ok"] is True
    result = envelope["result"]
    assert result["enabled_connectors"] == []
    assert result["network_used"] is False
    assert result["found"] is False


def test_federated_search_uses_fixtures_when_granted(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config(sources=["arxiv", "openalex", "crossref"]))
    runtime = compose_runtime(
        workspace,
        scripts={("lab", "local-7b"): []},
        evidence_judgement=False,
    )
    prepared = runtime.prepare_run(run_id="run-granted01")
    assert prepared.executor is not None
    envelope = prepared.executor.execute(
        "federated_scholarly_search",
        {"query": "LoRA", "limit": 3},
    )
    assert envelope["ok"] is True
    result = envelope["result"]
    assert set(result["enabled_connectors"]) >= {"arxiv"}
    assert result["network_used"] is False
    assert result["found"] is True
    assert result["papers"]
