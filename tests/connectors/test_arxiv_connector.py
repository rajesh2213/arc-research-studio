""" — arXiv connector fabric, grants, fixtures, absence semantics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from connectors.arxiv import ArxivConnector, normalize_arxiv_id
from connectors.fabric import ConnectorFabric, live_network_gate
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport, live_probe_enabled
from tools.executor import ToolDependencies, ToolExecutor


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "connectors" / "arxiv"


@dataclass
class _Decision:
    allowed: bool
    reason: str = "granted"


class _Auth:
    def __init__(self, allowed: bool = True, sources: set[str] | None = None) -> None:
        self.allowed = allowed
        self.sources = sources or {"arxiv"}
        self.calls: list[tuple[str, str]] = []

    def check_literature_source(self, source: str, action: str) -> _Decision:
        self.calls.append((source, action))
        ok = self.allowed and source in self.sources
        return _Decision(ok, "granted" if ok else "no_grant")


def _fabric(auth: _Auth | None = None, **kwargs: object) -> ConnectorFabric:
    return ConnectorFabric(
        authorizer=auth if auth is not None else _Auth(True),
        fixture_dir=FIXTURE_DIR,
        limiter=MinIntervalLimiter(0.0),
        **kwargs,  # type: ignore[arg-type]
    )


def test_normalize_arxiv_id() -> None:
    assert normalize_arxiv_id("2106.09685") == "2106.09685"
    assert normalize_arxiv_id("arxiv:2106.09685v2") == "2106.09685v2"
    assert normalize_arxiv_id("not an id") is None


def test_refuses_without_grant() -> None:
    result = _fabric(_Auth(False)).search_arxiv("LoRA")
    assert result["status"] == "refused"
    assert result["code"] == "no_grant"
    assert result["network_used"] is False
    assert result["results"] == []
    assert "not evidence" in (result.get("absence_meaning") or "").lower()


def test_fixture_search_emits_spans_and_citations() -> None:
    fabric = _fabric()
    result = fabric.search_arxiv("LoRA low-rank adaptation", limit=3)
    assert result["status"] == "ok"
    assert result["found"] is True
    assert result["network_used"] is False
    assert result["cached"] is True
    ids = [item.get("arxiv_id") for item in result["results"]]
    assert "2106.09685v2" in ids or "2106.09685" in ids
    assert result["evidence_span_ids"]
    assert result["evidence_store"]["counts"]["spans"] >= 1
    assert any(p.get("arxiv_id") for p in result["papers"])


def test_empty_result_is_not_global_absence() -> None:
    transport = RecordedHttpTransport(
        fixtures={
            "empty": {
                "match_contains": "export.arxiv.org/api/query",
                "status": 200,
                "body": b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>',
            }
        },
        live_allowed=False,
    )
    fabric = ConnectorFabric(
        authorizer=_Auth(True),
        transport=transport,
        fixture_dir=None,
        limiter=MinIntervalLimiter(0.0),
    )
    result = fabric.search_arxiv("zzznomatchxyz", limit=2)
    assert result["status"] == "empty"
    assert result["found"] is False
    assert result["absence_meaning"]
    assert "not proof" in result["absence_meaning"].lower() or "not evidence" in result["absence_meaning"].lower()


def test_live_gate_default_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARC_ARXIV_LIVE", raising=False)
    assert live_probe_enabled() is False
    ok, reason = live_network_gate(allow_network=True, live_scholarly_connectors_enabled=False)
    assert ok is False
    assert reason == "live_network_disabled_in_connector"


def test_live_probe_env_enables_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARC_ARXIV_LIVE", "1")
    ok, reason = live_network_gate(allow_network=False, live_scholarly_connectors_enabled=False)
    assert ok is True
    assert reason == "live_probe_env"


def test_tool_executor_search_arxiv_with_grant() -> None:
    fabric = _fabric()
    executor = ToolExecutor(
        dependencies=ToolDependencies(
            literature_authorizer=_Auth(True),
            connector_fabric=fabric,
        )
    )
    envelope = executor.execute("search_arxiv", {"query": "LoRA", "limit": 2})
    assert envelope["ok"] is True
    assert envelope["result"]["found"] is True
    assert envelope["result"]["evidence_span_ids"]


def test_arxiv_connector_parse_atom() -> None:
    xml = (FIXTURE_DIR / "search_lora.xml.json").read_text(encoding="utf-8")
                                                   
    transport = RecordedHttpTransport(fixture_dir=FIXTURE_DIR, live_allowed=False)
    connector = ArxivConnector(transport=transport, limiter=MinIntervalLimiter(0.0))
    result = connector.search("LoRA", limit=2)
    assert result["status"] == "ok"
    assert len(result["results"]) >= 1
    assert result["results"][0]["title"]
