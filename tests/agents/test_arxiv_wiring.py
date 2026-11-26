""" — scholarly_search arXiv path + prior_art source extraction."""

from __future__ import annotations

from dataclasses import dataclass

from agents.prior_art import build_prior_art_inventory, literature_capability_ids
from agents.scholarly_search import search_scholarly
from connectors.fabric import ConnectorFabric
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport
from pathlib import Path


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "connectors" / "arxiv"


@dataclass
class _Decision:
    allowed: bool
    reason: str = "granted"


class _Auth:
    def __init__(self, allowed: bool = True) -> None:
        self.allowed = allowed
        self.calls: list[tuple[str, str]] = []

    def check_literature_source(self, source: str, action: str) -> _Decision:
        self.calls.append((source, action))
        return _Decision(self.allowed, "granted" if self.allowed else "no_grant")


def test_search_scholarly_arxiv_uses_fabric_fixtures() -> None:
    fabric = ConnectorFabric(
        authorizer=_Auth(True),
        fixture_dir=FIXTURE_DIR,
        limiter=MinIntervalLimiter(0.0),
    )
    result = search_scholarly(
        query="LoRA",
        authorizer=_Auth(True),
        source="arxiv",
        fabric=fabric,
    )
    assert result["source"] == "arxiv"
    assert result["status"] == "ok"
    assert result["network_used"] is False
    assert result["results"]
    assert result["evidence_span_ids"]


def test_search_scholarly_allow_network_still_refuses_without_probe() -> None:
    result = search_scholarly(query="q", authorizer=_Auth(True), allow_network=True)
    assert result["status"] == "refused"
    assert result["code"] == "live_network_disabled_in_connector"


def test_prior_art_lists_arxiv_hits_and_capabilities() -> None:
    caps = literature_capability_ids()
    assert "search_arxiv" in caps
    inventory = build_prior_art_inventory(
        question="LoRA adapters",
        evidence=[
            {
                "tool": "search_arxiv",
                "ok": True,
                "result": {
                    "ok": True,
                    "found": True,
                    "connector_id": "arxiv",
                    "source": "arxiv",
                    "papers": [{"id": "arxiv:2106.09685", "arxiv_id": "2106.09685", "title": "LoRA"}],
                    "results": [{"arxiv_id": "2106.09685", "title": "LoRA"}],
                },
            }
        ],
        queries_run=["LoRA adapters"],
        synthesis={"agreements": ["LoRA exists"], "limitations": [], "contradictions": [], "methods": []},
        claims=[],
    )
    assert "arxiv" in inventory["searched_sources"] or any(
        "2106.09685" in str(item) for item in inventory["searched_sources"]
    )
    assert inventory["novelty_claim"] is False
    assert "search_arxiv" in inventory["enabled_literature_capabilities"]
