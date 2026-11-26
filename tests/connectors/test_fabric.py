""" — OpenAlex, Crossref, dedupe, federated plan, grant denial."""

from __future__ import annotations

from dataclasses import dataclass

from agents.prior_art import build_prior_art_inventory, verify_gap_limitation
from connectors.dedupe import dedupe_hits, normalize_doi
from connectors.fabric import ConnectorFabric
from connectors.query_planner import diversify_connector_plan
from connectors.rate_limit import MinIntervalLimiter


@dataclass
class _Decision:
    allowed: bool
    reason: str = "granted"


class _Auth:
    def __init__(self, allowed: set[str] | bool = True) -> None:
        if isinstance(allowed, bool):
            self.allowed_sources = {"arxiv", "openalex", "crossref"} if allowed else set()
        else:
            self.allowed_sources = set(allowed)
        self.calls: list[tuple[str, str]] = []

    def check_literature_source(self, source: str, action: str) -> _Decision:
        self.calls.append((source, action))
        return _Decision(source in self.allowed_sources)


def _fabric(auth: _Auth | None = None) -> ConnectorFabric:
    return ConnectorFabric(authorizer=auth or _Auth(True), limiter=MinIntervalLimiter(0.0))


def test_normalize_doi() -> None:
    assert normalize_doi("https://doi.org/10.48550/arXiv.2106.09685") == "10.48550/arxiv.2106.09685"
    assert normalize_doi("not-a-doi") is None


def test_dedupe_by_doi_and_arxiv() -> None:
    hits = [
        {"title": "LoRA", "doi": "10.48550/arXiv.2106.09685", "connector_id": "openalex"},
        {"title": "LoRA copy", "doi": "https://doi.org/10.48550/arXiv.2106.09685", "connector_id": "crossref"},
        {"title": "Other", "arxiv_id": "2305.14314v1", "connector_id": "arxiv"},
        {"title": "Other again", "arxiv_id": "2305.14314", "connector_id": "openalex"},
    ]
    unique, stats = dedupe_hits(hits)
    assert len(unique) == 2
    assert stats["duplicates_dropped"] == 2


def test_query_plan_diversifies_connectors() -> None:
    plan = diversify_connector_plan("LoRA", enabled_connectors=["arxiv", "openalex", "crossref"])
    connectors = [item["connector_id"] for item in plan["assignments"]]
    assert connectors == ["arxiv", "openalex", "crossref"]
    doi_plan = diversify_connector_plan("10.48550/arXiv.2106.09685", enabled_connectors=["crossref"])
    assert doi_plan["assignments"][0]["action"] == "resolve_doi"


def test_openalex_and_crossref_fixtures() -> None:
    fabric = _fabric()
    oa = fabric.search_openalex("LoRA", limit=3)
    assert oa["status"] == "ok"
    assert oa["network_used"] is False
    assert any(item.get("doi") for item in oa["results"])
    assert oa["evidence_span_ids"]

    cr = fabric.resolve_doi("10.48550/arXiv.2106.09685")
    assert cr["status"] == "ok"
    assert cr["results"][0]["doi"] == "10.48550/arxiv.2106.09685"


def test_federated_search_dedupes_across_connectors() -> None:
    fabric = _fabric()
    result = fabric.federated_search("LoRA", limit_per_connector=3)
    assert result["status"] == "ok"
    assert result["found"] is True
    assert result["dedupe"]["unique_count"] >= 1
    assert result["dedupe"]["duplicates_dropped"] >= 1
    assert set(result["enabled_connectors"]) >= {"arxiv", "openalex", "crossref"}
    assert result["evidence_store"]["counts"]["spans"] >= 1
    assert result["coverage_notes"]


def test_grant_denial_per_connector() -> None:
    fabric = _fabric(_Auth({"arxiv"}))
    denied = fabric.search_openalex("LoRA")
    assert denied["status"] == "refused"
    assert denied["code"] == "no_grant"
    assert denied["network_used"] is False
    federated = fabric.federated_search("LoRA")
    assert federated["enabled_connectors"] == ["arxiv"]
    assert "openalex" not in (federated.get("per_connector") or {})


def test_gap_limitation_check_and_prior_art_coverage() -> None:
    fabric = _fabric()
    federated = fabric.federated_search("LoRA adapters memory", limit_per_connector=2)
    check = verify_gap_limitation(
        claimed_limitation="LoRA freezes pre-trained weights and reduces memory usage",
        related_works=list(federated.get("results") or []),
    )
    assert check["independently_validated"] is False
    assert check["status"] in {
        "limitation_language_found_in_related_work",
        "not_found_in_retrieved_related_work",
    }
    inventory = build_prior_art_inventory(
        question="LoRA adapters",
        federated_result=federated,
        gap={"claimed_limitation": "memory usage for quantized finetuning"},
        evidence=[],
        queries_run=["LoRA adapters"],
    )
    assert inventory["gap_limitation_check"] is not None
    assert inventory["evidence_store_summary"]
    assert inventory["coverage"]["notes"]
    assert inventory["novelty_claim"] is False
