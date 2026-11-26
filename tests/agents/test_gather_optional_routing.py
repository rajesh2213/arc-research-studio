"""E2.2 — Optional scholarly failures must not force gather→finish."""

from __future__ import annotations

from agents.research_graph import (
    _classify_gather_outcome,
    _core_gather_failed,
    _needs_evidence_review,
    _route_after_gather,
)


def _ok(tool: str, *, found: bool = True) -> dict:
    return {
        "tool": tool,
        "ok": True,
        "result": {
            "ok": True,
            "found": found,
            "evidence": (
                [{"paper_id": "p1", "chunk_id": "c1", "text": "hit"}] if found else []
            ),
            "error": None,
        },
        "error": None,
    }


def _fail(tool: str) -> dict:
    return {"tool": tool, "ok": False, "result": None, "error": "Unknown tool"}


def test_optional_federated_failure_does_not_route_to_finish() -> None:
    evidence = [
        _ok("search_papers"),
        _ok("retrieve_evidence"),
        _ok("query_research_graph"),
        _fail("federated_scholarly_search"),
    ]
    assert _core_gather_failed(evidence) is False
    assert _route_after_gather({"evidence": evidence}) == "assess"
    outcome = _classify_gather_outcome(evidence, core_failed=False)
    assert outcome["status"] == "partial"
    assert outcome["found_evidence"] is True
    assert outcome["optional_failed_count"] == 1


def test_core_retrieve_failure_still_finishes() -> None:
    evidence = [
        _ok("search_papers"),
        _fail("retrieve_evidence"),
    ]
    assert _core_gather_failed(evidence) is True
    assert _route_after_gather({"evidence": evidence, "error": None}) == "finish"


def test_empty_evidence_list_finishes() -> None:
    assert _route_after_gather({"evidence": []}) == "finish"
    assert _route_after_gather({"evidence": None}) == "finish"


def test_optional_partial_does_not_need_evidence_review() -> None:
    evidence = [
        _ok("search_papers"),
        _ok("retrieve_evidence"),
        _ok("query_research_graph"),
        _fail("federated_scholarly_search"),
    ]
    outcome = _classify_gather_outcome(evidence, core_failed=False)
    assert outcome["status"] == "partial"
    assert outcome["core_failed"] is False
    assert _needs_evidence_review({"gather_outcome": outcome}, True) is False
    assert _route_after_gather({"evidence": evidence}) == "assess"
