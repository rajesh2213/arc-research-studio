"""WF-06: every outcome class is reachable only with its required evidence."""

from __future__ import annotations

from agents.outcome_classification import OUTCOME_CLASSES, classify_research_outcome


def _base(**extra: object) -> dict:
    body = classify_research_outcome(**extra)  # type: ignore[arg-type]
    assert body["discovery_claim"] is False
    assert body["assessment"] == "scripted"
    assert body["objective_achieved"] is False
    return body


def test_every_outcome_class_is_reachable_with_required_evidence() -> None:
    cases = {
        "established_knowledge": dict(
            requested="established_knowledge",
            evidence=[{"id": "e1"}],
            checks=[{"status": "passed"}],
            supporting=[{"id": "s1"}],
            prior_art={"searched_sources": ["corpus-a"], "known": ["match"]},
        ),
        "rediscovery": dict(
            requested="rediscovery",
            evidence=[{"id": "e1"}],
            checks=[{"status": "passed"}],
            supporting=[{"id": "s1"}],
            prior_art={"searched_sources": ["corpus-a"], "known": ["known-paper"]},
        ),
        "potential_improvement": dict(
            requested="potential_improvement",
            evidence=[{"id": "e1"}],
            checks=[{"status": "passed", "improves_baseline": True}],
            supporting=[{"id": "s1"}],
            prior_art={"searched_sources": ["corpus-a"], "baseline_comparison": True},
        ),
        "potentially_novel": dict(
            requested="potentially_novel",
            evidence=[{"id": "e1"}],
            checks=[{"status": "passed"}],
            supporting=[{"id": "s1"}],
            prior_art={"searched_sources": ["corpus-a"], "known": []},
        ),
        "unsupported": dict(
            requested="unsupported",
            evidence=[],
            checks=[{"status": "failed"}],
            supporting=[],
            prior_art={"searched_sources": ["corpus-a"]},
        ),
        "contradiction": dict(
            requested="contradiction",
            evidence=[{"id": "e1"}],
            checks=[{"status": "passed"}, {"status": "failed"}],
            supporting=[{"id": "s1"}],
            contradicting=[{"id": "c1"}],
            prior_art={"searched_sources": ["corpus-a"]},
        ),
        "inconclusive": dict(
            requested="inconclusive",
            evidence=[],
            checks=[],
            supporting=[],
            prior_art={},
        ),
        "blocked": dict(stop_reason="budget_exhausted"),
        "capability_unavailable": dict(capability_gap={"activity": "method_development", "domain": "biology"}),
    }
    assert set(cases) == set(OUTCOME_CLASSES)
    for outcome, kwargs in cases.items():
        record = _base(**kwargs)
        assert record["outcome"] == outcome, (outcome, record)
        assert record["required_evidence_met"] is True or outcome in {"blocked", "inconclusive"}


def test_novelty_without_prior_art_search_is_downgraded() -> None:
    record = _base(
        requested="potentially_novel",
        evidence=[{"id": "e1"}],
        checks=[{"status": "passed"}],
        supporting=[{"id": "s1"}],
        prior_art={"searched_sources": [], "known": []},
    )
    assert record["outcome"] == "inconclusive"
    assert "prior_art_search_record" in record["missing_evidence"]
    assert record["rejected_class"] == "potentially_novel"


def test_potentially_novel_is_labelled_not_independently_assessed() -> None:
    record = _base(
        requested="potentially_novel",
        evidence=[{"id": "e1"}],
        checks=[{"status": "passed"}],
        supporting=[{"id": "s1"}],
        prior_art={"searched_sources": ["local-corpus"], "known": []},
    )
    assert record["outcome"] == "potentially_novel"
    assert "not independently assessed" in record["independent_assessment"]


def test_contradictions_are_preserved() -> None:
    record = _base(
        evidence=[{"id": "e1"}],
        checks=[{"status": "passed"}, {"status": "failed"}],
        supporting=[{"id": "s1"}],
        contradicting=[{"id": "c1"}],
        prior_art={"searched_sources": ["corpus"]},
    )
    assert record["outcome"] == "contradiction"
    assert record["contradicting_evidence"]
