"""WF-02 prior-art stage: query plan, searched sources, known/uncertain, absence wording."""

from __future__ import annotations

from agents.prior_art import build_prior_art_inventory, build_query_plan
from agents.research_report import assemble_research_report
from agents.outcome_classification import classify_research_outcome


def test_query_plan_lists_enabled_literature_capabilities() -> None:
    plan = build_query_plan(
        question="Compare LoRA and QLoRA",
        plan={"search_queries": ["LoRA adapters"]},
        ari_plan={"search_queries": ["low-rank adaptation"], "subquestions": [{"text": "QLoRA memory"}]},
        enabled_capabilities=["retrieve_evidence", "search_papers"],
    )
    assert plan["enabled_literature_capabilities"] == ["retrieve_evidence", "search_papers"]
    assert "Compare LoRA and QLoRA" in plan["queries"]
    assert "LoRA adapters" in plan["queries"]
    assert "low-rank adaptation" in plan["queries"]


def test_inventory_records_known_uncertain_and_searched_sources() -> None:
    inventory = build_prior_art_inventory(
        question="Compare LoRA and QLoRA",
        plan={"search_queries": ["LoRA"]},
        evidence=[
            {
                "ok": True,
                "result": {
                    "evidence": [
                        {"paper_id": "lora_2021", "chunk_id": "lora_2021_chunk_001", "text": "We propose LoRA."}
                    ]
                },
            }
        ],
        queries_run=["LoRA"],
        synthesis={
            "agreements": ["LoRA freezes base weights and injects low-rank updates."],
            "limitations": ["QLoRA memory trade-offs are incompletely covered."],
            "contradictions": [],
            "methods": ["low-rank adapters"],
        },
        claims=[
            {
                "claim_id": "c1",
                "text": "LoRA reduces trainable parameters.",
                "support_status": "supported",
                "supporting_references": ["lora_2021"],
            },
            {
                "claim_id": "c2",
                "text": "QLoRA always dominates LoRA.",
                "support_status": "insufficient",
                "cited_references": [],
            },
        ],
    )
    assert inventory["kind"] == "prior_art_inventory"
    assert "lora_2021" in inventory["searched_sources"]
    assert inventory["known"]
    assert inventory["uncertain"]
    assert inventory["novelty_claim"] is False
    assert inventory["independently_assessed"] is False
    assert inventory["absences"] == []


def test_absence_is_reported_relative_to_named_sources() -> None:
    inventory = build_prior_art_inventory(
        question="Unfamiliar niche claim",
        plan={"search_queries": ["unfamiliar niche claim"]},
        evidence=[{"ok": True, "result": {"evidence": []}}],
        queries_run=["unfamiliar niche claim"],
        synthesis={"agreements": [], "limitations": [], "contradictions": [], "methods": []},
        claims=[],
    )
    assert inventory["searched_sources"] == []
    assert inventory["absences"]
    meaning = inventory["absences"][0]["meaning"]
    assert "named enabled literature" in meaning.lower() or "enabled literature" in meaning.lower()
    assert "not evidence that no prior art exists" in meaning.lower()


def test_report_surfaces_prior_art_and_feeds_outcome_classification() -> None:
    prior = build_prior_art_inventory(
        question="Compare LoRA and QLoRA",
        evidence=[
            {"ok": True, "result": {"evidence": [{"paper_id": "lora_2021", "chunk_id": "c1"}]}}
        ],
        queries_run=["LoRA"],
        synthesis={"agreements": ["LoRA exists in literature."], "limitations": [], "contradictions": [], "methods": []},
        claims=[{"claim_id": "c1", "text": "LoRA exists", "support_status": "supported", "supporting_references": ["lora_2021"]}],
    )
    report = assemble_research_report(
        project="demo",
        status={"run_id": "run-prior-art", "lifecycle": "completed", "state": "idle"},
        stored={"run_id": "run-prior-art", "question": "Compare LoRA and QLoRA", "lifecycle": "completed"},
        artifacts={"prior_art": prior},
        checkpoint={
            "question": "Compare LoRA and QLoRA",
            "queries_run": ["LoRA"],
            "prior_art": prior,
            "decision_evidence": {
                "sources": [{"paper_id": "lora_2021", "chunk_id": "c1", "source_id": "lora_2021"}],
                "claims": [],
            },
        },
        events=[],
    )
    assert report["prior_art"]["kind"] == "prior_art_inventory"
    assert "lora_2021" in (report["prior_art"].get("searched_sources") or [])
    assert report["prior_art"]["known"]
    markdown = report["export"]["markdown"]
    assert "## Prior art" in markdown
    assert "Sources searched" in markdown or "lora_2021" in markdown
    assert "not independently assessed" in markdown.lower() or "Novelty is not independently assessed" in markdown

    gated = classify_research_outcome(
        evidence=[{"source_id": "lora_2021"}],
        checks=[{"status": "passed"}],
        prior_art=report["prior_art"],
        supporting=[{"id": "s1"}],
        requested="potentially_novel",
        scripted=True,
    )
    assert gated["outcome"] == "potentially_novel"
    assert "not independently assessed" in gated["reason"].lower() or gated["assessment"] == "scripted"
