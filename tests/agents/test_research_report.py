"""RP-01 report assembly from stored records. No model or network call."""

from __future__ import annotations

import json

from agents.research_report import assemble_research_report
from credentials.secret import Credential

_SECRET = "sk-test-secret-value-not-a-real-key"


def _status(**extra: object) -> dict:
    body = {"run_id": "run-1234abcd", "state": "completed", "lifecycle": "completed", "stage": "finish", "stop_reason": "no_actionable_tasks"}
    body.update(extra)
    return body


def _report(**kwargs: object) -> dict:
    args = {
        "project": "lab-project",
        "status": _status(),
        "stored": {"question": "Compare LoRA and QLoRA", "stop_reason": "no_actionable_tasks", "lifecycle": "completed"},
        "artifacts": {},
        "checkpoint": None,
        "events": [],
    }
    args.update(kwargs)
    return assemble_research_report(**args)  # type: ignore[arg-type]


def test_no_actionable_tasks_is_not_a_research_conclusion() -> None:
    report = _report()
    assert report["kind"] == "unified_research_report"
    assert report["research_outcome"]["disposition"] == "not_evaluated"
    assert report["research_outcome"]["objective_achieved"] is False
    assert report["research_outcome"]["technical_lifecycle"] == "completed"
    assert "no_actionable_tasks" in report["research_outcome"]["basis"]
    assert report["sources"] == []
    assert report["findings"]["evidence_labeled"] == []
    assert "lora_2021" not in json.dumps(report["sources"])


def test_a_missing_citation_is_not_invented_and_passage_text_is_omitted() -> None:
    passage = "We propose low-rank adaptation."
    report = _report(
        checkpoint={
            "question": "Compare LoRA and QLoRA",
            "evidence": [
                {
                    "tool": "retrieve_evidence",
                    "ok": True,
                    "result": {
                        "ok": True,
                        "found": True,
                        "evidence": [{"paper_id": "lora_2021", "chunk_id": "chunk-1", "text": passage}],
                    },
                }
            ],
            "evidence_metadata": [{"query": "lora", "round": 1}],
            "claims": [
                {
                    "claim_id": "claim-1",
                    "text": "LoRA reduces trainable parameters.",
                    "support_status": "insufficient",
                    "cited_references": ["chunk-1", "paper-missing"],
                    "supporting_references": [],
                    "contradicting_references": [],
                    "basis": "one passage",
                    "verification": "citation_only",
                }
            ],
        }
    )
    source = report["sources"][0]
    assert source["paper_id"] == "lora_2021"
    assert source["chunk_id"] == "chunk-1"
    assert source["text_included"] is False
    assert source["text_sha256"]
    assert source["read"] is False
    assert passage not in json.dumps(report["export"])
    assert report["claims"][0]["missing_references"] == ["paper-missing"]
    assert report["claims"][0]["settled"] is False


def test_permitted_redistribution_keeps_the_passage() -> None:
    report = _report(
        checkpoint={
            "evidence": [
                {
                    "tool": "retrieve_evidence",
                    "result": {
                        "found": True,
                        "evidence": [
                            {
                                "paper_id": "local-1",
                                "chunk_id": "chunk-9",
                                "text": "Permitted sentence.",
                                "source_path": "papers/note.txt",
                                "source_sha256": "abc",
                                "licence": {"name": "local", "terms": "test", "redistribution": "permitted"},
                            }
                        ],
                    },
                }
            ],
            "evidence_metadata": [{}],
        }
    )
    source = report["sources"][0]
    assert source["text_included"] is True
    assert source["text"] == "Permitted sentence."
    assert source["source_path"] == "papers/note.txt"
    assert source["source_sha256"] == "abc"
    assert "http://" not in json.dumps(source)


def test_local_corpus_provenance_stays_and_restricted_text_is_omitted() -> None:
    passage = "Private corpus sentence that must stay out of the export."
    report = _report(
        checkpoint={
            "evidence": [
                {
                    "tool": "retrieve_evidence",
                    "result": {
                        "found": True,
                        "evidence": [
                            {
                                "paper_id": "local-doc",
                                "document_id": "doc-1",
                                "chunk_id": "chunk-local",
                                "text": passage,
                                "text_sha256": "stored-text-hash",
                                "source_path": "corpus/note.md",
                                "source_sha256": "stored-source-hash",
                                "page_start": 2,
                                "page_end": 3,
                                "section": "Methods",
                                "licence": {"name": "restricted", "terms": "no redistribution", "redistribution": "forbidden"},
                            }
                        ],
                    },
                }
            ],
            "evidence_metadata": [{}],
        }
    )
    source = report["sources"][0]
    assert source["source_path"] == "corpus/note.md"
    assert source["source_sha256"] == "stored-source-hash"
    assert source["text_sha256"] == "stored-text-hash"
    assert source["page_start"] == 2
    assert source["section"] == "Methods"
    assert source["text_included"] is False
    assert source["read"] is False
    assert passage not in json.dumps(report)
    assert "http" not in json.dumps(source)


def test_a_persisted_hypothesis_row_keeps_the_statement_inside_its_payload() -> None:
    report = _report(
        artifacts={
            "hypotheses": [
                {
                    "hypothesis_id": "hypothesis-001",
                    "established": True,
                    "payload": {
                        "kind": "proposed",
                        "established": False,
                        "record": {
                            "hypothesis": "A shared budget comparison would change the measured adaptation cost.",
                            "motivation": "The retrieved description omits the comparison.",
                            "evidence_references": ["lora_2021_chunk_001"],
                        },
                    },
                }
            ]
        }
    )
    hypothesis = report["hypotheses"][0]
    assert hypothesis["statement"] == "A shared budget comparison would change the measured adaptation cost."
    assert hypothesis["finding"] is False
    assert hypothesis["disposition"] == "hypothesis"
    assert "established" not in json.dumps(hypothesis)


def test_a_hypothesis_stays_a_hypothesis_and_a_disagreement_is_kept() -> None:
    report = _report(
        artifacts={
            "hypotheses": [
                {
                    "hypothesis_id": "hypothesis-001",
                    "kind": "proposed",
                    "established": True,
                    "record": {
                        "hypothesis": "QLoRA matches LoRA quality.",
                        "motivation": "Memory.",
                        "proposed_method": "Compare ranks.",
                        "predictions": ["Similar accuracy."],
                        "failure_conditions": ["Large quality drop."],
                        "evidence_references": ["lora_2021"],
                    },
                }
            ]
        },
        checkpoint={
            "critique": {
                "weaknesses": [{"issue": "No shared benchmark.", "severity": "potential"}],
                "counterexamples": [{"scenario": "A 4-bit outlier.", "why_it_challenges_hypothesis": "Quality can drop."}],
                "missing_baselines": [],
                "proposed_tests": [{"test": "Same task suite.", "what_it_decides": "quality", "metric": "accuracy"}],
            },
            "claims": [
                {
                    "claim_id": "claim-2",
                    "text": "Sources disagree on memory cost.",
                    "support_status": "contested",
                    "cited_references": [],
                    "supporting_references": ["a"],
                    "contradicting_references": ["b"],
                    "basis": "two passages",
                    "verification": "negation_polarity",
                }
            ],
        },
    )
    hypothesis = report["hypotheses"][0]
    assert hypothesis["disposition"] == "hypothesis"
    assert hypothesis["finding"] is False
    assert hypothesis["critique"]["counterexamples"][0]["scenario"] == "A 4-bit outlier."
    assert report["claims"][0]["contradicting_references"] == ["b"]
    assert "claim-2" in report["export"]["markdown"]
    assert "Contradicting: b" in report["export"]["markdown"]
    assert report["validation"]["proposed_tests"][0]["status"] == "planned"
    assert report["validation"]["evaluations"] == []
    assert "not a pass" in report["validation"]["note"]


def test_failed_limited_and_cancelled_runs_stay_unsettled() -> None:
    failed = _report(status=_status(lifecycle="failed", state="failed", stop_reason="run_failed"), stored={"question": "Q", "lifecycle": "failed", "stop_reason": "run_failed"})
    limited = _report(status=_status(lifecycle="limited", state="limited", stop_reason="budget_exhausted"), stored={"question": "Q", "lifecycle": "limited", "stop_reason": "budget_exhausted"})
    cancelled = _report(status=_status(lifecycle="limited", state="cancelled", stop_reason="cancelled"), stored={"question": "Q", "lifecycle": "limited", "stop_reason": "cancelled"})
    assert failed["research_outcome"]["disposition"] == "not_achieved"
    assert limited["research_outcome"]["disposition"] == "not_evaluated"
    assert "budget" in limited["research_outcome"]["basis"]
    assert cancelled["research_outcome"]["disposition"] == "not_evaluated"
    assert "cancelled" in cancelled["research_outcome"]["basis"]
    assert all(item["research_outcome"]["objective_achieved"] is False for item in (failed, limited, cancelled))


def test_a_live_credential_value_is_removed_from_the_report() -> None:
    held = Credential(_SECRET)
    report = _report(
        artifacts={"hypotheses": [{"hypothesis_id": "hypothesis-001", "record": {"hypothesis": f"Uses {_SECRET}"}}]}
    )
    assert _SECRET not in json.dumps(report)
    assert held.reveal()


def test_report_fingerprint_is_stable_for_the_same_records() -> None:
    first = _report()
    second = _report()
    assert first["report_id"] == "report-run-1234abcd"
    assert first["report_fingerprint"] == second["report_fingerprint"]
    assert "established" not in first["export"]["markdown"]
    assert "validated" not in first["export"]["markdown"]
