"""Scripted end-to-end checks for the research graph.

These cases use the scripted model provider and a fake retriever. They measure workflow
control flow, schema validation, citation membership, and abstention.
They do not measure corpus retrieval or live-model answer quality.
Lexical overlap inside the graph is not treated as factual correctness.
"""

from __future__ import annotations

from typing import Any

from agents.research_graph import build_research_graph
from agents.research_task_planner import partial_task_plan
from agents.research_schemas import (
    CritiqueWeakness,
    GapEvidence,
    Hypothesis,
    HypothesisVariables,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    SynthesisResult,
)
from providers.scripted import ScriptedModelProvider
from tools.executor import ToolDependencies, ToolExecutor

_MEASUREMENT = "deterministic_workflow_control"


class _Hits:
    def __init__(self, hits: list[dict[str, Any]] | None = None, *, error: Exception | None = None) -> None:
        self._hits = [] if hits is None else hits
        self._error = error

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[dict[str, Any]]:
        del query, top_k, kwargs
        if self._error is not None:
            raise self._error
        return self._hits


class _Graph:
    def get_entity(self, entity_id: str) -> dict[str, Any]:
        return {"id": entity_id, "type": "Method", "canonical_name": entity_id, "attributes": {}}

    def find_entities(self, name: str, entity_type: str | None = None) -> list[dict[str, Any]]:
        del name, entity_type
        return []

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        del entity_id
        return []

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        del entity_id
        return []


def _tail(reference: str) -> list[Any]:
    """One inferred gap, one proposed hypothesis, and one critique.

    The hypothesis cites only ``reference``. Nothing in this tail is executed.
    """
    return [
        ResearchGap(
            gap="The supplied chunks do not compare the methods on one shared budget.",
            evidence=[
                GapEvidence(
                    paper_id=reference,
                    finding="The supplied text names a method.",
                    how_it_supports_gap="It does not report the missing comparison.",
                )
            ],
            why_unsolved="The supplied chunks do not contain that comparison.",
        ),
        Hypothesis(
            hypothesis="A shared budget comparison would change the measured adaptation cost.",
            motivation="The supplied text names the method and omits the comparison.",
            proposed_method="Compare the method with a fixed baseline on the same data.",
            variables=HypothesisVariables(
                independent=["adaptation method"],
                dependent=["measured cost"],
                controlled=["data"],
            ),
            assumptions=["The supplied text identifies the method."],
            equation=None,
            predictions=["The measured cost differs between the method and the baseline."],
            failure_conditions=["The measured cost does not differ."],
            evidence_references=[reference],
        ),
        ResearchCritique(
            weaknesses=[
                CritiqueWeakness(
                    issue="The hypothesis is a proposal and has not been measured.",
                    severity="demonstrated",
                    why_it_matters="A proposal is not a measured comparison.",
                )
            ],
            counterexamples=[],
            missing_baselines=[],
            proposed_tests=[],
        ),
        partial_task_plan("How do the papers compare?", reference),
    ]


def _plan(query: str, requirement: str) -> ResearchPlan:
    return ResearchPlan(
        subquestions=["What does the corpus say?"],
        search_queries=[query],
        required_evidence=[requirement],
    )


def _hit(chunk_id: str, paper_id: str, text: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "paper_title": paper_id,
        "page_start": 1,
        "page_end": 2,
        "text": text,
        "score": 0.5,
        "retrieval_method": "hybrid_rrf_rerank",
    }


def _run(outputs: list[Any], hits: list[dict[str, Any]] | None = None, *, error: Exception | None = None) -> dict[str, Any]:
    graph = build_research_graph(
        ScriptedModelProvider(outputs),
        ToolExecutor(
            ToolDependencies(
                retrieval_facade=_Hits(hits, error=error),
                graph_repository=_Graph(),
            )
        ),
        evidence_judgement=False,
    )
    return graph.invoke({"question": "How do the papers compare?"})


def _abstained(result: dict[str, Any]) -> bool:
    """No synthesis because evidence stayed insufficient, after recovery or before it."""
    if result.get("synthesis") is not None:
        return False
    return result.get("error") == "Insufficient evidence" or result.get("stop_reason") == "evidence_unresolved"


def _case(name: str, result: dict[str, Any], **checks: Any) -> dict[str, Any]:
    synthesis = result.get("synthesis")
    references = list(synthesis.get("evidence_references") or []) if isinstance(synthesis, dict) else []
    schema_valid = False
    if isinstance(synthesis, dict):
        try:
            SynthesisResult.model_validate(synthesis)
            schema_valid = True
        except Exception:
            schema_valid = False
    row = {
        "case": name,
        "measurement": _MEASUREMENT,
        "error": result.get("error"),
        "rounds": result.get("round"),
        "schema_valid": schema_valid,
        "evidence_references": references,
        "claim_groundedness": None,
        "claim_groundedness_reason": "SynthesisResult has no claim-level citations to score",
    }
    row.update(checks)
    secret_text = str(result)
    row["leaked_exception"] = "RuntimeError" in secret_text or "sk-" in secret_text
    return row


def run_deterministic_workflow_cases() -> dict[str, Any]:
    """Exercise the production graph with scripted model outputs."""
    answerable_hit = _hit(
        "lora_2021_chunk_001",
        "lora_2021",
        "LoRA uses low-rank adaptation and freezes pretrained weights.",
    )
    second_hit = _hit(
        "QLoRA_2023_chunk_001",
        "QLoRA_2023",
        "QLoRA uses low-rank adaptation on a quantized backbone.",
    )
    answerable = _run(
        [
            _plan("LoRA", "low-rank adaptation"),
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=["Both papers use low-rank updates"],
                contradictions=["The papers disagree about quantization"],
                limitations=["The scripted case is not a model conclusion"],
                evidence_references=["lora_2021_chunk_001", "lora_2021"],
            ),
            *_tail("lora_2021_chunk_001"),
        ],
        [answerable_hit],
    )
    multi = _run(
        [
            _plan("LoRA", "low-rank adaptation"),
            SynthesisResult(
                methods=["Low-rank adaptation", "Quantized fine-tuning"],
                agreements=[],
                contradictions=["One paper quantizes the backbone and the other does not"],
                limitations=[],
                evidence_references=["lora_2021", "QLoRA_2023"],
            ),
            *_tail("lora_2021"),
        ],
        [answerable_hit, second_hit],
    )
    insufficient = _run(
        [_plan("LoRA", "unmatchedevidence")],
        [_hit("lora_2021_chunk_001", "lora_2021", "LoRA uses low-rank adaptation.")],
    )
    empty = _run([_plan("LoRA", "low-rank adaptation")], [])
    failed_tool = _run(
        [_plan("LoRA", "low-rank adaptation")],
        error=RuntimeError("sk-secret encoder path"),
    )
    invalid_reference = _run(
        [
            _plan("LoRA", "low-rank adaptation"),
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=[],
                contradictions=[],
                limitations=[],
                evidence_references=["not_a_retrieved_chunk"],
            ),
        ],
        [answerable_hit],
    )
    invalid_schema = _run(
        [_plan("LoRA", "low-rank adaptation"), {"methods": []}],
        [answerable_hit],
    )
    cases = [
        _case(
            "answerable_with_evidence",
            answerable,
            abstained=_abstained(answerable),
            contradiction_represented=isinstance(answerable.get("synthesis"), dict)
            and bool(answerable["synthesis"].get("contradictions")),
        ),
        _case(
            "multi_paper",
            multi,
            abstained=_abstained(multi),
            papers_referenced=sorted(
                {
                    ref
                    for ref in (multi.get("synthesis") or {}).get("evidence_references", [])
                    if ref in {"lora_2021", "QLoRA_2023"}
                }
            ),
        ),
        _case("insufficient_evidence", insufficient, abstained=_abstained(insufficient)),
        _case("empty_retrieval", empty, abstained=_abstained(empty)),
        _case("tool_failure", failed_tool, abstained=False),
        _case("invalid_evidence_reference", invalid_reference, abstained=False),
        _case("synthesis_schema_failure", invalid_schema, abstained=False),
        _case(
            "maximum_gather_rounds",
            insufficient,
            abstained=_abstained(insufficient),
        ),
    ]
    failures = [
        row["case"]
        for row in cases
        if row["leaked_exception"]
        or (row["case"] == "answerable_with_evidence" and (row["error"] is not None or not row["schema_valid"]))
        or (row["case"] == "multi_paper" and row["papers_referenced"] != ["QLoRA_2023", "lora_2021"])
        or (row["case"] == "insufficient_evidence" and not row["abstained"])
        or (row["case"] == "empty_retrieval" and not row["abstained"])
        or (row["case"] == "tool_failure" and row["error"] != "Evidence gathering failed")
        or (row["case"] == "invalid_evidence_reference" and row["error"] != "Invalid evidence reference")
        or (row["case"] == "synthesis_schema_failure" and row["error"] != "Synthesis failed")
        or (row["case"] == "maximum_gather_rounds" and row["rounds"] != 2)
    ]
    return {
        "measurement": _MEASUREMENT,
        "status": "completed" if not failures else "failed",
        "live_model": False,
        "case_failures": failures,
        "cases": cases,
        "notes": [
            "Scripted model outputs are not answer quality.",
            "claim_groundedness stays unset. Claim records are evidence labels from retrieved text, not a groundedness score.",
            "A contradiction string in the scripted synthesis shows the field is preserved, not that a model judged a conflict.",
            "A retrieval exception is caught inside retrieve_evidence. The graph reads the nested ok field and records Evidence gathering failed.",
        ],
    }
