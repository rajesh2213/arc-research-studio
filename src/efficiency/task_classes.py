"""Operation → task-class routing hints ()."""

from __future__ import annotations

from typing import Literal

TaskClass = Literal["no_llm", "cheap", "strong", "tool_only"]

                                                                                 
TASK_CLASS_BY_OPERATION: dict[str, TaskClass] = {
    "search_papers": "tool_only",
    "retrieve_evidence": "tool_only",
    "query_research_graph": "tool_only",
    "search_arxiv": "tool_only",
    "search_openalex": "tool_only",
    "resolve_doi": "tool_only",
    "federated_scholarly_search": "tool_only",
    "run_registered_computation": "no_llm",
    "classify_source": "cheap",
    "extract_span": "cheap",
    "rank_hypothesis": "strong",
    "plan_research": "strong",
    "synthesize": "strong",
    "critique": "strong",
    "evidence_judge": "cheap",
    "gap_detector": "cheap",
}


def classify_operation(operation: str | None, *, schema_name: str | None = None) -> TaskClass:
    if isinstance(operation, str) and operation in TASK_CLASS_BY_OPERATION:
        return TASK_CLASS_BY_OPERATION[operation]
    if schema_name in {
        "ResearchPlan",
        "SynthesisResult",
        "Hypothesis",
        "ResearchCritique",
        "ResearchTaskPlan",
    }:
        return "strong"
    if schema_name in {"EvidenceJudgement", "ResearchGap"}:
        return "cheap"
    return "cheap"


def prefers_non_llm(task_class: TaskClass) -> bool:
    return task_class in {"no_llm", "tool_only"}
