"""Deterministic orchestration and metric-plumbing tests.

Model outputs are scripted and retrieval hits are planted by the test. The
checks confirm that ResearchAgent, LangChainResearchAgent, and the LangGraph
workflow call tools, record chunk ids, cite only those ids, and abstain on
schedule.

recall_at_k, precision_at_k, and reciprocal_rank run on those planted ids.
A perfect score is a fixture tautology. None is the empty-label contract.
Neither value is corpus retrieval performance or live-model quality.

claim_groundedness is not called. An empty claim list is not an answer-quality
measurement; that contract is covered by test_answer_metrics.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.tool import tool_call

from agents.langchain_adapter import LangChainModelAdapter
from agents.langchain_research_agent import LangChainResearchAgent
from agents.research_agent import ResearchAgent
from agents.research_graph import build_research_graph
from agents.research_schemas import (
    Hypothesis,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from tests.agents.test_research_graph import _research_tail
from evaluation.answer_metrics import abstention_correctness, citation_correctness
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from providers.scripted import ScriptedModelProvider
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade
from tools.executor import ToolDependencies, ToolExecutor

_DATASET = (
    Path(__file__).resolve().parents[2] / "datasets" / "research" / "research_eval.json"
)
_RETRIEVAL_K = 5
_SCRIPTED_ANSWER = "Scripted orchestration answer. Not a model conclusion."
_MEASUREMENT = "deterministic_orchestration_metric_plumbing"


def _example(query_id: str) -> dict[str, Any]:
    rows = json.loads(_DATASET.read_text(encoding="utf-8-sig"))
    return next(row for row in rows if row["query_id"] == query_id)


def _hits(chunk_ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk_id,
            "paper_id": "lora_2021",
            "paper_title": "LoRA: Low-Rank Adaptation",
            "page_start": 1,
            "page_end": 2,
            "text": "LoRA freezes pretrained weights and uses low-rank adaptation.",
            "score": 0.42,
            "retrieval_method": "hybrid_rrf",
        }
        for chunk_id in chunk_ids
    ]


class _RecordingExecutor:
    def __init__(self, inner: ToolExecutor) -> None:
        self.inner = inner
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.envelopes: list[dict[str, Any]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        envelope = self.inner.execute(name, arguments)
        self.calls.append((name, dict(arguments)))
        self.envelopes.append(envelope)
        return envelope


def _executor(hits: list[dict[str, Any]]) -> tuple[_RecordingExecutor, FakeRetrievalFacade]:
    facade = FakeRetrievalFacade(hits)
    inner = ToolExecutor(
        ToolDependencies(
            retrieval_facade=facade,
            graph_repository=FakeGraphRepository(),
        )
    )
    return _RecordingExecutor(inner), facade


def _retrieved_chunk_ids(executor: _RecordingExecutor) -> list[str]:
    found: list[str] = []
    for name, _arguments, envelope in zip(
        (call[0] for call in executor.calls),
        (call[1] for call in executor.calls),
        executor.envelopes,
    ):
        if name != "retrieve_evidence" or envelope.get("ok") is not True:
            continue
        result = envelope.get("result")
        if not isinstance(result, dict) or result.get("found") is not True:
            continue
        evidence = result.get("evidence")
        if not isinstance(evidence, list):
            continue
        for hit in evidence:
            chunk_id = hit.get("chunk_id") if isinstance(hit, dict) else None
            if isinstance(chunk_id, str) and chunk_id.strip():
                found.append(chunk_id)
    return found


def _scripted_fixture_plumbing(
    retrieved: list[str], relevant: list[str]
) -> dict[str, Any]:
    """Metric wiring on ids this test planted. Not a corpus retrieval result."""
    return {
        "measurement": _MEASUREMENT,
        "corpus_retrieval": False,
        "recall_at_k": recall_at_k(retrieved, relevant, _RETRIEVAL_K),
        "precision_at_k": precision_at_k(retrieved, relevant, _RETRIEVAL_K),
        "reciprocal_rank": reciprocal_rank(retrieved, relevant),
    }


def _chunk_citations(references: list[str], retrieved: list[str]) -> list[dict[str, str]]:
    """Only chunk ids can satisfy citation_correctness. Paper ids are left out."""
    allowed = set(retrieved)
    return [{"chunk_id": reference} for reference in references if reference in allowed]


class _DirectAdapter:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, tools=None, previous_response_id=None, temperature=0.0):
        self.calls.append({"messages": list(messages), "previous_response_id": previous_response_id})
        return self._responses.pop(0)


def _direct_response(response_id: str, output: list[Any], output_text: str = "") -> SimpleNamespace:
    return SimpleNamespace(id=response_id, output=output, output_text=output_text)


def _direct_call(name: str, arguments: dict[str, Any], call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


def _run_direct(question: str, hits: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    executor, _facade = _executor(hits)
    adapter = _DirectAdapter(
        [
            _direct_response(
                "resp_1",
                [_direct_call("retrieve_evidence", {"question": question}, "call_1")],
            ),
            _direct_response("resp_2", [], _SCRIPTED_ANSWER),
        ]
    )
    result = ResearchAgent(adapter, executor).run(question)
    assert adapter.calls[0]["messages"] == [{"role": "user", "content": question}]
    return result, _retrieved_chunk_ids(executor)


class _ScriptedChat:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.invocations: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.invocations.append(list(messages))
        return self._responses.pop(0)


class _FakeChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.script = _ScriptedChat(responses)

    def bind_tools(self, tools: list[Any]) -> _ScriptedChat:
        return self.script


def _run_langchain(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    hits: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    executor, _facade = _executor(hits)
    model = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(
                        name="retrieve_evidence",
                        args={"question": question},
                        id="call_1",
                    )
                ],
            ),
            AIMessage(content=_SCRIPTED_ANSWER),
        ]
    )
    agent = LangChainResearchAgent(LangChainModelAdapter(model=model), executor)
    result = agent.run(question)
    first = model.script.invocations[0][0]
    assert isinstance(first, HumanMessage)
    assert first.content == question
    return result, _retrieved_chunk_ids(executor)


class _StructuredModel(ScriptedModelProvider):
    @property
    def schemas(self) -> list[type]:
        return [exchange.schema for exchange in self.consumed]

    @property
    def inputs(self) -> list[Any]:
        return [exchange.input for exchange in self.consumed]


def _run_graph(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    hits: list[dict[str, Any]],
    outputs: list[Any],
) -> tuple[dict[str, Any], list[str], _StructuredModel]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    executor, _facade = _executor(hits)
    model = _StructuredModel(outputs)
    graph = build_research_graph(model, executor, evidence_judgement=False)
    return graph.invoke({"question": question}), _retrieved_chunk_ids(executor), model


def _answerable_plan() -> ResearchPlan:
    return ResearchPlan(
        subquestions=["What low-rank update does LoRA train?"],
        search_queries=["LoRA"],
        required_evidence=["low-rank adaptation"],
    )


def _answerable_synthesis(chunk_ids: list[str]) -> SynthesisResult:
    return SynthesisResult(
        methods=["LoRA uses low-rank adaptation while pretrained weights stay frozen."],
        agreements=["The supplied chunks describe low-rank adaptation."],
        contradictions=[],
        limitations=[],
        evidence_references=list(chunk_ids),
    )


def test_answerable_orchestration_wires_metrics_on_scripted_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    example = _example("q001")
    assert example["answerable"] is True
    question = example["question"]
    relevant = list(example["relevant_chunk_ids"])
    hits = _hits(relevant)

    direct_result, direct_ids = _run_direct(question, hits)
    langchain_result, langchain_ids = _run_langchain(monkeypatch, question, hits)
    graph_result, graph_ids, model = _run_graph(
        monkeypatch,
        question,
        hits,
        [_answerable_plan(), _answerable_synthesis(relevant), *_research_tail(relevant[0], question)],
    )

    assert direct_result["ok"] is True
    assert direct_result["answer"] == _SCRIPTED_ANSWER
    assert langchain_result["ok"] is True
    assert langchain_result["answer"] == _SCRIPTED_ANSWER
    assert direct_ids == langchain_ids == graph_ids == relevant

    direct_plumbing = _scripted_fixture_plumbing(direct_ids, relevant)
    langchain_plumbing = _scripted_fixture_plumbing(langchain_ids, relevant)
    graph_plumbing = _scripted_fixture_plumbing(graph_ids, relevant)
    assert direct_plumbing == langchain_plumbing == graph_plumbing
    assert direct_plumbing["measurement"] == _MEASUREMENT
    assert direct_plumbing["corpus_retrieval"] is False
    assert direct_plumbing["recall_at_k"] == 1.0
    assert direct_plumbing["precision_at_k"] == pytest.approx(len(relevant) / _RETRIEVAL_K)
    assert direct_plumbing["reciprocal_rank"] == 1.0

    synthesis = graph_result["synthesis"]
    assert set(synthesis) == {
        "methods",
        "agreements",
        "contradictions",
        "limitations",
        "evidence_references",
        "claims",
    }
    assert graph_result["round"] == 1
    assert graph_result["round"] <= 2
    assert graph_result["queries_run"] == ["LoRA"]
    assert synthesis["evidence_references"] == relevant
    citations = _chunk_citations(synthesis["evidence_references"], graph_ids)
    assert [item["chunk_id"] for item in citations] == relevant
    citation_result = citation_correctness([], hits, top_level_citations=citations)
    assert citation_result["citation_validity"] == 1.0
    assert citation_result["errors"] == []
    assert example["expected_citations"] == ["lora_2021"]
    assert "lora_2021" not in [item["chunk_id"] for item in citations]

    abstained = graph_result.get("synthesis") is None and graph_result.get("error") == (
        "Insufficient evidence"
    )
    assert abstention_correctness(False, abstained)["correct"] is True
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]
    assert model.inputs[0]["question"] == question


def test_unanswerable_orchestration_abstains_within_two_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    example = _example("q017")
    assert example["answerable"] is False
    assert example["relevant_chunk_ids"] == []
    assert example["expected_citations"] == []
    question = example["question"]
    plan = ResearchPlan(
        subquestions=["Which CRISPR guide tool does the corpus recommend?"],
        search_queries=["CRISPR"],
        required_evidence=["guide RNA design"],
    )

    direct_result, direct_ids = _run_direct(question, [])
    langchain_result, langchain_ids = _run_langchain(monkeypatch, question, [])
    graph_result, graph_ids, model = _run_graph(monkeypatch, question, [], [plan])

    assert direct_result["ok"] is True
    assert langchain_result["ok"] is True
    assert direct_ids == langchain_ids == graph_ids == []
    for retrieved in (direct_ids, langchain_ids, graph_ids):
        plumbing = _scripted_fixture_plumbing(retrieved, example["relevant_chunk_ids"])
        assert plumbing["measurement"] == _MEASUREMENT
        assert plumbing["corpus_retrieval"] is False
        assert plumbing["recall_at_k"] is None
        assert plumbing["precision_at_k"] is None
        assert plumbing["reciprocal_rank"] is None

    assert graph_result["round"] == 2
    assert graph_result["queries_run"] == ["CRISPR", "guide RNA design"]
    assert [
        (envelope["tool"], item["query"], item["round"])
        for envelope, item in zip(graph_result["evidence"], graph_result["evidence_metadata"])
        if envelope.get("tool") == "retrieve_evidence"
    ] == [
        ("retrieve_evidence", "CRISPR", 1),
        ("retrieve_evidence", "guide RNA design", 2),
        ("retrieve_evidence", "Which CRISPR guide tool does the corpus recommend?", 1),
    ]
    assert graph_result["evidence_metadata"][-1]["evidence_recovery"] is True
    assert graph_result.get("synthesis") is None
    assert graph_result["error"] is None
    assert graph_result["stop_reason"] == "evidence_unresolved"
    assert model.schemas == [ResearchPlan]
    abstained = graph_result.get("synthesis") is None and graph_result["stop_reason"] == "evidence_unresolved"
    assert abstention_correctness(True, abstained)["correct"] is True
