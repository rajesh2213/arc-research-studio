"""Offline tests for the ARC research graph (no network or API calls)."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from agents.evidence_refinement import (
    assess_required_evidence,
    dedupe_chunks,
    extract_evidence_records,
    refinement_queries,
    track_round_metadata,
)
from agents.research_graph import (
    build_research_graph,
    default_planner_prompt_path,
    default_synthesizer_prompt_path,
    load_planner_prompt,
    load_synthesizer_prompt,
)
from agents.research_schemas import (
    CritiqueWeakness,
    GapEvidence,
    Hypothesis,
    HypothesisVariables,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from agents.research_task_planner import partial_task_plan
from providers.scripted import ScriptedModelProvider
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import (
    FakeRetrievalFacade,
    _hit,
    expected_retrieve_call,
)
from tools.executor import ToolDependencies, ToolExecutor

_QUESTION = "Compare LoRA and QLoRA"
_PLAN = ResearchPlan(
    subquestions=["How does LoRA compare with QLoRA?"],
    search_queries=["LoRA"],
    required_evidence=["low-rank adaptation"],
)
_SYNTHESIS = SynthesisResult(
    methods=["Low-rank adaptation"],
    agreements=["LoRA reduces trainable parameters"],
    contradictions=[],
    limitations=[],
    evidence_references=["lora_2021_chunk_001"],
)


def _research_tail(reference: str, question: str = _QUESTION) -> list[Any]:
    """Scripted gap, hypothesis, critique, and partial task plan for one retrieved id."""
    return [
        ResearchGap(
            gap="The retrieved text does not compare the method on one shared budget.",
            evidence=[
                GapEvidence(
                    paper_id=reference,
                    finding="The retrieved text describes the method.",
                    how_it_supports_gap="It does not report the missing comparison.",
                )
            ],
            why_unsolved="The retrieved material does not contain that comparison.",
        ),
        Hypothesis(
            hypothesis="A shared budget comparison would change the measured adaptation cost.",
            motivation="The retrieved description names the method and omits the comparison.",
            proposed_method="Compare the method with a fixed baseline on the same data.",
            variables=HypothesisVariables(
                independent=["adaptation method"],
                dependent=["measured cost"],
                controlled=["data"],
            ),
            assumptions=["The retrieved description identifies the method."],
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
        partial_task_plan(question, reference),
    ]


class _SmokeState(TypedDict):
    question: str


def _keep_question(state: _SmokeState) -> dict[str, str]:
    return {"question": state["question"]}


class FakeStructuredModel(ScriptedModelProvider):
    """The scripted provider, with the schemas and inputs the graph asked it for."""

    @property
    def schemas(self) -> list[type]:
        return [exchange.schema for exchange in self.consumed]

    @property
    def inputs(self) -> list[Any]:
        return [exchange.input for exchange in self.consumed]


class RecordingExecutor:
    def __init__(self, result: dict[str, Any] | None = None, inner: Any | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.result = result
        self.inner = inner

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if self.result is not None:
            envelope = dict(self.result)
            envelope["tool"] = name
            return envelope
        assert self.inner is not None
        return self.inner.execute(name, arguments)


def _graph(
    monkeypatch: pytest.MonkeyPatch,
    outputs: list[Any],
    executor: Any,
    planner_prompt_path: Any | None = None,
    synthesizer_prompt_path: Any | None = None,
    *,
    max_subquestions: int = 6,
    max_tasks: int = 8,
    max_dependency_depth: int = 4,
    max_planning_attempts: int = 1,
    max_refinement_rounds: int = 1,
    max_refinement_tasks: int = 2,
    max_task_attempts: int = 1,
    max_refinement_planning_attempts: int = 1,
    max_stalls: int = 1,
    checkpoint_store: Any = None,
    require_approval: bool = False,
    run_id: str | None = None,
    persistence: Any = None,
) -> tuple[Any, FakeStructuredModel]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = FakeStructuredModel(outputs)
    graph = build_research_graph(
        model,
        executor,
        evidence_judgement=False,
        planner_prompt_path=planner_prompt_path,
        synthesizer_prompt_path=synthesizer_prompt_path,
        max_subquestions=max_subquestions,
        max_tasks=max_tasks,
        max_dependency_depth=max_dependency_depth,
        max_planning_attempts=max_planning_attempts,
        max_refinement_rounds=max_refinement_rounds,
        max_refinement_tasks=max_refinement_tasks,
        max_task_attempts=max_task_attempts,
        max_refinement_planning_attempts=max_refinement_planning_attempts,
        max_stalls=max_stalls,
        checkpoint_store=checkpoint_store,
        require_approval=require_approval,
        run_id=run_id,
        persistence=persistence,
    )
    return graph, model


def test_state_graph_compiles_and_invokes() -> None:
    builder = StateGraph(_SmokeState)
    builder.add_node("record", _keep_question)
    builder.add_edge(START, "record")
    builder.add_edge("record", END)

    result = builder.compile().invoke({"question": _QUESTION})

    assert result == {"question": _QUESTION}


def test_research_graph_accepts_a_question(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _ = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        RecordingExecutor(inner=_live_executor()),
    )

    result = graph.invoke({"question": f"  {_QUESTION}  "})

    assert result["question"] == _QUESTION
    assert result["error"] is None


def test_research_graph_stores_plan_evidence_and_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = FakeRetrievalFacade([_hit()])
    repository = FakeGraphRepository()
    executor = RecordingExecutor(
        inner=ToolExecutor(
            ToolDependencies(retrieval_facade=facade, graph_repository=repository)
        )
    )
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["plan"] == _PLAN.model_dump()
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    ]
    assert [item["ok"] for item in result["evidence"]] == [True, True, True]
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("retrieve_evidence", {"question": "LoRA"}),
        ("query_research_graph", {"entity": "LoRA"}),
    ]
    assert result["evidence"][0]["result"]["papers"]
    assert facade.calls == [expected_retrieve_call("LoRA", 5)]
    assert repository.calls[0] == ("get_entity", "LoRA")
    assert result["synthesis"] == _SYNTHESIS.model_dump()
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]
                                                                             
    synth_evidence = model.inputs[1]["evidence"]
    assert model.inputs[1]["instructions"] == load_synthesizer_prompt()
    assert model.inputs[1]["question"] == _QUESTION
    assert model.inputs[1]["plan"] == _PLAN.model_dump()
    assert isinstance(synth_evidence, list) and synth_evidence
    assert all("chunk_id" in row and "text" in row for row in synth_evidence)
    assert all("tool" not in row for row in synth_evidence)
    assert isinstance(model.inputs[1].get("citeable_ids"), list)
    assert model.inputs[1]["citeable_ids"]
    assert result["evidence"]                                        


def test_planner_prompt_is_loaded_beside_the_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = default_planner_prompt_path()

    assert path.is_absolute()
    assert path.name == "planner.txt"
    assert path.parent.name == "prompts"
    prompt = load_planner_prompt()
    assert "Empty arrays are invalid." in prompt
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": f"  {_QUESTION}  "})

    assert result["error"] is None
    assert model.schemas[0] is ResearchPlan
    assert model.inputs[0]["instructions"] == prompt
    assert model.inputs[0]["question"] == _QUESTION
                                                                             
    assert "objective" in model.inputs[0] and "constraints" in model.inputs[0]
    assert "synthesizer" not in model.inputs[0]["instructions"].lower()
    assert isinstance(result.get("ari_plan"), dict)
    assert result["ari_plan"]["kind"] == "ari_research_plan"


def test_invalid_planner_output_stops_before_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    graph, model = _graph(monkeypatch, [{"subquestions": []}], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert executor.calls == []
    assert model.schemas == [ResearchPlan]
    assert model.inputs[0]["instructions"] == load_planner_prompt()
    assert model.inputs[0]["question"] == _QUESTION
    assert result.get("synthesis") is None


def test_missing_or_empty_planner_prompt_does_not_invoke_the_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    executor = RecordingExecutor()
    missing, model = _graph(
        monkeypatch,
        [_PLAN],
        executor,
        planner_prompt_path=tmp_path / "missing.txt",
    )

    result = missing.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert executor.calls == []
    assert model.schemas == []
    assert model.inputs == []
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    executor = RecordingExecutor()
    graph, model = _graph(monkeypatch, [_PLAN], executor, planner_prompt_path=empty)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert executor.calls == []
    assert model.schemas == []
    assert model.inputs == []


def test_planning_failure_does_not_execute_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    graph, model = _graph(monkeypatch, [{"subquestions": []}], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert result.get("plan") is None
    assert result.get("evidence") is None
    assert result.get("synthesis") is None
    assert executor.calls == []
    assert model.schemas == [ResearchPlan]


def test_evidence_failure_does_not_call_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor(
        {"ok": False, "result": None, "error": "Tool is not configured"}
    )
    graph, model = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert result["plan"] == _PLAN.model_dump()
    assert result["evidence"] == [
        {
            "tool": "search_papers",
            "ok": False,
            "result": None,
            "error": "Tool is not configured",
        }
    ]
    assert [name for name, _arguments in executor.calls] == ["search_papers"]
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_invalid_plan_output_does_not_leak_model_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    graph, _ = _graph(
        monkeypatch,
        [RuntimeError("sk-secret postgresql://user:password@localhost/arc")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert executor.calls == []
    assert "secret" not in str(result)
    assert "password" not in str(result)
    assert "RuntimeError" not in str(result)


def _matching_retrieval(text: str, **extra: Any) -> dict[str, Any]:
    evidence = [
        {
            "paper_id": "lora_2021",
            "chunk_id": "lora_2021_chunk_001",
            "text": text,
        }
    ]
    result = {"ok": True, "found": True, "evidence": evidence, "error": None}
    result.update(extra)
    return {"ok": True, "result": result, "error": None}


def test_synthesis_failure_keeps_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, model = _graph(
        monkeypatch,
        [_PLAN, RuntimeError("api-key sk-secret")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Synthesis failed"
    assert result["plan"] == _PLAN.model_dump()
    assert len(result["evidence"]) == 3
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan, SynthesisResult]
    assert "secret" not in str(result)
    assert "RuntimeError" not in str(result)


class SequenceExecutor:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self._results = list(results)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        envelope = dict(self._results.pop(0))
        envelope["tool"] = name
        return envelope


def test_found_false_abstains_without_invented_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ResearchPlan(
        subquestions=["How does LoRA compare with QLoRA?"],
        search_queries=["LoRA"],
        required_evidence=["LoRA"],
    )
    executor = RecordingExecutor(
        {
            "ok": True,
            "result": {"found": False, "papers": None, "evidence": None, "relationships": []},
            "error": None,
        }
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert [item["ok"] for item in result["evidence"]] == [True] * 6
    assert [item["result"]["found"] for item in result["evidence"]] == [False] * 6
    assert result.get("synthesis") is None
    assert result["error"] is None and result["status"] == "limited"
    assert result["stop_reason"] == "evidence_unresolved"
    assert result["evidence_recovery"]["outcome"] == "unresolved"
    assert [call[1] for call in executor.calls[3:]] == [
        {"query": "How does LoRA compare with QLoRA?"},
        {"question": "How does LoRA compare with QLoRA?"},
        {"entity": "How does LoRA compare with QLoRA?"},
    ]
    assert model.schemas == [ResearchPlan]
    assert "lora_2021_chunk_001" not in str(result)
    assert "DoRA_2024" not in str(result)


def test_first_query_tool_failure_stops_remaining_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ResearchPlan(
        subquestions=["How does LoRA compare with QLoRA?"],
        search_queries=["LoRA", "QLoRA"],
        required_evidence=["A definition from the paper"],
    )
    executor = SequenceExecutor(
        [
            {"ok": False, "result": None, "error": "Tool is not configured"},
            {
                "ok": True,
                "result": {"found": True, "papers": [{"id": "qlora_2023"}]},
                "error": None,
            },
            {
                "ok": True,
                "result": {
                    "found": True,
                    "evidence": [{"paper_id": "qlora_2023", "chunk_id": "qlora_2023_chunk_001"}],
                },
                "error": None,
            },
            {
                "ok": True,
                "result": {"found": True, "entity": {"id": "qlora"}, "relationships": []},
                "error": None,
            },
        ]
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert executor.calls == [("search_papers", {"query": "LoRA"})]
    assert result["evidence"] == [
        {
            "tool": "search_papers",
            "ok": False,
            "result": None,
            "error": "Tool is not configured",
        }
    ]
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_tool_failure_after_success_keeps_both_envelopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = SequenceExecutor(
        [
            {
                "ok": True,
                "result": {"found": True, "papers": [{"id": "lora_2021"}]},
                "error": None,
            },
            {"ok": False, "result": None, "error": "Tool is not configured"},
            {"ok": True, "result": {"found": False}, "error": None},
        ]
    )
    graph, model = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert result["evidence"][0]["ok"] is True
    assert result["evidence"][0]["result"]["papers"] == [{"id": "lora_2021"}]
    assert result["evidence"][1] == {
        "tool": "retrieve_evidence",
        "ok": False,
        "result": None,
        "error": "Tool is not configured",
    }
    assert [name for name, _arguments in executor.calls] == [
        "search_papers",
        "retrieve_evidence",
    ]
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_nested_retrieval_failure_stops_before_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = FakeRetrievalFacade(error=RuntimeError("index offline"))
    repository = FakeGraphRepository()
    executor = ToolExecutor(
        ToolDependencies(retrieval_facade=facade, graph_repository=repository)
    )
    graph, model = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    retrieval = result["evidence"][1]
    assert result["error"] == "Evidence gathering failed"
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
    ]
    assert retrieval["ok"] is True
    assert retrieval["result"]["ok"] is False
    assert retrieval["result"]["error"] == "Error retrieving evidence"
    assert repository.calls == []
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_outer_executor_failure_is_not_recorded_as_abstention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor(
        {"ok": False, "result": None, "error": "Tool execution failed"}
    )
    graph, model = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert result["error"] != "Insufficient evidence"
    assert result["evidence"] == [
        {
            "tool": "search_papers",
            "ok": False,
            "result": None,
            "error": "Tool execution failed",
        }
    ]
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


class _EmptyGraphRepository:
    """Graph fixture with no entities — successful lookup, found=False.

    FakeGraphRepository resolves every name and sets found=True, which is the
    wrong contract for empty-retrieval tests: synthesis then cites chunks that
    were never retrieved.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        self.calls.append(("get_entity", entity_id))
        return None

    def find_entities(self, name: str, entity_type: str | None = None) -> list[dict[str, Any]]:
        self.calls.append(("find_entities", name))
        return []

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self.calls.append(("get_outgoing_relationships", entity_id))
        return []

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self.calls.append(("get_incoming_relationships", entity_id))
        return []


def test_successful_empty_retrieval_stays_insufficient_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = FakeRetrievalFacade([])
    executor = ToolExecutor(
        ToolDependencies(
            retrieval_facade=facade,
            graph_repository=_EmptyGraphRepository(),
        )
    )
    graph, model = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    retrievals = [
        item for item in result["evidence"] if item["tool"] == "retrieve_evidence"
    ]
    assert result["error"] is None and result["stop_reason"] == "evidence_unresolved"
    assert result["round"] == 2
    assert result["research_report"]["kind"] == "evidence_recovery_report"
    assert retrievals
    assert all(
        item["ok"] is True
        and item["result"]["ok"] is True
        and item["result"]["found"] is False
        for item in retrievals
    )
    graph_hits = [
        item for item in result["evidence"] if item["tool"] == "query_research_graph"
    ]
    assert graph_hits and all(item["result"]["found"] is False for item in graph_hits)
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


class _FailingSecondRetrieve:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append({"query": query, "top_k": top_k, **kwargs})
        if len(self.calls) > 1:
            raise RuntimeError("second retrieve failed")
        return [_hit(text="unrelated topic")]


def test_nested_failure_after_collected_evidence_does_not_synthesize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("dataset comparison")
    facade = _FailingSecondRetrieve()
    executor = ToolExecutor(
        ToolDependencies(
            retrieval_facade=facade,
            graph_repository=FakeGraphRepository(),
        )
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert result["round"] == 2
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
        "search_papers",
        "retrieve_evidence",
    ]
    assert result["evidence"][1]["result"]["ok"] is True
    assert result["evidence"][1]["result"]["found"] is True
    assert result["evidence"][-1]["ok"] is True
    assert result["evidence"][-1]["result"]["ok"] is False
    assert result["chunks"] == [
        {
            "chunk_id": "lora_2021_chunk_001",
            "paper_id": "lora_2021",
            "paper_title": "LoRA: Low-Rank Adaptation",
            "page_start": 1,
            "page_end": 2,
            "text": "unrelated topic",
            "score": 0.42,
            "retrieval_method": "hybrid_rrf",
            "query": "LoRA",
            "round": 1,
        }
    ]
    assert result["evidence_metadata"][-1] == {"query": "dataset comparison", "round": 2}
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_nested_retrieval_failure_does_not_leak_exception_text(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    facade = FakeRetrievalFacade(error=RuntimeError(secret))
    executor = ToolExecutor(
        ToolDependencies(
            retrieval_facade=facade,
            graph_repository=FakeGraphRepository(),
        )
    )
    graph, _ = _graph(monkeypatch, [_PLAN, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert secret not in str(result)
    assert "RuntimeError" not in str(result)
    assert secret not in caplog.text
    assert "RuntimeError" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Error retrieving evidence" in caplog.text
    assert result.get("synthesis") is None


def test_planning_failure_logs_without_sensitive_content(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    executor = RecordingExecutor()
    graph, _ = _graph(
        monkeypatch,
        [RuntimeError(secret)],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert secret not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Research graph planning failed" in caplog.text


def test_multiple_search_queries_repeat_retrieval_and_graph_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ResearchPlan(
        subquestions=["How does LoRA compare with QLoRA?"],
        search_queries=["LoRA", "QLoRA"],
        required_evidence=["A definition from the paper"],
    )
    cited = SynthesisResult(
        methods=["Low-rank adaptation"],
        agreements=["LoRA reduces trainable parameters"],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021"],
    )
    executor = RecordingExecutor(
        {
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "papers": [{"id": "lora_2021"}],
                "evidence": [
                    {
                        "paper_id": "lora_2021",
                        "chunk_id": "lora_2021_chunk_001",
                        "text": "A definition from the paper",
                    }
                ],
                "error": None,
            },
            "error": None,
        }
    )
    graph, _ = _graph(monkeypatch, [plan, cited, *_research_tail("lora_2021")], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("retrieve_evidence", {"question": "LoRA"}),
        ("query_research_graph", {"entity": "LoRA"}),
        ("search_papers", {"query": "QLoRA"}),
        ("retrieve_evidence", {"question": "QLoRA"}),
        ("query_research_graph", {"entity": "QLoRA"}),
    ]
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    ] * 2


def test_invalid_synthesis_output_keeps_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, model = _graph(monkeypatch, [_PLAN, {"methods": []}], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Synthesis failed"
    assert result["plan"] == _PLAN.model_dump()
    assert len(result["evidence"]) == 3
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan, SynthesisResult]


def _cited_executor() -> SequenceExecutor:
    return SequenceExecutor(
        [
            {
                "ok": True,
                "result": {
                    "ok": True,
                    "found": True,
                    "papers": [{"id": "lora_2021"}],
                    "error": None,
                },
                "error": None,
            },
            {
                "ok": True,
                "result": {
                    "ok": True,
                    "found": True,
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ],
                    "error": None,
                },
                "error": None,
            },
            {
                "ok": True,
                "result": {
                    "ok": True,
                    "found": True,
                    "entity": {"id": "lora", "type": "Method"},
                    "relationships": [
                        {
                            "id": "rel_uses",
                            "evidence": [
                                {
                                    "paper_id": "lora_2021",
                                    "chunk_id": "lora_2021_chunk_002",
                                }
                            ],
                        }
                    ],
                    "error": None,
                },
                "error": None,
            },
        ]
    )


def _synthesis_citing(*references: str) -> SynthesisResult:
    return SynthesisResult(
        methods=["Low-rank adaptation"],
        agreements=["LoRA reduces trainable parameters"],
        contradictions=[],
        limitations=[],
        evidence_references=list(references),
    )


def test_synthesizer_prompt_is_loaded_beside_the_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = default_synthesizer_prompt_path()

    assert path.is_absolute()
    assert path.name == "synthesizer.txt"
    assert path.parent.name == "prompts"
    prompt = load_synthesizer_prompt()
    assert '"evidence_references"' in prompt
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert model.inputs[1]["instructions"] == prompt


def test_missing_synthesizer_prompt_fails_without_leaking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    missing = tmp_path / "missing-synthesizer.txt"
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS],
        executor,
        synthesizer_prompt_path=missing,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Synthesis failed"
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]
    assert secret not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Research graph synthesis failed" in caplog.text
    empty = tmp_path / "empty-synthesizer.txt"
    empty.write_text("  \n", encoding="utf-8")
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        synthesizer_prompt_path=empty,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Synthesis failed"
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_valid_citation_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = _synthesis_citing("lora_2021")
    graph, _ = _graph(monkeypatch, [_PLAN, synthesis, *_research_tail("lora_2021")], _cited_executor())

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["synthesis"]["evidence_references"] == ["lora_2021"]


def test_fabricated_citation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = _synthesis_citing("not_a_real_chunk")
    executor = _cited_executor()
    graph, _ = _graph(monkeypatch, [_PLAN, synthesis], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Invalid evidence reference"
    assert result.get("synthesis") is None
    assert len(result["evidence"]) == 3
    assert "not_a_real_chunk" not in str(result)
    relationship_only = _synthesis_citing("rel_uses")
    graph, _ = _graph(monkeypatch, [_PLAN, relationship_only], _cited_executor())

    rejected = graph.invoke({"question": _QUESTION})

    assert rejected["error"] == "Invalid evidence reference"
    assert rejected.get("synthesis") is None


def test_multiple_valid_citations_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = _synthesis_citing("lora_2021", "lora_2021_chunk_001", "lora_2021_chunk_002")
    graph, _ = _graph(monkeypatch, [_PLAN, synthesis, *_research_tail("lora_2021")], _cited_executor())

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["synthesis"]["evidence_references"] == [
        "lora_2021",
        "lora_2021_chunk_001",
        "lora_2021_chunk_002",
    ]


def _retrieval_envelope(evidence: Any, *, ok: bool = True, found: bool = True) -> dict[str, Any]:
    return {
        "tool": "retrieve_evidence",
        "ok": ok,
        "result": {"ok": ok, "found": found, "evidence": evidence, "error": None},
        "error": None,
    }


def _hit_chunk(**overrides: Any) -> dict[str, Any]:
    hit = {
        "chunk_id": "lora_2021_chunk_001",
        "paper_id": "lora_2021",
        "paper_title": "LoRA: Low-Rank Adaptation",
        "page_start": 1,
        "page_end": 2,
        "section": "method",
        "text": "We propose low-rank adaptation.",
        "score": 0.42,
        "retrieval_method": "hybrid_rrf",
    }
    hit.update(overrides)
    return hit


def test_extract_keeps_retrieval_provenance_and_leaves_envelopes_unchanged() -> None:
    hit = _hit_chunk()
    papers = {
        "tool": "search_papers",
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "papers": [{"id": "lora_2021", "title": "LoRA: Low-Rank Adaptation"}],
            "error": None,
        },
        "error": None,
    }
    evidence = [_retrieval_envelope([hit]), papers]
    metadata = track_round_metadata(evidence, "LoRA", 1)

    extracted = extract_evidence_records(evidence, metadata)

    assert evidence[0]["result"]["evidence"][0] is hit
    assert "query" not in hit
    assert set(evidence[0]) == {"tool", "ok", "result", "error"}
    assert metadata == [{"query": "LoRA", "round": 1}, {"query": "LoRA", "round": 1}]
    assert extracted["chunks"] == [
        {
            "chunk_id": "lora_2021_chunk_001",
            "paper_id": "lora_2021",
            "text": "We propose low-rank adaptation.",
            "query": "LoRA",
            "round": 1,
            "paper_title": "LoRA: Low-Rank Adaptation",
            "page_start": 1,
            "page_end": 2,
            "section": "method",
            "score": 0.42,
            "retrieval_method": "hybrid_rrf",
        }
    ]
    assert extracted["graph_quotes"] == []
    assert [chunk["chunk_id"] for chunk in extracted["chunks"]] == ["lora_2021_chunk_001"]


def test_extract_rejects_empty_hits_failures_and_relationship_ids() -> None:
    evidence = [
        _retrieval_envelope(None, found=False),
        _retrieval_envelope([{"chunk_id": "lora_2021_chunk_001", "paper_id": "lora_2021", "text": "  "}]),
        _retrieval_envelope([_hit_chunk()], ok=False),
        {
            "tool": "query_research_graph",
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "relationships": [
                    {
                        "id": "rel_uses",
                        "evidence": [
                            {
                                "paper_id": "lora_2021",
                                "chunk_id": "lora_2021_chunk_002",
                                "quote": "We introduce low-rank adaptation.",
                                "page_start": 3,
                                "page_end": 4,
                                "role": "general",
                            },
                            {"paper_id": "lora_2021", "chunk_id": "missing_quote", "quote": " "},
                        ],
                    }
                ],
            },
            "error": None,
        },
    ]
    metadata = track_round_metadata(evidence, "QLoRA", 2)

    extracted = extract_evidence_records(evidence, metadata)

    assert extracted["chunks"] == []
    assert extracted["graph_quotes"] == [
        {
            "chunk_id": "lora_2021_chunk_002",
            "paper_id": "lora_2021",
            "quote": "We introduce low-rank adaptation.",
            "query": "QLoRA",
            "round": 2,
            "relationship_id": "rel_uses",
            "page_start": 3,
            "page_end": 4,
            "role": "general",
        }
    ]
    assert extracted["graph_quotes"][0]["chunk_id"] != "rel_uses"


def test_dedupe_chunks_keeps_the_first_query_and_round() -> None:
    first = {
        "chunk_id": "lora_2021_chunk_001",
        "paper_id": "lora_2021",
        "text": "We propose low-rank adaptation.",
        "query": "LoRA",
        "round": 1,
    }
    duplicate = {
        "chunk_id": "lora_2021_chunk_001",
        "paper_id": "other_paper",
        "text": "A later copy.",
        "query": "QLoRA",
        "round": 2,
    }
    second = {
        "chunk_id": "qlora_2023_chunk_001",
        "paper_id": "qlora_2023",
        "text": "QLoRA quantizes the base model.",
        "query": "QLoRA",
        "round": 2,
    }

    kept = dedupe_chunks([first, duplicate, second])

    assert kept == [first, second]
    assert kept[0] is first


def test_assess_required_evidence_uses_tokens_of_at_least_four_characters() -> None:
    chunks = [
        {
            "chunk_id": "lora_2021_chunk_001",
            "text": "We propose low-rank adaptation.",
        }
    ]
    quotes = [
        {
            "chunk_id": "lora_2021_chunk_002",
            "quote": "Quantized models use QLoRA.",
            "relationship_id": "rel_uses",
        }
    ]

    assessment = assess_required_evidence(
        ["  low-rank adaptation  ", "QLoRA quantization", "   ", "an unrelated dataset"],
        chunks,
        quotes,
        rounds_completed=1,
    )

    assert assessment["covered"] == [
        {
            "requirement": "  low-rank adaptation  ",
            "chunk_ids": ["lora_2021_chunk_001"],
        },
        {
            "requirement": "QLoRA quantization",
            "chunk_ids": ["lora_2021_chunk_002"],
        },
    ]
    assert assessment["missing"] == ["   ", "an unrelated dataset"]
    assert assessment["sufficient"] is False
    assert assessment["rounds_completed"] == 1
    assert "rel_uses" not in str(assessment["covered"])


def test_quote_only_match_is_not_sufficient_without_a_retrieval_chunk() -> None:
    assessment = assess_required_evidence(
        ["low-rank adaptation"],
        [],
        [{"chunk_id": "lora_2021_chunk_002", "quote": "We introduce low-rank adaptation."}],
        rounds_completed=1,
    )

    assert assessment["covered"][0]["chunk_ids"] == ["lora_2021_chunk_002"]
    assert assessment["sufficient"] is False


def test_assessment_is_sufficient_when_every_requirement_matches_a_chunk() -> None:
    assessment = assess_required_evidence(
        ["low-rank adaptation"],
        [{"chunk_id": "lora_2021_chunk_001", "text": "We propose low-rank adaptation."}],
        rounds_completed=2,
    )

    assert assessment["sufficient"] is True
    assert assessment["missing"] == []
    assert assessment["rounds_completed"] == 2


def test_short_tokens_do_not_cover_a_requirement() -> None:
    assessment = assess_required_evidence(
        ["a to"],
        [{"chunk_id": "lora_2021_chunk_001", "text": "a to"}],
        rounds_completed=1,
    )

    assert assessment["covered"] == []
    assert assessment["missing"] == ["a to"]
    assert assessment["sufficient"] is False


def test_refinement_queries_drop_blanks_priors_and_duplicates() -> None:
    queries = refinement_queries(
        ["  QLoRA  ", "qlora", "LoRA", "   ", "quantization bits"],
        [" LoRA ", "existing query"],
    )

    assert queries == ["QLoRA", "quantization bits"]


def _research_plan(*requirements: str, queries: tuple[str, ...] = ("LoRA",)) -> ResearchPlan:
    return ResearchPlan(
        subquestions=["How does LoRA compare with QLoRA?"],
        search_queries=list(queries),
        required_evidence=list(requirements),
    )


def _ok(result: dict[str, Any]) -> dict[str, Any]:
    payload = {"ok": True, "found": True, "error": None}
    payload.update(result)
    return {"ok": True, "result": payload, "error": None}


def _miss() -> dict[str, Any]:
    return {"ok": True, "result": {"ok": True, "found": False, "error": None}, "error": None}


def test_round_one_sufficient_skips_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation")
    executor = SequenceExecutor(
        [
            _ok({"papers": [{"id": "lora_2021"}]}),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ]
                }
            ),
            _miss(),
        ]
    )
    graph, model = _graph(
        monkeypatch,
        [plan, _synthesis_citing("lora_2021_chunk_001"), *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["round"] == 1
    assert result["queries_run"] == ["LoRA"]
    assert result["assessment"]["sufficient"] is True
    assert result["synthesis"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert [name for name, _arguments in executor.calls] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    ]
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]
    assert all("query" not in item for item in result["evidence"])


def test_round_two_sufficient_keeps_both_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation", "quantization details")
    executor = SequenceExecutor(
        [
            _ok({"papers": [{"id": "lora_2021"}]}),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ]
                }
            ),
            _miss(),
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "qlora_2023",
                            "chunk_id": "qlora_2023_chunk_001",
                            "text": "QLoRA reports quantization details.",
                        }
                    ]
                }
            ),
            _miss(),
        ]
    )
    graph, model = _graph(
        monkeypatch,
        [
            plan,
            _synthesis_citing("lora_2021_chunk_001", "qlora_2023_chunk_001"),
            *_research_tail("lora_2021_chunk_001"),
        ],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["plan"] == plan.model_dump()
    assert result["round"] == 2
    assert result["queries_run"] == ["LoRA", "quantization details"]
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("retrieve_evidence", {"question": "LoRA"}),
        ("query_research_graph", {"entity": "LoRA"}),
        ("search_papers", {"query": "quantization details"}),
        ("retrieve_evidence", {"question": "quantization details"}),
        ("query_research_graph", {"entity": "quantization details"}),
    ]
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    ] * 2
    assert [item["round"] for item in result["evidence_metadata"]] == [1, 1, 1, 2, 2, 2]
    assert result["synthesis"]["evidence_references"] == [
        "lora_2021_chunk_001",
        "qlora_2023_chunk_001",
    ]
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]


def test_both_rounds_insufficient_does_not_synthesize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("dataset comparison")
    executor = RecordingExecutor(
        _ok({"evidence": [{"paper_id": "lora_2021", "chunk_id": "c1", "text": "unrelated topic"}]})
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None and result["stop_reason"] == "evidence_unresolved"
    assert result["round"] == 2
    assert result["queries_run"] == ["LoRA", "dataset comparison"]
    assert len(result["evidence"]) == 9
    assert len(executor.calls) == 9
    assert executor.calls[6] == ("search_papers", {"query": _QUESTION})
    assert result.get("synthesis") is None
    assert result["assessment"]["sufficient"] is False
    assert model.schemas == [ResearchPlan]


def test_no_novel_query_abstains_without_repeating_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("LoRA")
    executor = RecordingExecutor(
        _ok({"evidence": [{"paper_id": "lora_2021", "chunk_id": "c1", "text": "unrelated topic"}]})
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None and result["stop_reason"] == "evidence_unresolved"
    assert result["round"] == 1
    assert executor.calls[:3] == [
        ("search_papers", {"query": "LoRA"}),
        ("retrieve_evidence", {"question": "LoRA"}),
        ("query_research_graph", {"entity": "LoRA"}),
    ]
    assert len(executor.calls) == 6
    assert all("LoRA" not in arguments.values() for _name, arguments in executor.calls[3:])
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_round_one_tool_failure_skips_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation", queries=("LoRA", "QLoRA"))
    executor = SequenceExecutor(
        [
            {"ok": False, "result": None, "error": "Tool is not configured"},
            _ok({"papers": [{"id": "qlora_2023"}]}),
        ]
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert executor.calls == [("search_papers", {"query": "LoRA"})]
    assert result["evidence"] == [
        {
            "tool": "search_papers",
            "ok": False,
            "result": None,
            "error": "Tool is not configured",
        }
    ]
    assert result["evidence_metadata"] == [{"query": "LoRA", "round": 1}]
    assert result["chunks"] == []
    assert result.get("synthesis") is None
    assert result.get("assessment") is None
    assert model.schemas == [ResearchPlan]


def test_round_two_tool_failure_keeps_round_one_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation", "quantization details")
    executor = SequenceExecutor(
        [
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ]
                }
            ),
            _miss(),
            {"ok": False, "result": None, "error": "Tool is not configured"},
            _ok({"papers": [{"id": "should-not-run"}]}),
        ]
    )
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Evidence gathering failed"
    assert result["round"] == 2
    assert [item["tool"] for item in result["evidence"]] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
        "search_papers",
    ]
    assert result["evidence"][-1]["ok"] is False
    assert result["chunks"] == [
        {
            "chunk_id": "lora_2021_chunk_001",
            "paper_id": "lora_2021",
            "text": "We propose low-rank adaptation.",
            "query": "LoRA",
            "round": 1,
        }
    ]
    assert executor.calls[-1] == ("search_papers", {"query": "quantization details"})
    assert len(executor.calls) == 4
    assert result.get("synthesis") is None
    assert model.schemas == [ResearchPlan]


def test_duplicate_chunk_keeps_first_round_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation", "quantization details")
    executor = SequenceExecutor(
        [
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ]
                }
            ),
            _miss(),
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "other_paper",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "Later quantization details.",
                        },
                        {
                            "paper_id": "qlora_2023",
                            "chunk_id": "qlora_2023_chunk_001",
                            "text": "QLoRA quantization details.",
                        },
                    ]
                }
            ),
            _miss(),
        ]
    )
    graph, _ = _graph(
        monkeypatch,
        [plan, _synthesis_citing("qlora_2023_chunk_001"), *_research_tail("qlora_2023_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["chunks"] == [
        {
            "chunk_id": "lora_2021_chunk_001",
            "paper_id": "lora_2021",
            "text": "We propose low-rank adaptation.",
            "query": "LoRA",
            "round": 1,
        },
        {
            "chunk_id": "qlora_2023_chunk_001",
            "paper_id": "qlora_2023",
            "text": "QLoRA quantization details.",
            "query": "quantization details",
            "round": 2,
        },
    ]


def test_multiple_hits_share_the_envelope_query_and_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation")
    executor = SequenceExecutor(
        [
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        },
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_002",
                            "text": "Low-rank adaptation freezes the base weights.",
                        },
                    ]
                }
            ),
            _miss(),
        ]
    )
    graph, _ = _graph(
        monkeypatch,
        [plan, _synthesis_citing("lora_2021_chunk_001"), *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert len(result["evidence_metadata"]) == len(result["evidence"]) == 3
    assert [(item["query"], item["round"]) for item in result["chunks"]] == [
        ("LoRA", 1),
        ("LoRA", 1),
    ]
    assert result["evidence_metadata"][1] == {"query": "LoRA", "round": 1}
    assert "query" not in result["evidence"][1]


def test_fabricated_citation_after_refinement_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _research_plan("low-rank adaptation", "quantization details")
    executor = SequenceExecutor(
        [
            _ok({"papers": [{"id": "lora_2021"}]}),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "lora_2021",
                            "chunk_id": "lora_2021_chunk_001",
                            "text": "We propose low-rank adaptation.",
                        }
                    ]
                }
            ),
            _miss(),
            _miss(),
            _ok(
                {
                    "evidence": [
                        {
                            "paper_id": "qlora_2023",
                            "chunk_id": "qlora_2023_chunk_001",
                            "text": "Reported quantization details.",
                        }
                    ]
                }
            ),
            _miss(),
        ]
    )
    graph, _ = _graph(monkeypatch, [plan, _synthesis_citing("not_a_real_chunk")], executor)

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Invalid evidence reference"
    assert result.get("synthesis") is None
    assert len(result["evidence"]) == 6
    assert result["round"] == 2
    assert "not_a_real_chunk" not in str(result)


def _live_executor() -> ToolExecutor:
    return ToolExecutor(
        ToolDependencies(
            retrieval_facade=FakeRetrievalFacade([_hit()]),
            graph_repository=FakeGraphRepository(),
        )
    )
