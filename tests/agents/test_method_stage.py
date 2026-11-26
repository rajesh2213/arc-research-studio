"""B6: the method-development engine as a bounded research-graph stage.

The model is scripted and retrieval is a fake facade. Observations come from a registered in-process simulation of
the run's own computation. Selecting the law that simulator implements exercises the integration; it is not a
discovery, and nothing here is evidence about measurements.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any

import pytest
from pydantic import ValidationError

import agents.method_stage as method_stage
from agents.method_development import CapabilityUnavailable, MethodBudget, verify_record
from agents.method_stage import DEFAULT_METHOD_BUDGET, MethodStageConfig, SeedingResult, StageInputs, verify_stage
from agents.research_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    MemoryCheckpointStore,
    checkpoint_fingerprint,
    decisions_from_checkpoint,
    resume_research,
    validate_checkpoint,
)
from agents.research_graph import build_research_graph
from agents.research_schemas import (
    CritiqueBaseline,
    CritiqueWeakness,
    EquationSymbol,
    GapEvidence,
    Hypothesis,
    HypothesisEquation,
    HypothesisVariables,
    PhysicsComputationPlan,
    ResearchCritique,
    ResearchGap,
)
from agents.research_task_planner import partial_task_plan
from science.expression_candidates import ExpressionModelCapability
from science.expression_seeding import ExpressionSeeding
from science.independent_validation import canonical_fingerprint
from tests.agents.test_research_graph import FakeStructuredModel
from tests.science.test_physics_research_workflow import (
    _PLAN,
    _REFERENCE,
    _SYNTHESIS,
    _computation_plan,
    _executor,
    _hypothesis as _projectile_hypothesis,
)

_QUESTION = "How does a constant jerk shape position over four seconds?"
_UNITS = {"x0": "m", "v0": "m/s", "a0": "m/s^2", "jerk": "m/s^3", "duration": "s", "sample_count": "1"}
_CUBIC = "x = x0 + v0*t + a0*t^2/2 + jerk*t^3/6"
_SYMBOLS = [
    EquationSymbol(symbol=name, definition=text)
    for name, text in (
        ("x", "position"),
        ("t", "time"),
        ("x0", "initial position"),
        ("v0", "initial velocity"),
        ("a0", "initial acceleration"),
        ("jerk", "constant jerk"),
    )
]


def _hypothesis(expression: str | None = _CUBIC) -> Hypothesis:
    return Hypothesis(
        hypothesis="Under constant jerk, position follows the cubic closed form.",
        motivation="The retrieved passage describes motion with constant jerk.",
        proposed_method="simulate_constant_jerk",
        variables=HypothesisVariables(
            independent=["jerk", "duration"],
            dependent=["position", "velocity", "acceleration"],
            controlled=["x0", "v0", "a0", "sample_count"],
        ),
        assumptions=["Jerk is constant."],
        equation=HypothesisEquation(expression=expression, symbols=_SYMBOLS) if expression else None,
        predictions=["Position at four seconds matches the cubic closed form."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=[_REFERENCE],
    )


def _jerk_plan(**change: Any) -> PhysicsComputationPlan:
    values: dict[str, Any] = {"x0": 1.0, "v0": 2.0, "a0": 0.5, "jerk": 0.3, "duration": 4.0, "sample_count": 41}
    values.update(change)
    settings = [{"name": name, "value": value, "unit": _UNITS[name]} for name, value in values.items()]
    return PhysicsComputationPlan(operation="simulate_constant_jerk", planned_settings=settings)


def _critique() -> ResearchCritique:
    return ResearchCritique(
        weaknesses=[
            CritiqueWeakness(
                issue="Jerk is assumed constant without retrieved support.",
                severity="potential",
                why_it_matters="A varying jerk changes the position curve.",
            )
        ],
        counterexamples=[],
        missing_baselines=[CritiqueBaseline(baseline="A constant-acceleration model", reason="It is the simpler rival.")],
        proposed_tests=[],
    )


def _outputs(hypothesis: Hypothesis, plan: PhysicsComputationPlan | None) -> list[Any]:
    return [
        _PLAN,
        _SYNTHESIS,
        ResearchGap(
            gap="The retrieved passage does not give positions at fixed times.",
            evidence=[
                GapEvidence(
                    paper_id=_REFERENCE,
                    finding="The passage describes the motion qualitatively.",
                    how_it_supports_gap="It gives no positions.",
                )
            ],
            why_unsolved="The retrieved material contains no worked trajectory.",
        ),
        hypothesis,
        _critique(),
        partial_task_plan(_QUESTION, _REFERENCE),
        *([plan] if plan is not None else []),
    ]


def _config(**change: Any) -> MethodStageConfig:
    fields: dict[str, Any] = {"capability": ExpressionModelCapability(), "seeding": ExpressionSeeding()}
    fields.update(change)
    return MethodStageConfig(**fields)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    outputs: list[Any],
    *,
    config: MethodStageConfig | None = None,
    state: dict[str, Any] | None = None,
    physics_computation: bool = True,
    **graph: Any,
) -> dict[str, Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from tests.agents.execution_authorization import execution_grant

    from science.physics_workflow import graph_computation_kwargs

    compiled = build_research_graph(
        FakeStructuredModel(outputs),
        _executor(),
        evidence_judgement=False,
        method_development=config,
        **graph_computation_kwargs(physics=physics_computation),
        **execution_grant(_QUESTION, graph.get("run_id"), "computation", "method_development"),
        **graph,
    )
    return compiled.invoke({"question": _QUESTION, **(state or {})})


def _jerk(monkeypatch: pytest.MonkeyPatch, expression: str | None = _CUBIC, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("config", _config())
    return _run(monkeypatch, _outputs(_hypothesis(expression), _jerk_plan()), **kwargs)


def _caller(form: str, *parameters: str, why: str = "Supplied by the caller.") -> dict[str, Any]:
    return {"payload": {"form": form, "parameters": list(parameters)}, "rationale": why}


def _by_id(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["candidate_id"]: item for item in record["candidates"]}


                                                                              


def test_the_graph_runs_the_engine_on_a_hypothesis_seed_and_selects_it_within_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _jerk(monkeypatch)
    assert result["error"] is None and result["status"] == "completed"
    stage = result["method_development"]
    assert stage["status"] == "completed" and stage["reason"] is None and verify_stage(stage) == []
    record = stage["record"]
    assert verify_record(record) == [] and stage["outcome"] == record["outcome"] == "candidate_selected"

    seed = next(item for item in record["candidates"] if item["origin"] == "hypothesis_seed")
    assert seed["payload"] == {"form": "x0 + v0*t + a0*t^2/2 + jerk*t^3/6", "parameters": ["a0", "jerk", "v0", "x0"]}
    assert seed["source"]["kind"] == "hypothesis" and seed["source"]["reference"] == "hypothesis-1"
    assert record["selection"]["candidate_id"] == seed["candidate_id"]
    parameters = record["evaluations"][seed["candidate_id"]]["artifacts"]["parameters"]
    assert parameters == pytest.approx({"x0": 1.0, "v0": 2.0, "a0": 0.5, "jerk": 0.3}, abs=1e-9)

    problem = record["problem"]
    assert problem["question"] == _QUESTION and problem["domain"] == "physics"
    assert problem["assumptions"] == ["Jerk is constant."]
    assert problem["constraints"] == ["Critique (potential): Jerk is assumed constant without retrieved support."]
    kinds = [ref["kind"] for ref in problem["evidence"]]
    assert kinds == ["hypothesis", "critique", "retrieved_evidence", "computation"]
    assert problem["budget"] == DEFAULT_METHOD_BUDGET.model_dump() == stage["budget"]
    assert problem["domain_inputs"]["request"] == {
        key: value for key, value in result["physics"]["computation_request"].items() if key != "request_id"
    }
    assert record["experiment_executed"] is False and record["established"] is False and record["validated"] is False
    assert result["physics"]["experiment_execution_budget"] == 0


def test_a_tie_between_equally_good_candidates_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds = [
        _caller("c0 + c1*t + c2*t^2 + c3*t^3", "c0", "c1", "c2", "c3"),
        _caller("c0 + c1*(t + 1) + c2*t^2 + c3*t^3", "c0", "c1", "c2", "c3"),
    ]
    result = _jerk(monkeypatch, None, state={"method_seeds": seeds})
    stage = result["method_development"]
    assert stage["outcome"] == "tied" and len(stage["record"]["selection"]["tied"]) == 2
    section = result["decision_report"]["method_development"]
    assert section["outcome"] == "tied" and "none is preferred" in section["outcome_meaning"]


def test_no_qualifying_candidate_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(budget=MethodBudget(max_candidates=2, max_revisions=0, max_depth=0))
    result = _jerk(monkeypatch, "x = x0 + v0*t", config=config)
    stage = result["method_development"]
    assert stage["outcome"] == "no_candidate_met_criteria" and stage["record"]["selection"]["candidate_id"] is None
    assert result["decision_report"]["method_development"]["failures"]


class _RejectingSeeding(ExpressionSeeding):
    def seed(self, inputs: StageInputs) -> SeedingResult:
        result = super().seed(inputs)
        framing = result.framing.model_copy(update={"domain_inputs": {**result.framing.domain_inputs, "max_terms": 99}})
        return SeedingResult(supported=True, framing=framing, seeds=result.seeds)


class _UnavailableCapability(ExpressionModelCapability):
    def observations(self, problem: Any) -> Any:
        raise CapabilityUnavailable("the instrument is offline")


def test_rejected_and_blocked_runs_propagate_without_evaluating_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    rejected = _jerk(monkeypatch, config=_config(seeding=_RejectingSeeding()))["method_development"]
    assert rejected["outcome"] == "rejected" and rejected["record"]["evaluations"] == {}
    assert any("max_terms" in text for text in rejected["record"]["problem_issues"])

    blocked = _jerk(monkeypatch, config=_config(capability=_UnavailableCapability()))
    stage = blocked["method_development"]
    assert stage["outcome"] == "blocked" and stage["record"]["evaluations"] == {}
    assert all(item["status"] == "blocked" for item in stage["record"]["candidates"])
    assert blocked["status"] == "completed" and blocked["error"] is None


                                                                              


def test_an_unsupported_operation_is_unavailable_and_leaves_the_run_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    def outputs() -> list[Any]:
        return [
            *_outputs(_projectile_hypothesis(), None)[:3],
            _projectile_hypothesis(),
            _critique(),
            partial_task_plan(_QUESTION, _REFERENCE),
            _computation_plan(),
        ]

    plain = _run(monkeypatch, outputs())
    staged = _run(monkeypatch, outputs(), config=_config())
    stage = staged["method_development"]
    assert stage["status"] == "unavailable" and stage["reason"] == "unsupported_operation" and stage["record"] is None
    assert stage["seeding"]["needs"] and verify_stage(stage) == []
    assert staged["hypotheses"] == plain["hypotheses"] and staged["research_report"] == plain["research_report"]
    assert staged["physics"] == plain["physics"] and staged["status"] == plain["status"] == "completed"


def test_without_a_computation_the_stage_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, _outputs(_hypothesis(), None), config=_config(), physics_computation=False)
    assert result["method_development"]["reason"] == "no_computation" and result["status"] == "completed"


class _BrokenSeeding(ExpressionSeeding):
    def seed(self, inputs: StageInputs) -> SeedingResult:
        raise RuntimeError("adapter bug")


class _BadFraming(ExpressionSeeding):
    def seed(self, inputs: StageInputs) -> SeedingResult:
        result = super().seed(inputs)
        framing = result.framing.model_copy(update={"required_evidence": ["simulated_performance", "simulated_performance"]})
        return SeedingResult(supported=True, framing=framing, seeds=result.seeds)


def test_a_failing_adapter_or_framing_is_reported_and_the_run_still_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _jerk(monkeypatch, config=_config(seeding=_BrokenSeeding()))
    assert failed["method_development"]["reason"] == "stage_failed" and failed["status"] == "completed" and failed["error"] is None
    assert failed["decision_records"]["status"] == "decided"
    invalid = _jerk(monkeypatch, config=_config(seeding=_BadFraming()))["method_development"]
    assert invalid["reason"] == "invalid_problem" and invalid["issues"] and invalid["record"] is None


def test_without_a_proposed_hypothesis_there_is_nothing_to_seed() -> None:
    stage = method_stage.run_method_stage({"question": _QUESTION, "hypotheses": []}, _config())
    assert stage["status"] == "unavailable" and stage["reason"] == "no_proposed_hypothesis" and verify_stage(stage) == []


def test_with_no_seed_the_engine_is_not_called_and_the_gap_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("develop_methods must not run without seeds")

    monkeypatch.setattr(method_stage, "develop_methods", never)
    result = _jerk(monkeypatch, None)
    stage = result["method_development"]
    assert stage["status"] == "unavailable" and stage["reason"] == "no_candidate_seeds" and stage["record"] is None
    sources = {item["source"]: item["reason"] for item in stage["seeding"]["unconverted"]}
    assert "states no equation" in sources["hypothesis-1"]
    assert "free text" in sources["critique.missing_baselines[0]"]
    assert result["hypotheses"][0]["record"]["hypothesis"].startswith("Under constant jerk")
    lines = result["decision_report"]["lines"]
    assert any("no_candidate_seeds" in line for line in lines) and any("Not converted: hypothesis-1" in line for line in lines)


def test_invalid_hypothesis_seeds_are_rejected_before_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    evaluated: list[dict[str, Any]] = []
    original = ExpressionModelCapability.evaluate

    def spy(self: Any, problem: Any, candidate_id: str, payload: dict[str, Any], observations: Any) -> Any:
        evaluated.append(payload)
        return original(self, problem, candidate_id, payload, observations)

    monkeypatch.setattr(ExpressionModelCapability, "evaluate", spy)
    for expression, issue in (("x = x0 + v0*time", "not linear"), ("x = x0 + * t", "C1 grammar"), ("x = c0*exp(t)", "dimensionally invalid")):
        evaluated.clear()
        record = _jerk(monkeypatch, expression)["method_development"]["record"]
        [seed] = [item for item in record["candidates"] if item["origin"] == "hypothesis_seed"]
        assert seed["status"] == "invalid" and issue in seed["issues"][0]
        assert seed["candidate_id"] not in record["evaluations"] and seed["payload"] not in evaluated
        assert record["outcome"] == "no_candidate_met_criteria"


def test_origin_source_and_revision_lineage_stay_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds = [_caller("a + b*t", "a", "b", why="Linear motion."), {**_caller("c0", "c0"), "origin": "hypothesis"}, {"payload": "x"}]
    result = _jerk(monkeypatch, "x = x0 + v0*t + a0*t^2/2", state={"method_seeds": seeds})
    stage = result["method_development"]
    record = stage["record"]
    candidates = _by_id(record)
    origins = [item["origin"] for item in record["candidates"]]
    assert origins[:4] == ["baseline", "baseline", "hypothesis_seed", "caller_seed"]
    hypothesis_seed, caller_seed = candidates["cand-003"], candidates["cand-004"]
    assert hypothesis_seed["source"]["reference"] == "hypothesis-1"
    assert caller_seed["source"] == {"kind": "caller_seed", "reference": "method_seeds[0]", "fingerprint": caller_seed["source"]["fingerprint"]}
    assert caller_seed["status"] == "duplicate" and caller_seed["duplicate_of"] == "cand-002"
    revision = next(item for item in record["candidates"] if item["origin"] == "revision")
    assert revision["parent_id"] == "cand-003" and revision["depth"] == 1 and "source" not in revision
    assert record["selection"]["candidate_id"] == revision["candidate_id"]
    unconverted = {item["source"]: item["reason"] for item in stage["seeding"]["unconverted"]}
    assert "cannot claim another origin" in unconverted["method_seeds[1]"]
    assert "Not a candidate seed" in unconverted["method_seeds[2]"]

    tampered = copy.deepcopy(record)
    tampered["candidates"][3]["origin"] = "hypothesis_seed"
    assert any("cand-004" in problem for problem in verify_record(tampered))
    tampered = copy.deepcopy(record)
    tampered["candidates"][2]["source"]["reference"] = "hypothesis-9"
    assert any("cand-003" in problem for problem in verify_record(tampered))


                                                                               


def test_selection_is_not_treated_as_truth_about_the_question_or_hypothesis(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _jerk(monkeypatch, config=None)
    staged = _jerk(monkeypatch)
    assert staged["method_development"]["outcome"] == "candidate_selected"
    before, after = plain["decision_records"]["decisions"], staged["decision_records"]["decisions"]
    assert [item["subject"]["kind"] for item in after] == ["question", "hypothesis"]
    assert [item["outcome"] for item in after] == [item["outcome"] for item in before]
    assert after[0] == before[0]
    assert after[1]["checks"] == before[1]["checks"]
    [note] = [text for text in after[1]["limitations"] if text.startswith("Method development")]
    assert "outcome candidate_selected" in note and "not evidence that this hypothesis holds" in note
    assert staged["research_report"] == plain["research_report"]
    assert "method_development" not in plain["decision_report"] and "method_development" not in plain


def test_the_report_restates_the_whole_investigation(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _jerk(monkeypatch, "x = x0 + v0*t + a0*t^2/2")
    report = result["decision_report"]
    section = report["method_development"]
    record = result["method_development"]["record"]
    assert section["outcome"] == "candidate_selected" and section["record_fingerprint"] == record["record_fingerprint"]
    assert section["selection"]["basis"] and section["criteria"] == record["problem"]["success_criteria"]
    assert section["comparisons"] == record["comparisons"] and section["revisions"] == record["diagnoses"]
    assert section["failures"]["cand-003"] and section["uncertainty"]
    assert {item["reviewer_id"]: item["independence"] for item in section["reviewers"]} == {
        "least_squares_fit": "not_independent",
        "independent_evaluation": "partially_independent",
    }
    assert all(item["dependencies"] for item in section["reviewers"]) and section["generator_dependencies"]
    assert section["limitations"] == record["limitations"] and section["non_claims"] == record["non_claims"]
    assert section["experiment_executed"] is False and section["established"] is False
    lines = report["lines"]
    for fragment in ("Method development: candidate_selected", "Selection:", "Criterion: max_relative_error", "Compared", "Revision diag-001", "Reviewer least_squares_fit", "Non-claim:"):
        assert any(fragment in line for line in lines), fragment
    assert lines[-1] == report["non_claim"]


                                                                               


def _paused(monkeypatch: pytest.MonkeyPatch, store: MemoryCheckpointStore, **kwargs: Any) -> dict[str, Any]:
    return _jerk(monkeypatch, checkpoint_store=store, require_approval=True, run_id="run-b6gate0001", **kwargs)


def _approve(action_id: str, decision: str = "approved") -> dict[str, Any]:
    return {"action_id": action_id, "action_type": "experiment_execution", "decision": decision, "decision_id": f"decision-b6-{decision}"}


def test_a_paused_run_stores_the_stage_and_resumes_without_rerunning_it(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    paused = _paused(monkeypatch, store)
    assert paused["status"] == "paused" and paused["approval"]["status"] == "pending"
    stage = paused["method_development"]
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert stored.decision_evidence["method_development"] == stage

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("resume must not rerun method development")

    monkeypatch.setattr(method_stage, "develop_methods", never)
    resumed = resume_research(stored, store=store, decision=_approve(paused["approval"]["action_id"]))
    assert resumed["lifecycle"] == "limited" and resumed["action_executed"] is False
    assert resumed["method_development"] == stage
    section = resumed["decision_report"]["method_development"]
    assert section["record_fingerprint"] == stage["record"]["record_fingerprint"]
    assert len(section["candidates"]) == len(stage["record"]["candidates"])
    assert any("not evidence that this hypothesis holds" in text for text in resumed["decision_records"]["decisions"][1]["limitations"])

    terminal = next(item for (run, ckpt), item in store._items.items() if run == "run-b6gate0001" and ckpt != stored.checkpoint_id)
    assert terminal.decision_evidence["method_development"] == stage
    rebuilt = decisions_from_checkpoint(terminal)
    assert rebuilt == {"decision_records": resumed["decision_records"], "decision_report": resumed["decision_report"]}


def test_a_tampered_stage_makes_the_checkpoint_incompatible(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    paused = _paused(monkeypatch, store)
    payload = store.load(paused["run_id"], paused["saved_checkpoint_id"]).model_dump(mode="json")
    for edit in (
        lambda stage: stage["record"]["selection"].update(candidate_id="cand-001"),
        lambda stage: stage.update(established=True),
        lambda stage: stage["record"].update(validated=True),
    ):
        edited = copy.deepcopy(payload)
        edit(edited["decision_evidence"]["method_development"])
        edited["fingerprint"] = checkpoint_fingerprint(edited)
        with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
            validate_checkpoint(edited)

    stage = paused["method_development"]
    for key in ("experiment_executed", "established"):
        body = {name: value for name, value in stage.items() if name != "stage_fingerprint"}
        body[key] = True
        forged = {**body, "stage_fingerprint": canonical_fingerprint(body)}
        assert verify_stage(forged) == ["The stage claims an executed experiment or an established result."]


def test_checkpoints_without_the_stage_still_load_and_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    paused = _paused(monkeypatch, store, config=None)
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert "method_development" not in stored.decision_evidence and "method_development" not in paused
    resumed = resume_research(stored, store=store, decision=_approve(paused["approval"]["action_id"], "rejected"))
    assert resumed["lifecycle"] == "rejected" and "method_development" not in resumed
    assert "method_development" not in resumed["decision_report"]
    assert not any(text.startswith("Method development") for text in resumed["decision_records"]["decisions"][1]["limitations"])


def test_budgets_and_approval_gates_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        _config(budget={"max_candidates": 0, "max_revisions": 0, "max_depth": 0})
    with pytest.raises(ValidationError):
        _config(budget={"max_candidates": 51, "max_revisions": 0, "max_depth": 0})

    class _Elsewhere(ExpressionSeeding):
        domain = "computer_science"

    with pytest.raises(ValueError, match="does not match"):
        _config(seeding=_Elsewhere())
    with pytest.raises(ValueError, match="MethodStageConfig"):
        build_research_graph(FakeStructuredModel([]), _executor(), method_development=object())  # type: ignore[arg-type]

    small = MethodBudget(max_candidates=1, max_revisions=0, max_depth=0)
    store = MemoryCheckpointStore()
    paused = _paused(monkeypatch, store, config=_config(budget=small))
    stage = paused["method_development"]
    assert stage["budget"] == small.model_dump() and stage["record"]["budget_used"] == {"candidates": 1, "revisions": 0}
    assert paused["status"] == "paused" and paused["approval"]["action_type"] == "experiment_execution"
    assert paused["physics"]["experiment_execution_budget"] == 0 and paused["physics"]["experiment_executed"] is False
    spec = paused["specification_result"]["specification"]
    assert spec["approval"]["status"] == "pending" and spec["executed"] is False


def test_the_stage_glue_names_no_field() -> None:
    source = inspect.getsource(method_stage).lower()
    for term in ("sympy", "numpy", "expression", "polynomial", "kinematic", "trajectory", "sorting", "simulat", "jerk", "c1 grammar"):
        assert term not in source, term
