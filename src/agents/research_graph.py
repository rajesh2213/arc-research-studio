"""Bounded research workflow.

Plan, gather, assess, optionally gather once more, synthesize, assess claims,
infer one gap, validate one hypothesis, critique, build one task plan, refine
within the B4 budgets, then finish. An optional approval gate can pause before
a consequential action. The task plan does not run experiments.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.claim_evidence import CLAIM_ANALYSIS_FAILED, UNSUPPORTED_REFERENCE, assess_claims, uncertainty_summary
from agents.decision_inputs import decision_evidence, run_decisions
from agents.decision_record import DECISION_RECORD_VERSION
from agents.decision_report import render_decision_report
from agents.evidence_refinement import (
    assess_required_evidence,
    dedupe_chunks,
    extract_evidence_records,
    refinement_queries,
    track_round_metadata,
)
from agents.evidence_judgement import (
    EXECUTABLE_ACTIONS,
    JUDGEMENT_BASIS,
    EvidenceJudgement,
    judged_assessment,
    judgement_context,
    verify_judgement,
)
from agents.evidence_recovery import (
    EVIDENCE_UNRESOLVED,
    RECOVERY_KIND,
    acknowledge_contradictions,
    build_recovery_plan,
    inspected_sources,
    recovery_report,
    restore_recovery_state,
    run_recovery,
    searched_queries,
)
from agents.ari_evidence import build_research_synthesis, link_evidence_to_plan
from agents.ari_gaps import detect_knowledge_gaps
from agents.ari_planning import build_ari_plan, revise_ari_plan
from agents.prior_art import build_prior_art_inventory
from agents.method_proposal import propose_method
from agents.model_method_proposal import validate_model_method_proposal
from agents.method_stage import MethodStageConfig, run_method_stage, unavailable_stage
from agents.exp_lifecycle import run_experiment_lifecycle
from agents.iv_lifecycle import run_verification_iteration
from agents.nmd_critique import assess_candidate_readiness, assess_candidate_set
from agents.nmd_hypotheses import assess_hypothesis_set, build_hypothesis_candidate, empty_hypothesis_set
from agents.nmd_methods import construct_method_artifact
from agents.research_schemas import (
    Hypothesis,
    PhysicsComputationPlan,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from agents.research_checkpoint import (
    CHECKPOINT_INVALID,
    RESUME_UNSAFE,
    ApprovalRequest,
    create_checkpoint,
    evidence_review_approval,
    evidence_review_placeholder_plan,
    experiment_approval,
    lifecycle_for,
    validate_checkpoint,
)
from agents.research_refinement import REFINEMENT_FAILED, RefinementPolicy, limited_stop, run_refinement
from agents.research_task_planner import (
    DEPENDENCY_CYCLE,
    GAP_ID,
    HYPOTHESIS_ID,
    PLAN_INVALID,
    PLANNING_FAILED,
    PLANNING_LIMIT,
    UNKNOWN_DEPENDENCY,
    UNSUPPORTED_REFERENCE as TASK_UNSUPPORTED_REFERENCE,
    PlanningLimits,
    finalize_task_plan,
    sanitize_task_plan_payload,
    soften_task_plan_coverage,
    validate_research_task_plan,
)
from budget.errors import BudgetRefused
from providers.base import StructuredModel, model_identity_label
from safe_logging import log_handled_failure
from science.physics_workflow import (
    build_physics_report,
    physics_findings_for_critique,
    physics_operation,
    run_physics_stage,
)
from tools.executor import ToolExecutor

logger = logging.getLogger(__name__)

_PLANNING_FAILED = "Planning failed"
_EVIDENCE_FAILED = "Evidence gathering failed"
_SYNTHESIS_FAILED = "Synthesis failed"
_CLAIM_FAILED = CLAIM_ANALYSIS_FAILED
_GAP_FAILED = "Gap detection failed"
_HYPOTHESIS_FAILED = "Hypothesis is invalid"
_CRITIQUE_FAILED = "Critique failed"
_PHYSICS_FAILED = "Physics computation planning failed"
_INSUFFICIENT_EVIDENCE = "Insufficient evidence"
DUPLICATE_RESUME = "Duplicate resume"
_INVALID_REFERENCE = "Invalid evidence reference"
_UNSUPPORTED_REFERENCE = UNSUPPORTED_REFERENCE
_QUESTION_REQUIRED = "Question is required"
# Optional scholarly connectors: refusal/unknown must not abort gather→assess when
# core retrieval already succeeded (E2.2 / RT-02). Absence ≠ gathering failure.
_OPTIONAL_GATHER_TOOLS = frozenset(
    {
        "search_arxiv",
        "search_openalex",
        "resolve_doi",
        "federated_scholarly_search",
        # Knowledge-graph lookup needs a wired graph repository (often Postgres).
        # Local packaged UI may omit it; absence must not abort core BM25 gather.
        "query_research_graph",
    }
)
# Keep synthesizer prompts inside model context limits when corpora are dense.
_SYNTHESIS_MAX_CHUNKS = 24
_SYNTHESIS_MAX_CHARS = 1600
_GATHER_MAX_PASSAGES = 20
_GATHER_MAX_PASSAGE_CHARS = 2000
_PLANNER_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "planner.txt"
)
_SYNTHESIZER_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "synthesizer.txt"
)
_HYPOTHESIS_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "hypothesis_generator.txt"
)
_GAP_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "gap_detector.txt"
_CRITIC_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "critic.txt"
_TASK_PLAN_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "research_task_planner.txt"
)
_PHYSICS_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "physics_computation.txt"
_JUDGE_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "evidence_judge.txt"
_PLAN_ERRORS = frozenset(
    {
        PLANNING_FAILED,
        PLAN_INVALID,
        UNKNOWN_DEPENDENCY,
        DEPENDENCY_CYCLE,
        PLANNING_LIMIT,
        TASK_UNSUPPORTED_REFERENCE,
    }
)


_MAX_GATHER_ROUNDS = 2
BUDGET_EXHAUSTED = "budget_exhausted"
CANCELLED = "cancelled"
# A node's own outcome fields, replaced by the budget stop when the budget ran out during the node.
_OUTCOME_KEYS = frozenset({"error", "stop_reason", "research_stop_reason", "lifecycle", "status", "planning_status"})


class ResearchState(TypedDict, total=False):
    question: str
    problem_context: dict[str, Any] | None
    cost_mode_policy: dict[str, Any] | None
    plan: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    evidence_metadata: list[dict[str, Any]]
    gather_outcome: dict[str, Any] | None
    queries_run: list[str]
    chunks: list[dict[str, Any]]
    graph_quotes: list[dict[str, Any]]
    assessment: dict[str, Any] | None
    round: int
    synthesis: dict[str, Any] | None
    claims: list[dict[str, Any]]
    uncertainty: dict[str, Any] | None
    gaps: dict[str, Any] | None
    hypotheses: list[dict[str, Any]]
    rejected_candidates: list[dict[str, Any]]
    critique: dict[str, Any] | None
    research_task_plan: dict[str, Any] | None
    planning_status: str | None
    refinement_history: list[dict[str, Any]]
    refinement_rounds: int
    refinement_budget_used: dict[str, int]
    stop_reason: str | None
    research_stop_reason: str | None
    lifecycle: str | None
    run_id: str | None
    saved_checkpoint_id: str | None
    saved_checkpoint: dict[str, Any] | None
    approval: dict[str, Any] | None
    approval_request: dict[str, Any] | None
    interrupt_after_rounds: int | None
    status: str | None
    follow_up_executed: bool
    physics: dict[str, Any] | None
    specification_result: dict[str, Any] | None
    computation_result: dict[str, Any] | None
    evaluation_result: dict[str, Any] | None
    research_report: dict[str, Any] | None
    evidence_recovery: dict[str, Any] | None
    evidence_judgement: dict[str, Any] | None
    decision_records: dict[str, Any] | None
    decision_report: dict[str, Any] | None
    budget: dict[str, Any] | None
    budget_exhaustion: dict[str, Any] | None
    method_seeds: list[dict[str, Any]] | None
    method_preferences: dict[str, Any] | None
    method_development: dict[str, Any] | None
    resume_checkpoint: dict[str, Any] | None
    ari_plan: dict[str, Any] | None
    ari_plan_history: list[dict[str, Any]]
    ari_evidence: dict[str, Any] | None
    ari_synthesis: dict[str, Any] | None
    ari_gaps: dict[str, Any] | None
    prior_art: dict[str, Any] | None
    model_method_proposals: list[dict[str, Any]]
    validated_model_method_proposals: list[dict[str, Any]]
    nmd_hypotheses: dict[str, Any] | None
    nmd_methods: list[dict[str, Any]]
    nmd_assessments: dict[str, Any] | None
    exp_lifecycle: dict[str, Any] | None
    exp_design: dict[str, Any] | None
    exp_readiness: dict[str, Any] | None
    exp_evaluations: list[dict[str, Any]]
    exp_comparisons: list[dict[str, Any]]
    exp_reproducibility: list[dict[str, Any]]
    fixture_evaluation: dict[str, Any] | None
    existing_evidence_evaluation: dict[str, Any] | None
    iv_lifecycle: dict[str, Any] | None
    iv_verification: dict[str, Any] | None
    iv_counterexamples: dict[str, Any] | None
    iv_decision: dict[str, Any] | None
    iv_revision: dict[str, Any] | None
    iv_iteration_index: int
    iv_fingerprint_history: list[str]
    error: str | None


def default_planner_prompt_path() -> Path:
    """Path to ``planner.txt`` beside this package, independent of the working directory."""
    return _PLANNER_PROMPT_PATH


def load_planner_prompt(path: str | Path | None = None) -> str:
    """Read the planner prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _PLANNER_PROMPT_PATH, "Planner prompt")


def default_synthesizer_prompt_path() -> Path:
    """Path to ``synthesizer.txt`` beside this package, independent of the working directory."""
    return _SYNTHESIZER_PROMPT_PATH


def load_synthesizer_prompt(path: str | Path | None = None) -> str:
    """Read the synthesizer prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _SYNTHESIZER_PROMPT_PATH, "Synthesizer prompt")


def default_hypothesis_prompt_path() -> Path:
    """Path to ``hypothesis_generator.txt``, independent of the working directory."""
    return _HYPOTHESIS_PROMPT_PATH


def load_hypothesis_prompt(path: str | Path | None = None) -> str:
    """Read the hypothesis prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _HYPOTHESIS_PROMPT_PATH, "Hypothesis prompt")


def load_gap_prompt(path: str | Path | None = None) -> str:
    """Read the gap prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _GAP_PROMPT_PATH, "Gap prompt")


def load_critic_prompt(path: str | Path | None = None) -> str:
    """Read the critique prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _CRITIC_PROMPT_PATH, "Critique prompt")


def load_physics_prompt(path: str | Path | None = None) -> str:
    """Read the physics computation prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _PHYSICS_PROMPT_PATH, "Physics computation prompt")


def load_task_plan_prompt(path: str | Path | None = None) -> str:
    """Read the task-plan prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _TASK_PLAN_PROMPT_PATH, "Task plan prompt")


def load_evidence_judge_prompt(path: str | Path | None = None) -> str:
    """Read the evidence-judge prompt. Raises ``ValueError`` when the file is missing or empty."""
    return _load_prompt(path, _JUDGE_PROMPT_PATH, "Evidence judge prompt")


def validate_hypothesis(raw: Any, evidence: list[dict[str, Any]]) -> Hypothesis:
    """Validate a proposed hypothesis and its references.

    References must be paper or chunk ids from successful tool results in
    ``evidence``. This does not judge whether the hypothesis is true.
    """
    hypothesis = Hypothesis.model_validate(raw)
    cited = _citation_ids(evidence)
    if any(reference not in cited for reference in hypothesis.evidence_references):
        raise ValueError("Unsupported evidence reference")
    return hypothesis


def _load_prompt(path: str | Path | None, default: Path, label: str) -> str:
    prompt_path = default if path is None else Path(path)
    try:
        text = prompt_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{label} is unavailable") from exc
    if not text.strip():
        raise ValueError(f"{label} is empty")
    return text.strip()


def build_research_graph(
    adapter: StructuredModel,
    executor: ToolExecutor,
    *,
    planner_prompt_path: str | Path | None = None,
    synthesizer_prompt_path: str | Path | None = None,
    hypothesis_prompt_path: str | Path | None = None,
    gap_prompt_path: str | Path | None = None,
    critic_prompt_path: str | Path | None = None,
    task_plan_prompt_path: str | Path | None = None,
    physics_prompt_path: str | Path | None = None,
    evidence_judge_prompt_path: str | Path | None = None,
    evidence_judgement: bool = True,
    computation_domains: frozenset[str] | set[str] | None = None,
    operation_catalogs: dict[str, Any] | None = None,
    max_subquestions: int = 6,
    max_tasks: int = 8,
    max_dependency_depth: int = 4,
    max_planning_attempts: int = 3,
    max_refinement_rounds: int = 1,
    max_refinement_tasks: int = 2,
    max_task_attempts: int = 1,
    max_refinement_planning_attempts: int = 1,
    max_stalls: int = 1,
    max_candidates: int = 1,
    checkpoint_store: Any = None,
    require_approval: bool = False,
    run_id: str | None = None,
    persistence: Any = None,
    method_development: MethodStageConfig | None = None,
    events: Any = None,
    budget: Any = None,
    cancellation: Any = None,
    execution_authorizer: Any = None,
    authorization_journal: Any = None,
    explicit_authorization: Any = None,
    experiment_budget: int = 0,
    execution_authorized: bool = False,
    l1_live_execution_allowed: bool = False,
    l1_runner: Any = None,
    l1_specifications: list[dict[str, Any]] | None = None,
    execution_grant: dict[str, Any] | None = None,
    workspace_root: str | Path | None = None,
) -> CompiledStateGraph:
    """Compile one bounded research pass.

    Gather runs at most twice. With ``evidence_judgement`` (the default) each
    assessment asks the model what the retrieved passages establish for every
    required evidence item and which permitted action would help next; only
    quotes found in retrieved chunks count, so word overlap alone never
    satisfies a requirement. Without it, coverage is lexical overlap. If
    required evidence is still unresolved, a bounded recovery runs retrieval
    and source-inspection tasks under the refinement budget, re-judging after
    each, and either continues to synthesis or stops as limited with an
    unresolved evidence report; an interrupted recovery resumes from its
    checkpoint via ``resume_checkpoint``. After a valid synthesis the graph assesses
    claim evidence once, infers one gap, validates one hypothesis against
    retrieved ids, critiques that proposal, validates one task plan, and runs
    ready refinement tasks until an explicit stop. When approval is required,
    the run pauses after refinement and stores a checkpoint. Proposed tests and
    experiment specs are stored and not executed. The graph does not construct
    a model client. Persistence runs only when the caller passes an enabled
    persistence service. ``adapter`` is a ``providers.ModelProvider`` or anything
    with its ``with_structured_output(Schema).invoke(value)`` shape.

    With ``computation_domains`` and ``operation_catalogs`` (built by composition
    from enabled capability manifests) the hypothesis step sees the registered
    operations for those domains. After the task plan, a hypothesis that names
    one gets a template specification with a pending approval, one run of that
    operation audited against its closed-form reference, a bounded baseline
    evaluation, and a report. The experiment-execution budget stays zero. The
    graph does not select domains by build-time flags.

    With ``method_development`` a method-development stage runs once after the
    computation and before refinement. Its seeding adapter frames a problem from
    the run and converts typed seeds; the engine then works within the budget fixed
    in the config. The stage output is stored under ``method_development`` and in
    checkpoints, and reported beside the decisions; it never changes the research
    report, the hypotheses or the question decision's evidence.

    With ``events`` (``observability.RunEventRecorder``) every node reports its
    start and end, a pending approval, the decision record and the terminal
    lifecycle. Model and tool calls are reported by the provider and executor the
    caller attached to the same recorder; the graph does not attach them.

    With ``budget`` (``budget.manager.BudgetManager``) the model (a provider or
    ``providers.routing.RoutedModel``) and the executor must be gated by that same
    budget, and the registered-computation and method-development stages reserve
    a capability call before they run. The deadline is checked at every node
    boundary. Once the budget is exhausted the run stops with stop reason
    ``budget_exhausted`` (lifecycle ``limited``): completed work stays in the
    state, no further node runs, and ``finish`` produces the decision record and
    report as for any limited run, with ``budget`` holding the budget summary and
    ``budget_exhaustion`` the limit that was reached.

    ``cancellation`` is an object with a ``requested`` flag (``runtime.manager.Cancellation``).
    It is checked at the start of every node except ``finish``. A request accepted
    while a node is already inside a model or tool call lets that call finish;
    no later node is scheduled. The run then finishes ``limited`` with stop
    reason ``cancelled``. A budget stop discovered inside the node takes
    precedence over a request that arrived during that same node.
    """
    if method_development is not None and not isinstance(method_development, MethodStageConfig):
        raise ValueError("method_development must be a MethodStageConfig")
    if cancellation is not None and not isinstance(getattr(cancellation, "requested", None), bool):
        raise TypeError("cancellation must provide a boolean requested attribute")
    if budget is not None:
        if getattr(adapter, "budget", None) is not budget:
            raise ValueError("the model is not gated by the given budget; attach the budget to the provider or route through it")
        if getattr(executor, "budget", None) is not budget:
            raise ValueError("the tool executor is not gated by the given budget")
    enabled_domains = frozenset(computation_domains or ())
    catalogs = dict(operation_catalogs or {})
    model_identity = model_identity_label(adapter)

    def _decisions_and_report(state: dict[str, Any], *, status: str, lifecycle: str) -> dict[str, Any]:
        try:
            records = run_decisions(
                {**state, **({"run_id": run_id} if run_id is not None else {})},
                model_identity=model_identity,
                judge_enabled=evidence_judgement,
            )
        except (ValueError, KeyError, TypeError) as exc:
            records = {"version": DECISION_RECORD_VERSION, "status": "unavailable", "reason": type(exc).__name__, "decisions": []}
        report = state.get("research_report")
        stop = state.get("stop_reason") if isinstance(state.get("stop_reason"), str) else state.get("error")
        return {
            "decision_records": records,
            "decision_report": render_decision_report(
                records,
                status=status,
                lifecycle=lifecycle,
                stop_reason=stop if isinstance(stop, str) else None,
                research_report_fingerprint=report.get("report_fingerprint") if isinstance(report, dict) else None,
                method_development=state.get("method_development") if isinstance(state.get("method_development"), dict) else None,
            ),
        }

    def _reserve_capability(name: str, capability_class: str) -> Any:
        """A capability reservation, or None without a budget. Raises ``BudgetRefused``."""
        if budget is None:
            return None
        return budget.admit_capability_call(name, capability_class)

    def methods_node(state: ResearchState) -> dict[str, Any]:
        if state.get("error") or method_development is None:
            return {}
        try:
            reservation = _reserve_capability("method_development", "method_development")
        except BudgetRefused:
            return {}
        try:
            return {
                "method_development": run_method_stage(
                    dict(state),
                    method_development,
                    authorizer=execution_authorizer,
                    journal=authorization_journal,
                    explicit=explicit_authorization,
                    run_id=run_id,
                )
            }
        except Exception:
            log_handled_failure(logger, "Research graph method development failed")
            return {"method_development": unavailable_stage(method_development, "stage_failed")}
        finally:
            if reservation is not None:
                reservation.settle()

    def _operation_catalogs() -> dict[str, Any]:
        return catalogs

    def _persistence_enabled() -> bool:
        return persistence is not None and bool(getattr(persistence, "enabled", False))

    def _persistence_error() -> dict[str, Any]:
        return {
            "error": "persistence_unavailable",
            "lifecycle": "failed",
            "stop_reason": "persistence_unavailable",
            "status": "failed",
            "follow_up_executed": False,
        }

    def _call_persistence(action: Any) -> dict[str, Any] | None:
        if not _persistence_enabled():
            return None
        if run_id is None:
            return _persistence_error()
        try:
            action()
        except Exception as exc:
            from persistence.errors import PersistenceError

            if isinstance(exc, PersistenceError):
                return _persistence_error()
            raise
        return None
    refinement_policy = RefinementPolicy(
        max_rounds=max_refinement_rounds,
        max_tasks=max_refinement_tasks,
        max_task_attempts=max_task_attempts,
        max_planning_attempts=max_refinement_planning_attempts,
        max_stalls=max_stalls,
    )
    limits = PlanningLimits(
        max_subquestions=max_subquestions,
        max_tasks=max_tasks,
        max_dependency_depth=max_dependency_depth,
        max_attempts=max_planning_attempts,
    )

    candidate_limit = max_candidates if isinstance(max_candidates, int) and max_candidates >= 1 else 1

    def plan_node(state: ResearchState) -> dict[str, Any]:
        question = state.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"error": _QUESTION_REQUIRED}
        context = state.get("problem_context") if isinstance(state.get("problem_context"), dict) else {}
        try:
            instructions = load_planner_prompt(planner_prompt_path)
            raw = adapter.with_structured_output(ResearchPlan).invoke(
                {
                    "instructions": instructions,
                    "question": question.strip(),
                    "objective": context.get("objective"),
                    "scope": context.get("scope"),
                    "domain": context.get("domain"),
                    "assumptions": context.get("assumptions") or [],
                    "constraints": context.get("constraints") or [],
                    "success_criteria": context.get("success_criteria") or [],
                }
            )
            plan = ResearchPlan.model_validate(raw)
        except Exception:
            log_handled_failure(logger, "Research graph planning failed")
            return {"error": _PLANNING_FAILED}
        failure = _call_persistence(
            lambda: persistence.begin_run(
                run_id=run_id,
                question=question.strip(),
                configuration=persistence.run_configuration(
                    refinement_policy.model_dump(),
                    formalisation=context or None,
                ),
                stage="plan",
            )
        )
        if failure is not None:
            return failure
        dumped = plan.model_dump()
        ari_plan = build_ari_plan(
            dumped,
            question=question.strip(),
            formalisation=context or None,
            version=1,
        )
        return {
            "question": question.strip(),
            "problem_context": context or None,
            "plan": dumped,
            "ari_plan": ari_plan,
            "ari_plan_history": [],
            "round": 0,
            "error": None,
        }

    def gather_node(state: ResearchState) -> dict[str, Any]:
        plan = state.get("plan")
        completed = state.get("round") if isinstance(state.get("round"), int) else 0
        if isinstance(completed, bool) or completed >= _MAX_GATHER_ROUNDS:
            return {"error": _INSUFFICIENT_EVIDENCE}
        this_round = completed + 1
        queries = _queries_for_round(state, this_round)
        if not isinstance(plan, dict) or not queries:
            error = _EVIDENCE_FAILED if this_round == 1 else _INSUFFICIENT_EVIDENCE
            return {"error": error}

        prior_evidence = _list_field(state, "evidence")
        prior_metadata = _list_field(state, "evidence_metadata")
        prior_queries = [query for query in _list_field(state, "queries_run") if isinstance(query, str)]
        prior_chunks = _list_field(state, "chunks")
        prior_quotes = _list_field(state, "graph_quotes")
        envelopes: list[dict[str, Any]] = []
        metadata: list[dict[str, Any]] = []
        executed: list[str] = []
        failed = False
        try:
            for query in queries:
                if not isinstance(query, str):
                    envelopes.append(_failed_envelope("search_papers"))
                    metadata.extend(track_round_metadata([envelopes[-1]], "", this_round))
                    failed = True
                    break
                executed.append(query)
                tool_calls: list[tuple[str, dict[str, Any]]] = [
                    ("search_papers", {"query": query}),
                    ("retrieve_evidence", {"question": query}),
                    ("query_research_graph", {"entity": query}),
                ]
                # Optional scholarly connectors only when wired AND registered.
                # Missing registry entry must not poison gather routing (E2.2).
                deps = getattr(executor, "dependencies", None)
                registry = getattr(executor, "registry", None) or {}
                if (
                    deps is not None
                    and (
                        getattr(deps, "literature_authorizer", None) is not None
                        or getattr(deps, "connector_fabric", None) is not None
                    )
                    and "federated_scholarly_search" in registry
                ):
                    tool_calls.append(
                        ("federated_scholarly_search", {"query": query, "limit": 5})
                    )
                for name, arguments in tool_calls:
                    envelope = executor.execute(name, arguments)
                    envelopes.append(_slim_gather_envelope(envelope))
                    metadata.extend(track_round_metadata([envelopes[-1]], query, this_round))
                    if name in _OPTIONAL_GATHER_TOOLS:
                        continue
                    if _execution_failed(envelope):
                        failed = True
                        break
                if failed:
                    break
        except Exception:
            log_handled_failure(logger, "Research graph evidence gathering failed")
            failed = True
        extracted = _extract_new_records(envelopes, metadata)
        combined_evidence = prior_evidence + envelopes
        combined_metadata = prior_metadata + metadata
        combined_queries = prior_queries + executed
        ari_evidence = link_evidence_to_plan(
            plan=state.get("ari_plan") if isinstance(state.get("ari_plan"), dict) else None,
            evidence=combined_evidence,
            metadata=combined_metadata,
            queries_run=combined_queries,
        )
        gather_outcome = _classify_gather_outcome(
            combined_evidence, core_failed=failed
        )
        update = {
            "evidence": combined_evidence,
            "evidence_metadata": combined_metadata,
            "queries_run": combined_queries,
            "chunks": dedupe_chunks(prior_chunks + extracted["chunks"]),
            "graph_quotes": prior_quotes + extracted["graph_quotes"],
            "round": this_round,
            "ari_evidence": ari_evidence,
            "gather_outcome": gather_outcome,
            # Early prior-art inventory after retrieval; claims_node refreshes with known/uncertain.
            "prior_art": build_prior_art_inventory(
                question=str(state.get("question") or ""),
                plan=plan if isinstance(plan, dict) else None,
                ari_plan=state.get("ari_plan") if isinstance(state.get("ari_plan"), dict) else None,
                evidence=combined_evidence,
                queries_run=combined_queries,
                ari_evidence=ari_evidence if isinstance(ari_evidence, dict) else None,
                federated_result=_federated_result_from_evidence(combined_evidence),
                gap=_gap_payload_from_state(state),
            ),
        }
        update["error"] = _EVIDENCE_FAILED if failed else None
        return update

    def synthesize_node(state: ResearchState) -> dict[str, Any]:
        evidence = state.get("evidence")
        if isinstance(evidence, list) and any(_execution_failed(item) for item in evidence):
            return {"error": _EVIDENCE_FAILED}
        if not isinstance(evidence, list) or not _found_evidence(evidence):
            return {"error": _INSUFFICIENT_EVIDENCE}
        compact = _compact_synthesis_evidence(state)
        citeable = _citation_ids(evidence) | _ids_from_compact_evidence(compact)
        if not citeable:
            return {"error": _INSUFFICIENT_EVIDENCE}
        try:
            instructions = load_synthesizer_prompt(synthesizer_prompt_path)
            # Pass compact assessed passages to the model — never dump raw
            # federated envelopes / EvidenceStore blobs into the prompt.
            context = {
                "instructions": instructions,
                "question": state.get("question"),
                "plan": state.get("plan"),
                "evidence": compact,
                # Explicit allow-list so the model does not invent titles / plan text.
                "citeable_ids": sorted(citeable),
            }
            if isinstance(state.get("evidence_judgement"), dict):
                context["evidence_judgement"] = state.get("evidence_judgement")
            raw = adapter.with_structured_output(SynthesisResult).invoke(context)
            synthesis = SynthesisResult.model_validate(raw)
        except Exception:
            log_handled_failure(logger, "Research graph synthesis failed")
            return {"error": _SYNTHESIS_FAILED}
        synthesis = _retain_citeable_references(synthesis, citeable)
        if synthesis is None:
            return {"error": _INVALID_REFERENCE}
        try:
            assess_claims(synthesis.model_dump(), evidence)
        except ValueError as exc:
            log_handled_failure(logger, "Research graph claim analysis failed")
            message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
            if message == _UNSUPPORTED_REFERENCE:
                return {"error": _UNSUPPORTED_REFERENCE}
            return {"error": _CLAIM_FAILED}
        except Exception:
            log_handled_failure(logger, "Research graph claim analysis failed")
            return {"error": _CLAIM_FAILED}
        return {"synthesis": synthesis.model_dump(), "error": None}

    def claims_node(state: ResearchState) -> dict[str, Any]:
        evidence = state.get("evidence")
        synthesis = state.get("synthesis")
        if not isinstance(evidence, list) or not isinstance(synthesis, dict):
            return {"error": _CLAIM_FAILED}
        supplied = synthesis.get("claims")
        try:
            claims = assess_claims(synthesis, evidence)
        except ValueError as exc:
            log_handled_failure(logger, "Research graph claim analysis failed")
            message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
            if message == _UNSUPPORTED_REFERENCE:
                return {"error": _UNSUPPORTED_REFERENCE}
            return {"error": _CLAIM_FAILED}
        except Exception:
            log_handled_failure(logger, "Research graph claim analysis failed")
            return {"error": _CLAIM_FAILED}
        dumped = [claim.model_dump() for claim in claims]
        uncertainty = uncertainty_summary(claims)
        synthesis_body = synthesis
        if isinstance(supplied, list) and supplied:
            revised = dict(synthesis)
            revised["claims"] = dumped
            synthesis_body = revised
        ari_synthesis = build_research_synthesis(
            synthesis=synthesis_body if isinstance(synthesis_body, dict) else synthesis,
            claims=dumped,
            evidence_bundle=state.get("ari_evidence") if isinstance(state.get("ari_evidence"), dict) else None,
            uncertainty=uncertainty if isinstance(uncertainty, dict) else None,
        )
        prior_art = build_prior_art_inventory(
            question=str(state.get("question") or ""),
            plan=state.get("plan") if isinstance(state.get("plan"), dict) else None,
            ari_plan=state.get("ari_plan") if isinstance(state.get("ari_plan"), dict) else None,
            evidence=evidence if isinstance(evidence, list) else None,
            queries_run=[q for q in _list_field(state, "queries_run") if isinstance(q, str)],
            synthesis=synthesis_body if isinstance(synthesis_body, dict) else synthesis,
            claims=dumped,
            ari_evidence=state.get("ari_evidence") if isinstance(state.get("ari_evidence"), dict) else None,
        )
        update: dict[str, Any] = {
            "claims": dumped,
            "uncertainty": uncertainty,
            "ari_synthesis": ari_synthesis,
            "prior_art": prior_art,
            "error": None,
        }
        if synthesis_body is not synthesis and isinstance(synthesis_body, dict):
            update["synthesis"] = synthesis_body
        return update

    def gap_node(state: ResearchState) -> dict[str, Any]:
        evidence = state.get("evidence")
        synthesis = state.get("synthesis")
        if not isinstance(evidence, list) or not isinstance(synthesis, dict):
            return {"error": _GAP_FAILED}
        compact = _compact_synthesis_evidence(state)
        citeable = _citation_ids(evidence) | _ids_from_compact_evidence(compact)
        try:
            raw = adapter.with_structured_output(ResearchGap).invoke(
                {
                    "instructions": load_gap_prompt(gap_prompt_path),
                    "question": state.get("question"),
                    "synthesis": synthesis,
                    "claims": state.get("claims"),
                    "uncertainty": state.get("uncertainty"),
                    "evidence": compact,
                    "citeable_ids": sorted(citeable),
                    "ari_synthesis": state.get("ari_synthesis"),
                    "ari_plan": state.get("ari_plan"),
                }
            )
            gap = ResearchGap.model_validate(raw)
        except Exception:
            log_handled_failure(logger, "Research graph gap detection failed")
            return {"error": _GAP_FAILED}
        if any(item.paper_id not in citeable for item in gap.evidence):
            return {"error": _UNSUPPORTED_REFERENCE}
        stored = gap.model_dump()
        stored["kind"] = "inferred_gap"
        ari_plan = state.get("ari_plan") if isinstance(state.get("ari_plan"), dict) else None
        ari_synthesis = state.get("ari_synthesis") if isinstance(state.get("ari_synthesis"), dict) else None
        catalogue = detect_knowledge_gaps(
            objective=None if ari_plan is None else ari_plan.get("objective"),
            plan=ari_plan,
            evidence_bundle=state.get("ari_evidence") if isinstance(state.get("ari_evidence"), dict) else None,
            synthesis=ari_synthesis,
            model_gap=stored,
            critique=state.get("critique") if isinstance(state.get("critique"), dict) else None,
        )
        update: dict[str, Any] = {"gaps": stored, "ari_gaps": catalogue, "error": None}
        # Adaptive planning: revise remaining queries when contradictions or coverage holes appear.
        action = (catalogue.get("next_action") or {}).get("action")
        if ari_plan is not None and action in {"gather_more_evidence", "investigate_contradiction"}:
            extra = []
            if action == "investigate_contradiction":
                contradictions = (ari_synthesis or {}).get("contradictions") or []
                label = contradictions[0] if contradictions else "disagreeing sources"
                extra = [f"contradiction {label}"]
            revised, history = revise_ari_plan(
                ari_plan,
                reason=f"next_action:{action}",
                extra_queries=extra,
                history=list(state.get("ari_plan_history") or []),
            )
            update["ari_plan"] = revised
            update["ari_plan_history"] = history
            # Keep legacy plan search_queries in sync for gather rounds without dropping constraints.
            legacy = dict(state.get("plan") or {})
            legacy["search_queries"] = list(revised.get("search_queries") or legacy.get("search_queries") or [])
            legacy["required_evidence"] = list(revised.get("required_evidence") or legacy.get("required_evidence") or [])
            update["plan"] = legacy
        return update

    def hypothesize_node(state: ResearchState) -> dict[str, Any]:
        evidence = state.get("evidence")
        if not isinstance(evidence, list) or not isinstance(state.get("gaps"), dict):
            return {"error": _HYPOTHESIS_FAILED}
        from science.independent_validation import canonical_fingerprint

        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen: dict[str, str] = {}
        parent_id: str | None = None
        for index in range(candidate_limit):
            try:
                formal = state.get("problem_context") if isinstance(state.get("problem_context"), dict) else {}
                compact = _compact_synthesis_evidence(state)
                citeable = _citation_ids(evidence) | _ids_from_compact_evidence(compact)
                context = {
                    "instructions": load_hypothesis_prompt(hypothesis_prompt_path),
                    "question": state.get("question"),
                    "synthesis": state.get("synthesis"),
                    "claims": state.get("claims"),
                    "uncertainty": state.get("uncertainty"),
                    "gaps": state.get("gaps"),
                    "evidence": compact,
                    "citeable_ids": sorted(citeable),
                    "candidate_index": index,
                    "max_candidates": candidate_limit,
                    "objective": formal.get("objective"),
                    "scope": formal.get("scope"),
                    "domain": formal.get("domain"),
                    "assumptions": formal.get("assumptions") or [],
                    "constraints": formal.get("constraints") or [],
                    "success_criteria": formal.get("success_criteria") or [],
                }
                context.update(_operation_catalogs())
                raw = adapter.with_structured_output(Hypothesis).invoke(context)
                hypothesis = validate_hypothesis(raw, evidence)
            except ValueError as exc:
                log_handled_failure(logger, "Research graph hypothesis failed")
                message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
                if message == _UNSUPPORTED_REFERENCE:
                    return {"error": _UNSUPPORTED_REFERENCE}
                if not accepted:
                    return {"error": _HYPOTHESIS_FAILED}
                rejected.append({"reason": "generation_failed", "candidate_index": index})
                break
            except Exception:
                log_handled_failure(logger, "Research graph hypothesis failed")
                if not accepted:
                    return {"error": _HYPOTHESIS_FAILED}
                rejected.append({"reason": "generation_failed", "candidate_index": index})
                break
            record = hypothesis.model_dump()
            fingerprint = canonical_fingerprint(record)
            candidate_id = f"hypothesis-{len(accepted) + 1:03d}"
            if fingerprint in seen:
                rejected.append(
                    {
                        "candidate_id": candidate_id,
                        "reason": "duplicate_candidate",
                        "duplicate_of": seen[fingerprint],
                        "fingerprint": fingerprint,
                        "parent_id": parent_id,
                    }
                )
                continue
            seen[fingerprint] = candidate_id
            gap_ids = []
            ari_gaps = state.get("ari_gaps") if isinstance(state.get("ari_gaps"), dict) else {}
            for item in ari_gaps.get("gaps") or []:
                if isinstance(item, dict) and item.get("gap_id"):
                    gap_ids.append(str(item["gap_id"]))
            nmd = build_hypothesis_candidate(
                record,
                hypothesis_id=candidate_id,
                parent_id=parent_id,
                generation_index=index,
                max_candidates=candidate_limit,
                supporting_refs=list(record.get("evidence_references") or []),
                gap_ids=gap_ids,
            )
            if events is not None:
                try:
                    events.hypothesis_event(
                        "proposed",
                        hypothesis_id=candidate_id,
                        subquestion=state.get("question") if isinstance(state.get("question"), str) else None,
                    )
                except Exception:
                    log_handled_failure(logger, "Research graph hypothesis event failed")
            accepted.append(
                {
                    "kind": "proposed",
                    "established": False,
                    "hypothesis_id": candidate_id,
                    "fingerprint": fingerprint,
                    "parent_id": parent_id,
                    "generation": {"index": index, "max_candidates": candidate_limit},
                    "record": record,
                    "nmd_candidate": nmd,
                }
            )
            parent_id = candidate_id
        if not accepted:
            next_action = ((state.get("ari_gaps") or {}) if isinstance(state.get("ari_gaps"), dict) else {}).get("next_action") or {}
            if next_action.get("action") == "stop_insufficient_evidence":
                return {
                    "hypotheses": [],
                    "rejected_candidates": rejected,
                    "nmd_hypotheses": empty_hypothesis_set("Insufficient evidence to justify a hypothesis."),
                    "error": _HYPOTHESIS_FAILED,
                }
            return {"error": _HYPOTHESIS_FAILED}
        nmd_set = assess_hypothesis_set(
            [item["nmd_candidate"] for item in accepted if isinstance(item.get("nmd_candidate"), dict)],
            rejected=rejected,
        )
        stored = {
            "hypotheses": accepted,
            "rejected_candidates": rejected,
            "nmd_hypotheses": nmd_set,
            "error": None,
        }
        failure = _call_persistence(
            lambda: persistence.persist_available(run_id, {"hypotheses": stored["hypotheses"]})
        )
        if failure is not None:
            return failure
        return stored

    def critique_node(state: ResearchState) -> dict[str, Any]:
        hypotheses = state.get("hypotheses")
        if not isinstance(hypotheses, list) or not hypotheses:
            return {"error": _CRITIQUE_FAILED}
        try:
            evidence = state.get("evidence") if isinstance(state.get("evidence"), list) else []
            compact = _compact_synthesis_evidence(state)
            citeable = _citation_ids(evidence) | _ids_from_compact_evidence(compact)
            raw = adapter.with_structured_output(ResearchCritique).invoke(
                {
                    "instructions": load_critic_prompt(critic_prompt_path),
                    "question": state.get("question"),
                    "synthesis": state.get("synthesis"),
                    "claims": state.get("claims"),
                    "uncertainty": state.get("uncertainty"),
                    "gaps": state.get("gaps"),
                    "hypotheses": hypotheses,
                    "evidence": compact,
                    "citeable_ids": sorted(citeable),
                    "ari_gaps": state.get("ari_gaps"),
                    "nmd_hypotheses": state.get("nmd_hypotheses"),
                }
            )
            critique = ResearchCritique.model_validate(raw)
        except Exception:
            log_handled_failure(logger, "Research graph critique failed")
            return {"error": _CRITIQUE_FAILED}
        stored = critique.model_dump()
        stored["kind"] = "critique"
        stored["proposed_tests_executed"] = False
        uncertainty = state.get("uncertainty")
        if isinstance(uncertainty, dict):
            stored["uncertainty"] = uncertainty
        methods: list[dict[str, Any]] = []
        assessments: list[dict[str, Any]] = []
        cited = _citation_ids(state.get("evidence") if isinstance(state.get("evidence"), list) else [])
        for item in hypotheses:
            if not isinstance(item, dict):
                continue
            nmd = item.get("nmd_candidate")
            if not isinstance(nmd, dict):
                nmd = build_hypothesis_candidate(
                    item.get("record") if isinstance(item.get("record"), dict) else {},
                    hypothesis_id=str(item.get("hypothesis_id") or "hypothesis-001"),
                )
            artifact = construct_method_artifact(
                nmd,
                evaluation_criteria=(state.get("ari_plan") or {}).get("evaluation_criteria")
                if isinstance(state.get("ari_plan"), dict)
                else None,
            )
            methods.append(artifact)
            refs = list(nmd.get("supporting_evidence_references") or [])
            assessments.append(
                assess_candidate_readiness(
                    hypothesis=nmd,
                    critique=stored,
                    method_artifact=artifact,
                    duplicate_of=None,
                    capability_available=True,
                    evidence_refs_valid=bool(refs) and all(ref in cited for ref in refs),
                )
            )
        return {
            "critique": stored,
            "nmd_methods": methods,
            "nmd_assessments": assess_candidate_set(assessments),
            "error": None,
        }

    def experiments_node(state: ResearchState) -> dict[str, Any]:
        """EXP-01..06: design, readiness, fixture/existing-evidence eval.

        Default: budget 0, design-only. L1 opens only when the graph was built
        with ``l1_live_execution_allowed`` + budget + auth.
        ExecutionGrant funds ExperimentSession via approve-execution — not this node.
        """
        if not isinstance(state.get("critique"), dict):
            return {"error": _CRITIQUE_FAILED}
        question = state.get("question") if isinstance(state.get("question"), str) else ""
        fixture = state.get("fixture_evaluation") if isinstance(state.get("fixture_evaluation"), dict) else None
        existing = (
            state.get("existing_evidence_evaluation")
            if isinstance(state.get("existing_evidence_evaluation"), dict)
            else None
        )
        active_run = state.get("run_id") if isinstance(state.get("run_id"), str) else run_id
        # Grant no longer opens EXP execution inside the research graph.
        _ = execution_grant
        if l1_live_execution_allowed:
            node_budget = int(experiment_budget)
            node_authorized = bool(execution_authorized)
        else:
            node_budget = 0
            node_authorized = False
        try:
            bundle = run_experiment_lifecycle(
                question=question,
                run_id=active_run,
                ari_plan=state.get("ari_plan") if isinstance(state.get("ari_plan"), dict) else None,
                ari_evidence=state.get("ari_evidence") if isinstance(state.get("ari_evidence"), dict) else None,
                ari_gaps=state.get("ari_gaps") if isinstance(state.get("ari_gaps"), dict) else None,
                nmd_hypotheses=state.get("nmd_hypotheses") if isinstance(state.get("nmd_hypotheses"), dict) else None,
                nmd_methods=state.get("nmd_methods") if isinstance(state.get("nmd_methods"), list) else None,
                nmd_assessments=state.get("nmd_assessments")
                if isinstance(state.get("nmd_assessments"), dict)
                else None,
                problem_context=state.get("problem_context")
                if isinstance(state.get("problem_context"), dict)
                else None,
                fixture_evaluation=fixture,
                existing_evidence_evaluation=existing,
                experiment_budget=node_budget,
                execution_authorized=node_authorized,
                l1_live_execution_allowed=bool(l1_live_execution_allowed),
                l1_runner=l1_runner if l1_live_execution_allowed else None,
                l1_specifications=list(l1_specifications or []) if l1_live_execution_allowed else None,
                execution_authorizer=execution_authorizer,
                authorization_journal=authorization_journal,
                explicit_authorization=explicit_authorization,
            )
        except Exception:
            log_handled_failure(logger, "Research graph experiment lifecycle failed")
            # Fail closed without aborting the rest of the research path when design fails.
            return {
                "exp_lifecycle": {
                    "kind": "exp_lifecycle_bundle",
                    "error": "experiment_lifecycle_failed",
                    "executed": False,
                    "execution_dispatcher_invoked": False,
                    "allows_execution": False,
                    "experiment_budget": node_budget,
                },
                "error": None,
            }
        if events is not None:
            try:
                specs = bundle.get("specifications") if isinstance(bundle.get("specifications"), list) else []
                if bundle.get("executed"):
                    events.experiment_queue("completed", reason="l1_executed", count=len(specs))
                else:
                    events.experiment_queue(
                        "blocked" if not bundle.get("allows_execution") else "queued",
                        reason="experiment_budget_zero" if not bundle.get("allows_execution") else None,
                        count=len(specs),
                    )
            except Exception:
                log_handled_failure(logger, "Research graph experiment queue event failed")
        # Refuse unexpected execution claims when L1 was not opened at compile time.
        if not l1_live_execution_allowed and (
            bundle.get("execution_dispatcher_invoked") or bundle.get("allows_execution") or bundle.get("executed")
        ):
            return {
                "exp_lifecycle": {
                    "kind": "exp_lifecycle_bundle",
                    "error": "execution_claim_refused",
                    "executed": False,
                    "execution_dispatcher_invoked": False,
                    "allows_execution": False,
                    "experiment_budget": 0,
                },
                "error": None,
            }
        return {
            "exp_lifecycle": bundle,
            "exp_design": bundle.get("design"),
            "exp_readiness": bundle.get("readiness"),
            "exp_evaluations": list(bundle.get("evaluations") or []),
            "exp_comparisons": list(bundle.get("comparisons") or []),
            "exp_reproducibility": list(bundle.get("reproducibility_manifests") or []),
            "error": None,
        }

    def verify_node(state: ResearchState) -> dict[str, Any]:
        """IV/AI: verification, counterexamples, bounded iteration decision.

        Never authorizes execution. Budget remains 0. Critique is not independence.
        """
        claims = state.get("claims") if isinstance(state.get("claims"), list) else []
        claim_rows = []
        for item in claims:
            if isinstance(item, dict):
                claim_rows.append(item)
            else:
                dump = getattr(item, "model_dump", None)
                if callable(dump):
                    claim_rows.append(dump())
        iteration_index = state.get("iv_iteration_index") if isinstance(state.get("iv_iteration_index"), int) else 0
        history = state.get("iv_fingerprint_history") if isinstance(state.get("iv_fingerprint_history"), list) else []
        try:
            bundle = run_verification_iteration(
                question=state.get("question") if isinstance(state.get("question"), str) else None,
                claims=claim_rows,
                evidence=state.get("evidence") if isinstance(state.get("evidence"), list) else None,
                critique=state.get("critique") if isinstance(state.get("critique"), dict) else None,
                nmd_hypotheses=state.get("nmd_hypotheses") if isinstance(state.get("nmd_hypotheses"), dict) else None,
                nmd_methods=state.get("nmd_methods") if isinstance(state.get("nmd_methods"), list) else None,
                nmd_assessments=state.get("nmd_assessments")
                if isinstance(state.get("nmd_assessments"), dict)
                else None,
                exp_design=state.get("exp_design") if isinstance(state.get("exp_design"), dict) else None,
                exp_readiness=state.get("exp_readiness") if isinstance(state.get("exp_readiness"), dict) else None,
                exp_evaluations=state.get("exp_evaluations")
                if isinstance(state.get("exp_evaluations"), list)
                else None,
                exp_comparisons=state.get("exp_comparisons")
                if isinstance(state.get("exp_comparisons"), list)
                else None,
                fixture_evaluation=state.get("fixture_evaluation")
                if isinstance(state.get("fixture_evaluation"), dict)
                else None,
                iteration_index=iteration_index,
                max_iterations=3,
                experiment_budget=int(experiment_budget) if l1_live_execution_allowed else 0,
                execution_authorized=bool(execution_authorized) if l1_live_execution_allowed else False,
                prior_fingerprints=[str(item) for item in history],
                run_id=state.get("run_id") if isinstance(state.get("run_id"), str) else None,
            )
        except Exception:
            log_handled_failure(logger, "Research graph verification lifecycle failed")
            return {
                "iv_lifecycle": {
                    "kind": "iv_lifecycle_bundle",
                    "error": "verification_lifecycle_failed",
                    "executed": False,
                    "execution_dispatcher_invoked": False,
                    "allows_execution": False,
                    "experiment_budget": 0,
                    "stop": True,
                },
                "error": None,
            }
        if bundle.get("execution_dispatcher_invoked") or bundle.get("allows_execution") or bundle.get("executed"):
            return {
                "iv_lifecycle": {
                    "kind": "iv_lifecycle_bundle",
                    "error": "execution_claim_refused",
                    "executed": False,
                    "execution_dispatcher_invoked": False,
                    "allows_execution": False,
                    "experiment_budget": 0,
                    "stop": True,
                },
                "error": None,
            }
        decision = bundle.get("decision") if isinstance(bundle.get("decision"), dict) else {}
        update: dict[str, Any] = {
            "iv_lifecycle": bundle,
            "iv_verification": bundle.get("verification"),
            "iv_counterexamples": bundle.get("counterexamples"),
            "iv_decision": decision,
            "iv_revision": bundle.get("revision"),
            "iv_iteration_index": int(bundle.get("iteration_index") or 0),
            "iv_fingerprint_history": list(bundle.get("fingerprint_history") or []),
            "error": None,
        }
        # Do not overwrite lifecycle stop_reason; that breaks approval/pause checkpoints.
        action = decision.get("action")
        if isinstance(action, str) and action and not isinstance(state.get("research_stop_reason"), str):
            update["research_stop_reason"] = action
        # Apply bounded revision into state without overwriting historical lists in place.
        revision = bundle.get("revision") if isinstance(bundle.get("revision"), dict) else None
        if revision and not revision.get("duplicate_detected"):
            if revision.get("revised_hypotheses"):
                update["nmd_hypotheses"] = {
                    **(state.get("nmd_hypotheses") if isinstance(state.get("nmd_hypotheses"), dict) else {}),
                    "candidates": list(revision.get("revised_hypotheses") or []),
                    "revised": True,
                }
                # Keep legacy hypotheses list inspectable with lineage pointers.
                prior_hyps = state.get("hypotheses") if isinstance(state.get("hypotheses"), list) else []
                update["hypotheses"] = list(prior_hyps) + [
                    {
                        "kind": "proposed",
                        "hypothesis_id": item.get("hypothesis_id"),
                        "established": False,
                        "fingerprint": item.get("fingerprint"),
                        "parent_id": item.get("parent_id"),
                        "record": item.get("record")
                        if isinstance(item.get("record"), dict)
                        else {"hypothesis": item.get("statement")},
                        # Keep lineage pointer only; full NMD payload stays on nmd_hypotheses.
                        "nmd_hypothesis_id": item.get("hypothesis_id"),
                        "revision_of": item.get("parent_id"),
                    }
                    for item in revision.get("revised_hypotheses") or []
                    if isinstance(item, dict)
                ]
            if revision.get("revised_methods"):
                update["nmd_methods"] = list(revision.get("revised_methods") or [])
            if revision.get("revised_experiment_specs"):
                design = state.get("exp_design") if isinstance(state.get("exp_design"), dict) else {}
                update["exp_design"] = {
                    **design,
                    "specifications": list(revision.get("revised_experiment_specs") or []),
                    "revised": True,
                }
        return update

    def task_plan_node(state: ResearchState) -> dict[str, Any]:
        evidence = state.get("evidence")
        question = state.get("question")
        claims = state.get("claims")
        hypotheses = state.get("hypotheses")
        if (
            not isinstance(evidence, list)
            or not isinstance(question, str)
            or not isinstance(claims, list)
            or not claims
            or not isinstance(hypotheses, list)
            or not hypotheses
            or not isinstance(state.get("critique"), dict)
        ):
            return {"planning_status": "failed", "stop_reason": "planning_failed", "error": PLANNING_FAILED}
        hypothesis_record = hypotheses[0]
        if (
            not isinstance(hypothesis_record, dict)
            or hypothesis_record.get("established") is not False
            or not isinstance(hypothesis_record.get("record"), dict)
        ):
            return {"planning_status": "failed", "stop_reason": "planning_failed", "error": PLAN_INVALID}
        try:
            hypothesis = Hypothesis.model_validate(hypothesis_record["record"])
        except Exception:
            log_handled_failure(logger, "Research graph task planning failed")
            return {"planning_status": "failed", "stop_reason": "planning_failed", "error": PLANNING_FAILED}
        claim_status = {
            claim.get("claim_id"): claim.get("support_status")
            for claim in claims
            if isinstance(claim, dict) and isinstance(claim.get("claim_id"), str)
        }
        if any(not isinstance(status, str) for status in claim_status.values()):
            return {"planning_status": "failed", "stop_reason": "planning_failed", "error": PLANNING_FAILED}
        compact = _compact_synthesis_evidence(state)
        citeable = _citation_ids(evidence) | _ids_from_compact_evidence(compact)
        slim_hypotheses = [
            {
                "hypothesis_id": item.get("hypothesis_id") or HYPOTHESIS_ID,
                "established": item.get("established"),
                "record": item.get("record"),
            }
            for item in hypotheses
            if isinstance(item, dict)
        ]
        context = {
            "instructions": load_task_plan_prompt(task_plan_prompt_path),
            "question": question,
            "plan": state.get("plan"),
            "claims": claims,
            "allowed_claim_ids": sorted(claim_status),
            "uncertainty": state.get("uncertainty"),
            "gaps": state.get("gaps"),
            "gap_id": GAP_ID if isinstance(state.get("gaps"), dict) else None,
            "hypotheses": slim_hypotheses,
            "hypothesis_id": HYPOTHESIS_ID,
            "critique": state.get("critique"),
            # Compact passages only — raw federated envelopes blow the schema budget.
            "evidence": compact,
            "citeable_ids": sorted(citeable),
        }
        last_error = PLANNING_FAILED
        for attempt in range(limits.max_attempts):
            try:
                if attempt and last_error:
                    context = {**context, "previous_error": last_error}
                raw = adapter.with_structured_output(ResearchTaskPlan).invoke(context)
                status_map = {key: str(value) for key, value in claim_status.items()}
                sanitized = sanitize_task_plan_payload(
                    raw,
                    question=question,
                    citeable_ids=citeable,
                    claim_status=status_map,
                )
                try:
                    plan = validate_research_task_plan(
                        sanitized,
                        question=question,
                        cited_ids=citeable,
                        claim_status=status_map,
                        has_gap=isinstance(state.get("gaps"), dict),
                        has_hypothesis=True,
                        limits=limits,
                    )
                except ValueError as exc:
                    message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
                    if message == PLAN_INVALID and sanitized.get("coverage") == "complete":
                        sanitized = soften_task_plan_coverage(sanitized)
                        plan = validate_research_task_plan(
                            sanitized,
                            question=question,
                            cited_ids=citeable,
                            claim_status=status_map,
                            has_gap=isinstance(state.get("gaps"), dict),
                            has_hypothesis=True,
                            limits=limits,
                        )
                    else:
                        raise
                stored = finalize_task_plan(plan, claims=claims, hypothesis=hypothesis)
                recovery = state.get("evidence_recovery")
                if isinstance(recovery, dict):
                    attempted = [dict(task) for task in recovery.get("tasks") or [] if task.get("attempts")]
                    known = {task["task_id"] for task in stored["tasks"]}
                    if any(task["task_id"] in known for task in attempted):
                        raise ValueError(PLAN_INVALID)
                    stored["tasks"] = stored["tasks"] + attempted
                    stored["evidence_recovery"] = acknowledge_contradictions(recovery, claims)
                stored["method_proposal"] = propose_method(
                    hypothesis,
                    plan=state.get("plan"),
                    critique=state.get("critique"),
                    domains=enabled_domains,
                ).model_dump(mode="json")
                # WF-05: validate optional model-proposed candidates as data only.
                raw_proposals = state.get("model_method_proposals")
                validated: list[dict[str, Any]] = []
                if isinstance(raw_proposals, list):
                    for index, item in enumerate(raw_proposals):
                        validated.append(
                            validate_model_method_proposal(
                                item if isinstance(item, dict) else None,
                                model_identity=model_identity,
                                prompt_fingerprint=None,
                                max_candidates=3,
                                existing_count=index,
                                permission_granted=True,
                            )
                        )
                stored["model_method_proposals"] = validated
            except ValueError as exc:
                log_handled_failure(logger, "Research graph task planning failed")
                message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
                last_error = message if message in _PLAN_ERRORS else PLANNING_FAILED
                # Structural plan faults will not change on retry.
                if last_error in {DEPENDENCY_CYCLE, PLAN_INVALID, UNKNOWN_DEPENDENCY, PLANNING_LIMIT}:
                    break
                continue
            except Exception:
                log_handled_failure(logger, "Research graph task planning failed")
                if last_error not in {DEPENDENCY_CYCLE, PLAN_INVALID, UNKNOWN_DEPENDENCY, PLANNING_LIMIT}:
                    last_error = PLANNING_FAILED
                continue
            return {
                "research_task_plan": stored,
                "validated_model_method_proposals": stored.get("model_method_proposals") or [],
                "planning_status": stored["planning_status"],
                "error": None,
            }
        return {"planning_status": "failed", "stop_reason": "planning_failed", "error": last_error}

    def physics_node(state: ResearchState) -> dict[str, Any]:
        if not enabled_domains:
            return {}
        work_state: dict[str, Any] = dict(state)
        if run_id is not None:
            work_state["run_id"] = run_id
        plan = None
        if physics_operation(work_state, enabled_domains) is not None:
            try:
                raw = adapter.with_structured_output(PhysicsComputationPlan).invoke(
                    {
                        "instructions": load_physics_prompt(physics_prompt_path),
                        "question": state.get("question"),
                        "hypotheses": state.get("hypotheses"),
                        "critique": state.get("critique"),
                        **_operation_catalogs(),
                    }
                )
                plan = PhysicsComputationPlan.model_validate(raw).model_dump(mode="json")
            except Exception:
                log_handled_failure(logger, "Research graph physics planning failed")
                return {"error": _PHYSICS_FAILED}
        evidence = state.get("evidence")
        try:
            reservation = _reserve_capability("registered_operations", "computation") if plan is not None else None
        except BudgetRefused:
            return {}
        try:
            update = run_physics_stage(
                work_state,
                plan,
                evidence_ids=_citation_ids(evidence) if isinstance(evidence, list) else set(),
                domains=enabled_domains,
                authorizer=execution_authorizer,
                journal=authorization_journal,
                explicit=explicit_authorization,
                run_id=run_id,
            )
        finally:
            if reservation is not None:
                reservation.settle()
        artifacts = {
            key: update[key]
            for key in ("specification_result", "computation_result", "evaluation_result")
            if key in update
        }
        partners = update.pop("cross_algorithm_results", None)
        if partners:
            artifacts["cross_algorithm_results"] = partners
        if artifacts:
            failure = _call_persistence(lambda: persistence.persist_available(run_id, artifacts))
            if failure is not None:
                return failure
        specification = (update.get("specification_result") or {}).get("specification")
        research_plan = state.get("research_task_plan")
        if isinstance(specification, dict) and isinstance(research_plan, dict):
            revised = dict(research_plan)
            revised["tasks"] = [
                {**task, "experiment_spec": None}
                if isinstance(task, dict) and task.get("task_id") == specification.get("task_id")
                else task
                for task in research_plan.get("tasks") or []
            ]
            revised["physics_specification"] = {
                "specification_id": specification.get("specification_id"),
                "fingerprint": (specification.get("reproducibility") or {}).get("fingerprint"),
                "operation": specification.get("operation"),
                "template_id": specification.get("template_id"),
                "task_id": specification.get("task_id"),
                "lifecycle": specification.get("lifecycle"),
            }
            update["research_task_plan"] = revised
        update["critique"] = physics_findings_for_critique(state.get("critique"), update["physics"])
        update["research_report"] = build_physics_report({**state, **update}, domains=enabled_domains)
        update["error"] = None
        return update

    def _pending_approval(state: ResearchState, required: bool) -> ApprovalRequest | None:
        supplied = state.get("approval_request")
        if isinstance(supplied, dict) and supplied.get("status") == "pending":
            try:
                return ApprovalRequest.model_validate(supplied)
            except Exception:
                raise ValueError(CHECKPOINT_INVALID) from None
        if not required:
            return None
        # Early evidence-review (no real task plan yet) before experiment_execution.
        plan = state.get("research_task_plan")
        past_gather = isinstance(plan, dict) and plan.get("kind") not in (None, "evidence_review")
        if not past_gather:
            review = evidence_review_approval({**state, "run_id": state.get("run_id") or run_id})
            if review is not None:
                return review
        return experiment_approval(state)

    def _store_checkpoint(
        state: dict[str, Any],
        *,
        stage: str,
        lifecycle: str,
        approval: ApprovalRequest | None,
        stop_reason: str | None = None,
    ) -> dict[str, Any]:
        snapshot = dict(state)
        snapshot["decision_evidence"] = decision_evidence(state, model_identity=model_identity, judge_enabled=evidence_judgement)
        if stop_reason is not None:
            snapshot["research_stop_reason"] = state.get("research_stop_reason") or state.get("stop_reason")
            snapshot["stop_reason"] = stop_reason
        checkpoint = create_checkpoint(
            snapshot,
            policy=refinement_policy,
            stage=stage,
            lifecycle=lifecycle,
            run_id=run_id,
            approval=approval,
        )
        failure = _call_persistence(
            lambda: persistence.record_boundary(
                run_id=run_id,
                question=checkpoint.question,
                policy=refinement_policy.model_dump(),
                checkpoint=checkpoint.model_dump(mode="json"),
                hypotheses=list(snapshot.get("hypotheses") or []),
                lifecycle=lifecycle,
                stage=stage,
                stop_reason=stop_reason,
            )
        )
        if failure is not None:
            raise ValueError("persistence_unavailable")
        if checkpoint_store is not None:
            checkpoint_store.save(checkpoint)
        update: dict[str, Any] = {
            "lifecycle": lifecycle,
            "run_id": checkpoint.run_id,
            "saved_checkpoint_id": checkpoint.checkpoint_id,
            "saved_checkpoint": checkpoint.model_dump(mode="json"),
            "error": None,
        }
        if stop_reason is not None:
            update["stop_reason"] = stop_reason
            update["research_stop_reason"] = snapshot.get("research_stop_reason")
        if approval is not None:
            update["approval"] = approval.model_dump()
        return update

    def _judge(
        question: str,
        plan: dict[str, Any],
        evidence: list[dict[str, Any]],
        metadata: list[dict[str, Any]],
        extra_queries: list[str],
    ) -> dict[str, Any]:
        extracted = extract_evidence_records(evidence, metadata)
        chunks = dedupe_chunks(extracted["chunks"])
        inspected = inspected_sources(evidence, metadata)
        searched = searched_queries(evidence, metadata)
        context = judgement_context(
            instructions=load_evidence_judge_prompt(evidence_judge_prompt_path),
            question=question,
            plan=plan,
            chunks=chunks,
            inspected=inspected,
            searched=searched,
        )
        raw = adapter.with_structured_output(EvidenceJudgement).invoke(context)
        prior = [row["query"] for row in searched] + [q for q in plan.get("search_queries") or [] if isinstance(q, str)]
        return verify_judgement(
            raw,
            requirements=[text for text in plan.get("required_evidence") or [] if isinstance(text, str)],
            chunks=chunks,
            prior_queries=prior + extra_queries,
            inspected_papers=[row["paper_id"] for row in inspected],
            max_actions=min(limits.max_tasks, refinement_policy.max_tasks),
        )

    def judge_node(state: ResearchState) -> dict[str, Any]:
        """Replace lexical coverage with the verified judgement; keep lexical coverage if the judge fails."""
        plan = state.get("plan")
        question = state.get("question")
        if state.get("error") or not isinstance(plan, dict) or not isinstance(question, str):
            return {}
        if not plan.get("required_evidence"):
            return {}
        try:
            verified = _judge(
                question,
                plan,
                _list_field(state, "evidence"),
                _list_field(state, "evidence_metadata"),
                [],
            )
        except Exception:
            log_handled_failure(logger, "Research graph evidence judgement failed")
            assessment = dict(state.get("assessment") or {})
            assessment["judgement_unavailable"] = True
            return {"assessment": assessment, "evidence_judgement": None}
        completed = state.get("round") if isinstance(state.get("round"), int) else 0
        return {
            "assessment": judged_assessment(verified, rounds_completed=completed),
            "evidence_judgement": verified,
        }

    def _recovery_judge(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]], recovery: dict[str, Any]) -> dict[str, Any]:
        planned = [
            task["required_evidence"][0]
            for task in recovery["tasks"]
            if task.get("action") != "inspect_source" and task.get("attempts")
        ]
        return _judge(recovery["question"], recovery["research_plan"], evidence, metadata, planned)

    def recover_node(state: ResearchState) -> dict[str, Any]:
        work: dict[str, Any] = dict(state)
        try:
            if not isinstance(work.get("evidence_recovery"), dict):
                work["evidence_recovery"] = build_recovery_plan(work, refinement_policy, max_tasks=limits.max_tasks)
            judge = _recovery_judge if evidence_judgement else None
            update = run_recovery(work, executor, refinement_policy, judge)
        except Exception:
            log_handled_failure(logger, "Research graph evidence recovery failed")
            return {"error": _INSUFFICIENT_EVIDENCE}
        recovery = update["evidence_recovery"]
        if recovery["outcome"] == "unresolved":
            update["stop_reason"] = EVIDENCE_UNRESOLVED
            update["research_stop_reason"] = recovery["stop_reason"]
            update["research_report"] = recovery_report({**work, **update})
        elif recovery["outcome"] == "interrupted":
            try:
                update.update(
                    _store_checkpoint(
                        {**work, **update, "research_task_plan": recovery, "claims": []},
                        stage="assess",
                        lifecycle="interrupted",
                        approval=None,
                        stop_reason="interrupted",
                    )
                )
            except ValueError as exc:
                log_handled_failure(logger, "Research graph checkpoint failed")
                if exc.args and exc.args[0] == "persistence_unavailable":
                    return _persistence_error()
                return {"lifecycle": "failed", "error": CHECKPOINT_INVALID}
        return update

    def resume_node(state: ResearchState) -> dict[str, Any]:
        try:
            checkpoint = validate_checkpoint(state.get("resume_checkpoint"))  # type: ignore[arg-type]
        except ValueError:
            return {"error": CHECKPOINT_INVALID}
        if (
            checkpoint.stage != "assess"
            or checkpoint.lifecycle != "interrupted"
            or checkpoint.research_task_plan.get("kind") != RECOVERY_KIND
            or checkpoint.policy != refinement_policy.model_dump()
            or (run_id is not None and checkpoint.run_id != run_id)
        ):
            return {"error": RESUME_UNSAFE}
        if checkpoint_store is not None:
            marker = f"decision-resume-{checkpoint.checkpoint_id}"
            if checkpoint_store.has_decision(checkpoint.run_id, marker):
                return {"error": DUPLICATE_RESUME}
            checkpoint_store.note_decision(checkpoint.run_id, marker)
        try:
            restored = restore_recovery_state(checkpoint)
        except Exception:
            log_handled_failure(logger, "Research graph recovery resume failed")
            return {"error": CHECKPOINT_INVALID}
        return {**restored, "error": None}

    def refine_node(state: ResearchState) -> dict[str, Any]:
        try:
            update = run_refinement(state, executor, refinement_policy)
        except Exception:
            log_handled_failure(logger, "Research graph refinement failed")
            return {
                "stop_reason": "refinement_failed",
                "lifecycle": "failed",
                "error": REFINEMENT_FAILED,
                "refinement_rounds": 0,
            }
        if update.get("stop_reason") == "interrupted" and not update.get("error"):
            try:
                update.update(
                    _store_checkpoint(
                        {**state, **update},
                        stage="refine",
                        lifecycle="interrupted",
                        approval=None,
                        stop_reason="interrupted",
                    )
                )
            except ValueError as exc:
                log_handled_failure(logger, "Research graph checkpoint failed")
                if exc.args and exc.args[0] == "persistence_unavailable":
                    return _persistence_error()
                return {"lifecycle": "failed", "stop_reason": "refinement_failed", "error": CHECKPOINT_INVALID}
        return update

    def gate_node(state: ResearchState) -> dict[str, Any]:
        if state.get("lifecycle") in {"interrupted", "paused", "rejected"}:
            return {}
        if state.get("stop_reason") == "interrupted":
            return {}
        reviewable = _needs_evidence_review(state, require_approval)
        if state.get("error") and not reviewable:
            return {}
        try:
            snapshot: dict[str, Any] = {
                **state,
                "research_stop_reason": state.get("stop_reason"),
                "run_id": state.get("run_id") or run_id,
            }
            original_error = state.get("error")
            if reviewable:
                # Checkpoint requires a task plan + claims; gather-stage review uses a
                # non-authorizing placeholder. Preserve the gather error in review context
                # but clear it on the snapshot so finish keeps lifecycle=paused.
                snapshot["research_task_plan"] = evidence_review_placeholder_plan(snapshot)
                if not isinstance(snapshot.get("claims"), list):
                    snapshot["claims"] = []
                # Keep original_error visible to approval builders, then clear for pause.
                snapshot["error"] = original_error
            approval = _pending_approval(snapshot, require_approval)
            if reviewable:
                snapshot["error"] = None
            if approval is None:
                return {}
            update = _store_checkpoint(
                snapshot,
                stage="gate",
                lifecycle="paused",
                approval=approval,
                stop_reason="awaiting_approval",
            )
            # WF-07: paused runs carry provisional decisions (not final outcomes).
            provisional = _decisions_and_report(
                {**snapshot, **update},
                status="paused",
                lifecycle="paused",
            )
            if isinstance(provisional.get("decision_records"), dict):
                provisional["decision_records"] = {
                    **provisional["decision_records"],
                    "provisional": True,
                    "note": "Provisional decisions while awaiting approval; not a terminal research outcome.",
                }
            update.update(provisional)
            if reviewable:
                update["gather_outcome"] = state.get("gather_outcome")
                update["research_task_plan"] = snapshot["research_task_plan"]
                update["claims"] = snapshot["claims"]
            return update
        except ValueError as exc:
            log_handled_failure(logger, "Research graph checkpoint failed")
            if exc.args and exc.args[0] == "persistence_unavailable":
                return _persistence_error()
            return {"lifecycle": "failed", "error": CHECKPOINT_INVALID}

    def finish_node(state: ResearchState) -> dict[str, Any]:
        stop = state.get("stop_reason")
        if state.get("error"):
            status = "failed"
        elif state.get("lifecycle") in {"paused", "interrupted", "rejected"}:
            status = str(state.get("lifecycle"))
        elif isinstance(stop, str) and limited_stop(stop):
            status = "limited"
        else:
            status = "completed"
        result = {
            "status": status,
            "lifecycle": lifecycle_for(stop if isinstance(stop, str) else None, state.get("error"), status),
            "follow_up_executed": False,
        }
        if status in {"completed", "limited", "failed", "rejected"}:
            result.update(_decisions_and_report(state, status=status, lifecycle=result["lifecycle"]))
        if _persistence_enabled() and run_id is not None and result["lifecycle"] in {"completed", "limited", "failed", "rejected"}:
            question = state.get("question") if isinstance(state.get("question"), str) else ""
            checkpoint_payload = None
            if question.strip() and result["lifecycle"] in {"completed", "limited"}:
                snapshot: dict[str, Any] = dict(state)
                snapshot["decision_evidence"] = decision_evidence(state, model_identity=model_identity, judge_enabled=evidence_judgement)
                recovery = state.get("evidence_recovery")
                if not isinstance(state.get("research_task_plan"), dict) and isinstance(recovery, dict):
                    snapshot.update(research_task_plan=recovery, claims=list(state.get("claims") or []))
                try:
                    checkpoint_payload = create_checkpoint(
                        snapshot,
                        policy=refinement_policy,
                        stage="finish",
                        lifecycle=result["lifecycle"],
                        run_id=run_id,
                    ).model_dump(mode="json")
                except ValueError:
                    checkpoint_payload = None
            try:
                if question.strip():
                    try:
                        persistence.complete_run(
                            run_id=run_id,
                            question=question,
                            policy=refinement_policy.model_dump(),
                            lifecycle=result["lifecycle"],
                            stop_reason=stop if isinstance(stop, str) else (state.get("error") if isinstance(state.get("error"), str) else None),
                            checkpoint=checkpoint_payload,
                            hypotheses=list(state.get("hypotheses") or []) if isinstance(state.get("hypotheses"), list) else [],
                        )
                    except Exception as checkpoint_exc:
                        from persistence.errors import PersistenceError as _PersistenceError

                        # Raw evidence often carries connector *_path / token-shaped
                        # fields that the store rejects. Fall back to a terminal
                        # manifest without the checkpoint rather than failing the run.
                        if (
                            checkpoint_payload is not None
                            and isinstance(checkpoint_exc, _PersistenceError)
                            and "forbidden" in str(checkpoint_exc).lower()
                        ):
                            log_handled_failure(
                                logger,
                                f"Research graph finish checkpoint withheld: {type(checkpoint_exc).__name__}: {checkpoint_exc}",
                            )
                            persistence.complete_run(
                                run_id=run_id,
                                question=question,
                                policy=refinement_policy.model_dump(),
                                lifecycle=result["lifecycle"],
                                stop_reason=stop if isinstance(stop, str) else (state.get("error") if isinstance(state.get("error"), str) else None),
                                checkpoint=None,
                                hypotheses=[],
                            )
                        else:
                            raise
                else:
                    persistence.transition(run_id, result["lifecycle"])
            except Exception as exc:
                from persistence.errors import PersistenceError, RecordNotFound

                if isinstance(exc, RecordNotFound):
                    return result
                if isinstance(exc, PersistenceError):
                    log_handled_failure(
                        logger,
                        f"Research graph finish persistence failed: {type(exc).__name__}: {exc}",
                    )
                    # Envelope may say failed, but complete_run did not land —
                    # still mark the store row failed so workers cannot leave
                    # lifecycle=running after submit returns.
                    try:
                        persistence.transition(
                            run_id,
                            "failed",
                            stage="finish",
                            stop_reason="persistence_unavailable",
                        )
                    except Exception:
                        pass
                    return _persistence_error()
                raise
        return result

    def _budget_stop(state: ResearchState, update: dict[str, Any]) -> dict[str, Any]:
        kept = {key: value for key, value in update.items() if key not in _OUTCOME_KEYS}
        previous = update.get("stop_reason") or update.get("error") or state.get("stop_reason")
        return {
            **kept,
            "error": None,
            "stop_reason": BUDGET_EXHAUSTED,
            "research_stop_reason": previous if isinstance(previous, str) and previous != BUDGET_EXHAUSTED else None,
            "budget_exhaustion": dict(budget.exhausted or {}),
        }

    def _cancel_stop(state: ResearchState, update: dict[str, Any], *, stage: str | None = None) -> dict[str, Any]:
        notice = getattr(cancellation, "consume_notice", None)
        if events is not None and callable(notice) and notice():
            events.cancellation(stage=stage, reason=CANCELLED)
        kept = {key: value for key, value in update.items() if key not in _OUTCOME_KEYS}
        previous = update.get("stop_reason") or update.get("error") or state.get("stop_reason")
        return {
            **kept,
            "error": None,
            "stop_reason": CANCELLED,
            "research_stop_reason": previous if isinstance(previous, str) and previous != CANCELLED else None,
        }

    def _stop_already(state: ResearchState) -> str | None:
        reason = state.get("stop_reason")
        if reason in {BUDGET_EXHAUSTED, CANCELLED}:
            return reason
        return None

    def _bounded(name: str, node: Any, state: ResearchState) -> Any:
        if name == "finish":
            update = node(state)
            if budget is None or not isinstance(update, dict):
                return update
            return {**update, "budget": budget.summary()}
        if cancellation is not None and cancellation.requested:
            return _cancel_stop(state, {}, stage=name)
        if budget is None:
            return node(state)
        try:
            budget.check_deadline(stage=name)
        except BudgetRefused:
            return _budget_stop(state, {})
        update = node(state)
        if budget.exhausted is not None:
            return _budget_stop(state, update if isinstance(update, dict) else {})
        if cancellation is not None and cancellation.requested:
            return _cancel_stop(state, update if isinstance(update, dict) else {}, stage=name)
        return update

    def _observed(name: str, node: Any) -> Any:
        if events is None and budget is None and cancellation is None:
            return node

        def run(state: ResearchState) -> dict[str, Any]:
            if name != "finish" and _stop_already(state) is not None:
                return {}
            if name != "finish" and cancellation is not None and cancellation.requested:
                update = _cancel_stop(state, {}, stage=name)
                if events is not None:
                    events.stage(name, "failed", error=CANCELLED)
                return update
            if events is None:
                return _bounded(name, node, state)
            events.stage(name, "started")
            try:
                update = _bounded(name, node, state)
            except Exception:
                events.stage(name, "failed", error="unexpected_error")
                raise
            changes = update if isinstance(update, dict) else {}
            error = changes.get("error")
            failed = isinstance(error, str) and bool(error) and error != state.get("error")
            if changes.get("stop_reason") == BUDGET_EXHAUSTED and state.get("stop_reason") != BUDGET_EXHAUSTED:
                failed, error = True, BUDGET_EXHAUSTED
            if changes.get("stop_reason") == CANCELLED and state.get("stop_reason") != CANCELLED:
                failed, error = True, CANCELLED
            events.stage(name, "failed" if failed else "completed", error=error if failed else None)
            approval = changes.get("approval")
            if isinstance(approval, dict) and approval.get("status") == "pending":
                events.approval(
                    "requested",
                    action_id=approval.get("action_id"),
                    action_type=approval.get("action_type"),
                    stage=name,
                )
            if name == "finish":
                if "decision_records" in changes:
                    events.decision(changes["decision_records"])
                stop = changes.get("error") if changes.get("error") == "persistence_unavailable" else state.get("stop_reason")
                if not isinstance(stop, str):
                    stop = state.get("error") if isinstance(state.get("error"), str) else None
                lifecycle = changes.get("lifecycle")
                if isinstance(lifecycle, str):
                    events.terminal(lifecycle, stop_reason=stop)
            return update

        return run

    builder = StateGraph(ResearchState)
    builder.add_node("plan", _observed("plan", plan_node))
    builder.add_node("resume", _observed("resume", resume_node))
    builder.add_node("gather", _observed("gather", gather_node))
    builder.add_node("assess", _observed("assess", assess_node))
    if evidence_judgement:
        builder.add_node("judge", _observed("judge", judge_node))
    builder.add_node("recover", _observed("recover", recover_node))
    builder.add_node("synthesize", _observed("synthesize", synthesize_node))
    builder.add_node("claims", _observed("claims", claims_node))
    builder.add_node("gaps", _observed("gaps", gap_node))
    builder.add_node("hypothesize", _observed("hypothesize", hypothesize_node))
    builder.add_node("critique", _observed("critique", critique_node))
    builder.add_node("experiments", _observed("experiments", experiments_node))
    builder.add_node("verify", _observed("verify", verify_node))
    builder.add_node("task_plan", _observed("task_plan", task_plan_node))
    builder.add_node("physics", _observed("physics", physics_node))
    if method_development is not None:
        builder.add_node("methods", _observed("methods", methods_node))
    builder.add_node("refine", _observed("refine", refine_node))
    builder.add_node("gate", _observed("gate", gate_node))
    builder.add_node("finish", _observed("finish", finish_node))
    def _guard(route: Any) -> Any:
        if budget is None and cancellation is None:
            return route

        def choose(state: ResearchState) -> str:
            return "finish" if state.get("stop_reason") in {BUDGET_EXHAUSTED, CANCELLED} else route(state)

        return choose

    builder.add_conditional_edges(START, _route_from_start, {"plan": "plan", "resume": "resume"})
    builder.add_conditional_edges("resume", _guard(_route_after_resume), {"recover": "recover", "finish": "finish"})
    builder.add_conditional_edges(
        "plan",
        _guard(_route_after_plan),
        {"gather": "gather", "finish": "finish"},
    )
    def _route_gather(state: ResearchState) -> str:
        if _needs_evidence_review(state, require_approval):
            return "gate"
        return _route_after_gather(state)

    builder.add_conditional_edges(
        "gather",
        _guard(_route_gather),
        {"assess": "assess", "finish": "finish", "gate": "gate"},
    )
    after_assess = {"synthesize": "synthesize", "gather": "gather", "recover": "recover", "finish": "finish"}
    if evidence_judgement:
        builder.add_edge("assess", "judge")
        builder.add_conditional_edges("judge", _guard(_route_after_assess), after_assess)
    else:
        builder.add_conditional_edges("assess", _guard(_route_after_assess), after_assess)
    builder.add_conditional_edges(
        "recover",
        _guard(_route_after_recover),
        {"synthesize": "synthesize", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "synthesize",
        _guard(_route_after_synthesize),
        {"claims": "claims", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "claims",
        _guard(_route_after_claims),
        {"gaps": "gaps", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "gaps",
        _guard(_route_after_gaps),
        {"hypothesize": "hypothesize", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "hypothesize",
        _guard(_route_after_hypothesis),
        {"critique": "critique", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "critique",
        _guard(_route_after_critique),
        {"experiments": "experiments", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "experiments",
        _guard(_route_after_experiments),
        {"verify": "verify", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "verify",
        _guard(_route_after_verify),
        {"task_plan": "task_plan", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "task_plan",
        _guard(_route_after_task_plan),
        {"refine": "physics", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "physics",
        _guard(_route_after_physics),
        {"refine": "methods" if method_development is not None else "refine", "finish": "finish"},
    )
    if method_development is not None:
        builder.add_edge("methods", "refine")
    builder.add_edge("refine", "gate")
    builder.add_edge("gate", "finish")
    builder.add_edge("finish", END)
    return builder.compile()


def assess_node(state: ResearchState) -> dict[str, Any]:
    """Apply lexical coverage. This node does not call a model."""
    plan = state.get("plan")
    requirements = plan.get("required_evidence") if isinstance(plan, dict) else None
    if not isinstance(requirements, list):
        requirements = []
    completed = state.get("round") if isinstance(state.get("round"), int) else 0
    if isinstance(completed, bool):
        completed = 0
    try:
        assessment = assess_required_evidence(
            requirements,
            _list_field(state, "chunks"),
            _list_field(state, "graph_quotes"),
            rounds_completed=completed,
        )
    except Exception:
        log_handled_failure(logger, "Research graph assessment failed")
        return {"error": _INSUFFICIENT_EVIDENCE}
    return {"assessment": assessment, "error": None}


def _federated_result_from_evidence(evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in reversed(evidence):
        if not isinstance(item, dict):
            continue
        if item.get("tool") != "federated_scholarly_search":
            continue
        result = item.get("result")
        if isinstance(result, dict):
            return result
    return None


def _gap_payload_from_state(state: ResearchState) -> dict[str, Any] | None:
    for key in ("gap", "gap_artifact"):
        value = state.get(key)
        if isinstance(value, dict) and (value.get("claimed_limitation") or value.get("sources")):
            return value
    formalisation = state.get("problem_formalisation") or state.get("formalisation")
    if isinstance(formalisation, dict):
        gap = formalisation.get("gap_artifact") or formalisation.get("gap")
        if isinstance(gap, dict):
            return gap
    problem = state.get("problem")
    if isinstance(problem, dict) and isinstance(problem.get("gap"), dict):
        return problem["gap"]
    return None


def _queries_for_round(state: ResearchState, this_round: int) -> list[Any]:
    plan = state.get("plan")
    if not isinstance(plan, dict):
        return []
    if this_round == 1:
        queries = plan.get("search_queries")
        raw = queries if isinstance(queries, list) else []
    else:
        raw = _next_queries(state, state.get("assessment"))
    return _cap_queries(state, raw)


def _cap_queries(state: ResearchState, queries: list[Any]) -> list[Any]:
    """Cost-mode gather query caps (economical is thinner than high_rigor)."""
    if not isinstance(queries, list) or not queries:
        return []
    policy = state.get("cost_mode_policy") if isinstance(state.get("cost_mode_policy"), dict) else {}
    cap = policy.get("max_gather_queries")
    if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0:
        prior = [q for q in _list_field(state, "queries_run") if isinstance(q, str)]
        remaining = max(0, cap - len(prior))
        return list(queries)[:remaining]
    return list(queries)


def _next_queries(state: ResearchState, assessment: Any) -> list[str]:
    plan = state.get("plan")
    if not isinstance(plan, dict) or not isinstance(assessment, dict):
        return []
    missing = assessment.get("missing")
    if not isinstance(missing, list):
        return []
    prior = list(plan.get("search_queries") or []) + _list_field(state, "queries_run")
    judgement = state.get("evidence_judgement")
    if isinstance(judgement, dict) and judgement.get("basis") == JUDGEMENT_BASIS:
        targeted = [
            action["query"]
            for action in judgement.get("actions") or []
            if action.get("action") in EXECUTABLE_ACTIONS and isinstance(action.get("query"), str)
        ]
        return refinement_queries(targeted, prior)
    return refinement_queries(missing, prior)


def _extract_new_records(
    envelopes: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if len(envelopes) != len(metadata):
        return {"chunks": [], "graph_quotes": []}
    try:
        return extract_evidence_records(envelopes, metadata)
    except Exception:
        log_handled_failure(logger, "Research graph evidence extraction failed")
        return {"chunks": [], "graph_quotes": []}


def _list_field(state: ResearchState, key: str) -> list[Any]:
    value = state.get(key)
    return list(value) if isinstance(value, list) else []


def _failed_envelope(tool: str) -> dict[str, Any]:
    return {"tool": tool, "ok": False, "result": None, "error": _EVIDENCE_FAILED}


def _execution_failed(envelope: Any) -> bool:
    """Executor failure, or a retrieval result that explicitly reports ``ok: false``.

    A successful retrieval with ``found: false`` stays a normal empty result.
    Other tools use inner ``ok`` for domain outcomes as well as execution
    errors, so only retrieval's explicit failure is read through the envelope.
    """
    if not isinstance(envelope, dict) or envelope.get("ok") is not True:
        return True
    if envelope.get("tool") != "retrieve_evidence":
        return False
    result = envelope.get("result")
    return isinstance(result, dict) and result.get("ok") is False


def _is_optional_gather_tool(envelope: Any) -> bool:
    return isinstance(envelope, dict) and envelope.get("tool") in _OPTIONAL_GATHER_TOOLS


def _core_gather_failed(evidence: list[Any]) -> bool:
    """True when a non-optional gather tool failed.

    Optional scholarly connector failures (unknown tool, grant refusal, empty
    federated result) must not force ``gather → finish`` when core retrieval
    succeeded — that path skipped the approval gate (E2.2 / RT-02).
    """
    for item in evidence:
        if _is_optional_gather_tool(item):
            continue
        if _execution_failed(item):
            return True
    return False


def _classify_gather_outcome(
    evidence: list[Any], *, core_failed: bool
) -> dict[str, Any]:
    """Explicit gather classification for routing and approval context."""
    items = [item for item in evidence if isinstance(item, dict)]
    core = [item for item in items if not _is_optional_gather_tool(item)]
    optional = [item for item in items if _is_optional_gather_tool(item)]
    optional_failed = [item for item in optional if _execution_failed(item)]
    found = _found_evidence(items)
    core_bad = bool(core_failed or _core_gather_failed(core))
    if core_bad:
        # Mixed core success + failure retains found evidence as partial, not success.
        status = "partial" if found else "failed"
    elif not core:
        status = "empty"
    elif found:
        status = "partial" if optional_failed else "succeeded"
    else:
        status = "empty"
    return {
        "status": status,
        "core_count": len(core),
        "optional_count": len(optional),
        "optional_failed_count": len(optional_failed),
        "found_evidence": found,
        "core_failed": core_bad,
    }


def _needs_evidence_review(state: dict[str, Any], require_approval: bool) -> bool:
    """True when core gather is empty/failed/partial-core and approval is required.

    Optional-tool-only partial (core succeeded) must not divert here — that is the
    E2.2 path to assess → … → experiment_execution.
    """
    if not require_approval:
        return False
    if state.get("lifecycle") in {"interrupted", "paused", "rejected"}:
        return False
    outcome = state.get("gather_outcome")
    if not isinstance(outcome, dict):
        return False
    status = outcome.get("status")
    if status == "empty":
        return True
    if status == "failed":
        return True
    if status == "partial" and outcome.get("core_failed") is True:
        return True
    return False


def _references_are_cited(synthesis: SynthesisResult, evidence: list[dict[str, Any]]) -> bool:
    cited = _citation_ids(evidence)
    return all(reference in cited for reference in synthesis.evidence_references)


def _ids_from_compact_evidence(compact: list[dict[str, Any]]) -> set[str]:
    """Paper/chunk ids actually shown to the synthesizer."""
    cited: set[str] = set()
    for row in compact:
        if not isinstance(row, dict):
            continue
        _add_identifier(cited, row.get("paper_id"))
        _add_identifier(cited, row.get("chunk_id"))
    return cited


def _retain_citeable_references(
    synthesis: SynthesisResult,
    citeable: set[str],
) -> SynthesisResult | None:
    """Keep only references the synthesizer was allowed to cite.

    Invented titles / plan strings are dropped. If nothing citeable remains,
    synthesis is rejected as an invalid evidence reference.
    """
    kept = [
        reference.strip()
        for reference in synthesis.evidence_references
        if isinstance(reference, str) and reference.strip() and reference.strip() in citeable
    ]
    if not kept:
        return None
    if kept == list(synthesis.evidence_references):
        return synthesis
    payload = synthesis.model_dump()
    payload["evidence_references"] = kept
    claims = payload.get("claims")
    if isinstance(claims, list):
        cleaned_claims: list[dict[str, Any]] = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            row = dict(claim)
            for key in (
                "supporting_references",
                "contradicting_references",
                "unresolved_references",
                "cited_references",
            ):
                refs = row.get(key)
                if isinstance(refs, list):
                    row[key] = [
                        item.strip()
                        for item in refs
                        if isinstance(item, str) and item.strip() and item.strip() in citeable
                    ]
            cleaned_claims.append(row)
        payload["claims"] = cleaned_claims
    return SynthesisResult.model_validate(payload)


def _citation_ids(evidence: list[dict[str, Any]]) -> set[str]:
    """Paper and chunk ids from successful tool results that actually found evidence."""
    cited: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        result = item.get("result")
        if not isinstance(result, dict) or result.get("found") is not True:
            continue
        if result.get("ok") is False:
            continue
        tool = item.get("tool")
        if tool == "search_papers":
            _add_paper_ids(cited, result.get("papers"))
        elif tool == "retrieve_evidence":
            _add_evidence_ids(cited, result.get("evidence"))
        elif tool == "federated_scholarly_search":
            # Only materialized passages are citeable — not title/metadata hits.
            _add_evidence_ids(cited, result.get("passages"))
        elif tool == "query_research_graph":
            for relationship in result.get("relationships") or []:
                if isinstance(relationship, dict):
                    _add_evidence_ids(cited, relationship.get("evidence"))
        elif tool == "get_paper_details":
            _add_paper_ids(cited, [result.get("paper")])
    return cited


def _add_paper_ids(cited: set[str], papers: Any) -> None:
    if not isinstance(papers, list):
        return
    for paper in papers:
        if isinstance(paper, dict):
            _add_identifier(cited, paper.get("id"))


def _add_evidence_ids(cited: set[str], evidence_items: Any) -> None:
    if not isinstance(evidence_items, list):
        return
    for item in evidence_items:
        if not isinstance(item, dict):
            continue
        _add_identifier(cited, item.get("paper_id"))
        _add_identifier(cited, item.get("chunk_id"))


def _add_identifier(cited: set[str], value: Any) -> None:
    if isinstance(value, str) and value.strip():
        cited.add(value)


def _found_evidence(evidence: list[dict[str, Any]]) -> bool:
    """True when gather produced citeable passage/chunk evidence.

    Catalog hits from ``search_papers`` alone are not sufficient. Synthesis and
    recovery treat empty retrieval (``retrieve_evidence`` found=false with no
    graph-linked passages) as insufficient evidence even when the paper catalog
    matched titles.
    """
    for item in evidence:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        result = item.get("result")
        if not isinstance(result, dict) or result.get("found") is not True:
            continue
        if result.get("ok") is False:
            continue
        tool = item.get("tool")
        if tool == "retrieve_evidence":
            rows = result.get("evidence") or []
            if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
                return True
        elif tool == "federated_scholarly_search":
            rows = result.get("passages") or []
            if isinstance(rows, list) and any(
                isinstance(row, dict)
                and isinstance(row.get("text"), str)
                and row["text"].strip()
                and row.get("content_kind") in {"abstract", "full_text"}
                for row in rows
            ):
                return True
        elif tool == "query_research_graph":
            for relationship in result.get("relationships") or []:
                if not isinstance(relationship, dict):
                    continue
                rows = relationship.get("evidence") or []
                if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
                    return True
    return False


def _slim_gather_envelope(envelope: Any) -> Any:
    """Drop oversized scholarly payloads before they enter graph state."""
    if not isinstance(envelope, dict):
        return envelope
    tool = envelope.get("tool")
    result = envelope.get("result")
    if tool != "federated_scholarly_search" or not isinstance(result, dict):
        return envelope
    slim_result = dict(result)
    slim_result.pop("evidence_store", None)
    passages = slim_result.get("passages")
    if isinstance(passages, list):
        trimmed: list[dict[str, Any]] = []
        for row in passages[:_GATHER_MAX_PASSAGES]:
            if not isinstance(row, dict):
                continue
            item = dict(row)
            text = item.get("text")
            if isinstance(text, str) and len(text) > _GATHER_MAX_PASSAGE_CHARS:
                item["text"] = text[:_GATHER_MAX_PASSAGE_CHARS]
            trimmed.append(item)
        slim_result["passages"] = trimmed
    materialize = slim_result.get("materialize")
    if isinstance(materialize, dict):
        materialize = dict(materialize)
        materialize.pop("materialized", None)
        materialize.pop("evidence_store", None)
        passages = materialize.get("passages")
        if isinstance(passages, list):
            materialize["passages"] = slim_result.get("passages") or passages[:_GATHER_MAX_PASSAGES]
        slim_result["materialize"] = materialize
    out = dict(envelope)
    out["result"] = slim_result
    return out


def _compact_synthesis_evidence(state: ResearchState) -> list[dict[str, Any]]:
    """Build a synthesizer-safe evidence list from assessed chunks.

    Prefers ``state['chunks']`` (lexical assessor input). Falls back to slim
    retrieve/scholarly passage rows when chunks were not populated.
    """
    compact: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(row: dict[str, Any]) -> None:
        chunk_id = row.get("chunk_id")
        paper_id = row.get("paper_id")
        text = row.get("text")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            return
        if not isinstance(paper_id, str) or not paper_id.strip():
            return
        if not isinstance(text, str) or not text.strip():
            return
        if chunk_id in seen:
            return
        seen.add(chunk_id)
        compact.append(
            {
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "paper_title": row.get("paper_title"),
                "page_start": row.get("page_start"),
                "page_end": row.get("page_end"),
                "section": row.get("section"),
                "content_kind": row.get("content_kind"),
                "score": row.get("score"),
                "text": text[:_SYNTHESIS_MAX_CHARS],
            }
        )

    for chunk in _list_field(state, "chunks"):
        if isinstance(chunk, dict):
            _add(chunk)
        if len(compact) >= _SYNTHESIS_MAX_CHUNKS:
            return compact

    for envelope in _list_field(state, "evidence"):
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            continue
        result = envelope.get("result")
        if not isinstance(result, dict) or result.get("found") is not True:
            continue
        tool = envelope.get("tool")
        rows: list[Any] = []
        if tool == "retrieve_evidence":
            rows = list(result.get("evidence") or [])
        elif tool == "federated_scholarly_search":
            rows = list(result.get("passages") or [])
        for row in rows:
            if isinstance(row, dict):
                _add(row)
            if len(compact) >= _SYNTHESIS_MAX_CHUNKS:
                return compact
    return compact


def _route_after_plan(state: ResearchState) -> str:
    plan = state.get("plan")
    if state.get("error") or not isinstance(plan, dict):
        return "finish"
    return "gather"


def _route_after_gather(state: ResearchState) -> str:
    """Route after gather when evidence review is not required.

    Optional scholarly tool failures must not divert to ``finish`` when core
    retrieval succeeded — otherwise ``require_approval`` never reaches gate
    (E2.2 / RT-02). Empty or core-failed gather finishes when
    ``require_approval=false``; with approval required, ``_route_gather``
    diverts to the evidence-review gate instead (E2.3).
    """
    evidence = state.get("evidence")
    if state.get("error"):
        return "finish"
    if not isinstance(evidence, list) or not evidence:
        return "finish"
    if _core_gather_failed(evidence):
        return "finish"
    # Successful empty core results (all ok, none found) still assess so adaptive
    # stop / recovery can run; synthesize will refuse fabricated evidence.
    return "assess"


def _route_after_assess(state: ResearchState) -> str:
    if state.get("error"):
        return "finish"
    assessment = state.get("assessment")
    if isinstance(assessment, dict) and assessment.get("sufficient") is True:
        return "synthesize"
    completed = state.get("round")
    can_gather_again = (
        isinstance(completed, int)
        and not isinstance(completed, bool)
        and completed < _MAX_GATHER_ROUNDS
        and bool(_cap_queries(state, _next_queries(state, assessment)))
    )
    # Exhaust remaining gather rounds before any stop/recover decision.
    # Adaptive-stop must not synthesize while required evidence is still
    # unresolved: that skipped round-two contracts and produced invalid
    # citation failures on insufficient lexical coverage.
    if can_gather_again:
        return "gather"
    return "recover"


def _adaptive_should_stop(state: ResearchState, assessment: Any) -> bool:
    from efficiency.adaptive_stop import evaluate_adaptive_stop

    policy = state.get("cost_mode_policy") if isinstance(state.get("cost_mode_policy"), dict) else {}
    missing = assessment.get("missing") if isinstance(assessment, dict) else None
    unresolved = len(missing) if isinstance(missing, list) else 0
    decision = evaluate_adaptive_stop(
        cost_mode=policy.get("mode") if isinstance(policy.get("mode"), str) else None,
        rounds_done=int(state.get("round") or 0),
        max_rounds=int(policy.get("max_refinement_rounds") or _MAX_GATHER_ROUNDS),
        queries_run=len([q for q in _list_field(state, "queries_run") if isinstance(q, str)]),
        max_gather_queries=int(policy.get("max_gather_queries") or 32),
        new_evidence_count=0,
        unresolved_required=unresolved,
    )
    return bool(decision.stop and decision.reason != "continue")


def _route_after_recover(state: ResearchState) -> str:
    recovery = state.get("evidence_recovery")
    if state.get("error") or not isinstance(recovery, dict):
        return "finish"
    return "synthesize" if recovery.get("outcome") == "recovered" else "finish"


def _route_from_start(state: ResearchState) -> str:
    return "resume" if state.get("resume_checkpoint") is not None else "plan"


def _route_after_resume(state: ResearchState) -> str:
    return "finish" if state.get("error") else "recover"


def _route_after_synthesize(state: ResearchState) -> str:
    if state.get("error") or not isinstance(state.get("synthesis"), dict):
        return "finish"
    return "claims"


def _route_after_claims(state: ResearchState) -> str:
    claims = state.get("claims")
    if state.get("error") or not isinstance(claims, list) or not claims:
        return "finish"
    return "gaps"


def _route_after_gaps(state: ResearchState) -> str:
    if state.get("error") or not isinstance(state.get("gaps"), dict):
        return "finish"
    return "hypothesize"


def _route_after_hypothesis(state: ResearchState) -> str:
    hypotheses = state.get("hypotheses")
    if state.get("error") or not isinstance(hypotheses, list) or not hypotheses:
        return "finish"
    return "critique"


def _route_after_critique(state: ResearchState) -> str:
    if state.get("error") or not isinstance(state.get("critique"), dict):
        return "finish"
    return "experiments"


def _route_after_experiments(state: ResearchState) -> str:
    # Experiment design/readiness never blocks the rest of the research path by itself;
    # execution remains unavailable. Only hard critique/plan errors finish early.
    if state.get("error"):
        return "finish"
    return "verify"


def _route_after_verify(state: ResearchState) -> str:
    if state.get("error"):
        return "finish"
    return "task_plan"


def _route_after_task_plan(state: ResearchState) -> str:
    plan = state.get("research_task_plan")
    if state.get("error") or not isinstance(plan, dict):
        return "finish"
    return "refine"


def _route_after_physics(state: ResearchState) -> str:
    return "finish" if state.get("error") else "refine"
