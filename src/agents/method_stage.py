"""The research-graph stage that runs method development  on what the run already holds. The stage reads the question, the proposed hypotheses, the critique, the retrieved evidence and the run's computation
summary from graph state. A domain seeding adapter decides whether its capability can pose a problem from them and
which seeds it can defensibly convert; anything it cannot convert is listed with the reason. The stage then builds a
``ProblemSpecification``, applies a budget fixed when the graph was built, and calls ``develop_methods``. Nothing here generates candidates (an adapter may, through a domain generator whose report the stage keeps), calls
a model, runs candidate code or spends the experiment budget. When no
capability applies or no seed exists, the stage says so and the engine is not called; the hypotheses and their
evidence stay as they were."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.decision_record import ArtifactRef, EvidenceKind
from agents.method_development import (
    CandidateSeed,
    MeasurePreference,
    MethodBudget,
    MethodCapability,
    ProblemSpecification,
    SuccessCriterion,
    develop_methods,
    verify_record,
)
from science.independent_validation import canonical_fingerprint

METHOD_STAGE_VERSION = "b6.0"
METHOD_STAGE_KIND = "method_development_stage"
DEFAULT_METHOD_BUDGET = MethodBudget(max_candidates=8, max_revisions=4, max_depth=3)
StageStatus = Literal["completed", "unavailable"]
STAGE_LIMITATIONS = [
    "The stage ran only on seeds the capability could convert; it did not search for or invent candidates.",
    "Candidate decisions concern the candidates within the capability's scope; they are not decisions about the question or any hypothesis.",
]
GENERATED_STAGE_LIMITATION = (
    "Some seeds were constructed by the capability's scripted generator from its representation's primitives and declared "
    "strategies; no model proposed them, and constructing a candidate is not evidence that it is new."
)


class ProblemFraming(BaseModel):
    """The field-specific part of a problem, chosen by a seeding adapter before any candidate is evaluated."""

    model_config = ConfigDict(extra="forbid")

    objective: str
    scope: str
    required_evidence: list[EvidenceKind] = Field(min_length=1)
    success_criteria: list[SuccessCriterion] = Field(min_length=1)
    primary: MeasurePreference
    resolution: float = Field(gt=0)
    tie_breaks: list[MeasurePreference] = Field(default_factory=list)
    baselines: list[CandidateSeed] = Field(min_length=1)
    evidence: list[ArtifactRef] = Field(default_factory=list)
    domain_inputs: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class StageInputs:
    """Read-only view of the graph state the stage and its adapter may use."""

    question: str
    hypotheses: list[dict[str, Any]]
    critique: dict[str, Any] | None
    evidence_ids: list[str]
    computation: dict[str, Any] | None
    caller_seeds: list[Any]
    # What the person who posed the problem declared: assumptions, constraints, and optionally criteria,
    # measures and baselines that replace the adapter's defaults.
    preferences: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SeedingResult:
    """What an adapter could make of the run: a framing and seeds, or the reason it could not."""

    supported: bool
    reason: str | None = None
    framing: ProblemFraming | None = None
    seeds: list[CandidateSeed] = field(default_factory=list)
    unconverted: list[dict[str, Any]] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)
    # A generator's report (every construction, accepted or rejected with a typed reason), when the adapter has one.
    generation: dict[str, Any] | None = None


class MethodSeeding(Protocol):
    """The boundary that turns run artifacts into a problem framing and candidate seeds for one capability.

    An adapter that needs a typed task from the problem's author also offers ``task_issues(task)``, returning
    field-level issues (``outside_capability`` for a well-formed request it cannot serve); intake routes by it.
    """

    domain: str

    def seed(self, inputs: StageInputs) -> SeedingResult: ...


@dataclass(frozen=True)
class MethodStageConfig:
    """A capability, its seeding adapter and the budget, fixed when the graph is built."""

    capability: MethodCapability
    seeding: MethodSeeding
    budget: MethodBudget = DEFAULT_METHOD_BUDGET

    def __post_init__(self) -> None:
        raw = self.budget.model_dump() if isinstance(self.budget, MethodBudget) else self.budget
        object.__setattr__(self, "budget", MethodBudget.model_validate(raw))
        if self.seeding.domain != self.capability.domain:
            raise ValueError(f"Seeding adapter domain {self.seeding.domain} does not match capability domain {self.capability.domain}")


def _active_proposed_hypotheses(raw: Any) -> list[dict[str, Any]]:
    """Leaf hypotheses only — prior revisions stay in state for lineage, not for reseeding."""
    items = [
        item
        for item in (raw if isinstance(raw, list) else [])
        if isinstance(item, dict) and item.get("kind") == "proposed" and isinstance(item.get("record"), dict)
    ]
    superseded = {
        str(item.get("parent_id") or item.get("revision_of"))
        for item in items
        if isinstance(item.get("parent_id") or item.get("revision_of"), str)
    }
    superseded.discard("")
    leaves = [
        item
        for item in items
        if not isinstance(item.get("hypothesis_id"), str) or item["hypothesis_id"] not in superseded
    ]
    return leaves if leaves else items


def stage_inputs(state: dict[str, Any]) -> StageInputs:
    """Collect the stage's inputs. Hypothesis subject ids match the decision records (``hypothesis-<n>``)."""
    hypotheses = []
    for index, item in enumerate(_active_proposed_hypotheses(state.get("hypotheses"))):
        hypotheses.append(
            {
                "subject_id": f"hypothesis-{index + 1}",
                "record": item["record"],
                "fingerprint": canonical_fingerprint(item["record"]),
            }
        )
    from agents.research_graph import _citation_ids

    evidence = state.get("evidence")
    evidence_ids = sorted(_citation_ids(evidence if isinstance(evidence, list) else []))
    critique = state.get("critique")
    # The graph keeps every registered computation's summary under this key, algorithm operations included.
    computation = state.get("physics")
    seeds = state.get("method_seeds")
    preferences = state.get("method_preferences")
    return StageInputs(
        question=str(state.get("question") or "").strip(),
        hypotheses=hypotheses,
        critique=critique if isinstance(critique, dict) else None,
        evidence_ids=evidence_ids,
        computation=computation if isinstance(computation, dict) else None,
        caller_seeds=list(seeds) if isinstance(seeds, list) else [],
        preferences={key: value for key, value in preferences.items() if value} if isinstance(preferences, dict) else {},
    )


def run_method_stage(
    state: dict[str, Any],
    config: MethodStageConfig,
    *,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run the stage once and return its fingerprinted output. Never raises for an unsupported run."""
    inputs = stage_inputs(state)
    if not inputs.hypotheses:
        return _stage(config, "unavailable", "no_proposed_hypothesis")
    from permissions.authorization import authorize_in_process

    reason = authorize_in_process(
        authorizer,
        journal,
        explicit,
        activity="method_development",
        question=inputs.question,
        run_id=run_id,
        requester="method_stage",
    )
    if reason is not None:
        return _stage(config, "unavailable", reason)
    computation = explicit.get("computation") if isinstance(explicit, Mapping) else None
    token = None
    if computation is not None:
        from science.registry import bind_registered_computation

        token = bind_registered_computation(
            authorizer,
            journal,
            computation,
            question=inputs.question,
            run_id=run_id,
            requester="method_stage",
        )
    try:
        return _finish_method_stage(config, inputs)
    finally:
        if token is not None:
            from science.registry import reset_registered_computation

            reset_registered_computation(token)


def _finish_method_stage(config: MethodStageConfig, inputs: Any) -> dict[str, Any]:
    seeding = config.seeding.seed(inputs)
    summary = _seeding_summary(seeding)
    if not seeding.supported or seeding.framing is None:
        return _stage(config, "unavailable", seeding.reason or "capability_not_applicable", seeding=summary)
    if not seeding.seeds:
        return _stage(config, "unavailable", "no_candidate_seeds", seeding=summary)
    applied = sorted(set(inputs.preferences) & set(_OVERRIDES))
    try:
        problem = build_problem(inputs, seeding.framing, config)
    except ValidationError as exc:
        return _stage(
            config, "unavailable", "invalid_problem", seeding=summary, issues=[item["msg"] for item in exc.errors()], applied=applied
        )
    record = develop_methods(problem, seeding.seeds, config.capability)
    limitations = list(STAGE_LIMITATIONS)
    if any(seed.origin == "generated" for seed in seeding.seeds):
        limitations[0] = GENERATED_STAGE_LIMITATION
    return _stage(config, "completed", None, seeding=summary, record=record, applied=applied, limitations=limitations)


# Framing fields a problem's author may declare; when declared they replace the adapter's defaults.
_OVERRIDES = ("success_criteria", "primary", "tie_breaks", "baselines")


def build_problem(inputs: StageInputs, framing: ProblemFraming, config: MethodStageConfig) -> ProblemSpecification:
    """Common problem fields from the run; field-specific ones from the adapter's framing, unless the author declared
    them; the budget from the config."""
    assumptions: list[str] = []
    declared = inputs.preferences
    for text in [*(declared.get("assumptions") or []), *(text for item in inputs.hypotheses for text in item["record"].get("assumptions") or [])]:
        if isinstance(text, str) and text.strip() and text.strip() not in assumptions:
            assumptions.append(text.strip())
    constraints = [f"Declared: {text}" for text in declared.get("constraints") or [] if isinstance(text, str) and text.strip()]
    constraints += [
        f"Critique ({weakness.get('severity')}): {weakness.get('issue')}"
        for weakness in (inputs.critique or {}).get("weaknesses") or []
        if isinstance(weakness, dict) and isinstance(weakness.get("issue"), str)
    ]
    evidence = [ArtifactRef(kind="hypothesis", reference=item["subject_id"], fingerprint=item["fingerprint"]) for item in inputs.hypotheses]
    if inputs.critique is not None:
        evidence.append(ArtifactRef(kind="critique", reference="critique", fingerprint=canonical_fingerprint(inputs.critique)))
    cited = sorted({ref for item in inputs.hypotheses for ref in item["record"].get("evidence_references") or [] if ref in inputs.evidence_ids})
    evidence += [ArtifactRef(kind="retrieved_evidence", reference=ref) for ref in cited]
    evidence += framing.evidence
    fields = framing.model_dump(mode="json", exclude={"evidence"})
    fields.update({key: declared[key] for key in _OVERRIDES if key in declared})
    identity = canonical_fingerprint({"question": inputs.question, "evidence": [ref.model_dump(mode="json") for ref in evidence], "framing": fields})
    return ProblemSpecification(
        problem_id=f"problem-{identity[:16]}",
        domain=config.capability.domain,
        question=inputs.question or "(no question)",
        assumptions=assumptions,
        constraints=constraints,
        evidence=evidence,
        budget=config.budget,
        **fields,
    )


def _seeding_summary(seeding: SeedingResult) -> dict[str, Any]:
    summary = {
        "supported": seeding.supported,
        "reason": seeding.reason,
        "seeds": [
            {"origin": seed.origin, "source": seed.source.model_dump(mode="json") if seed.source else None, "rationale": seed.rationale}
            for seed in seeding.seeds
        ],
        "unconverted": list(seeding.unconverted),
        "needs": list(seeding.needs),
    }
    # Only present for adapters with a generator, so earlier stage outputs keep their fingerprints.
    if seeding.generation is not None:
        summary["generation"] = seeding.generation
    return summary


def _stage(
    config: MethodStageConfig,
    status: StageStatus,
    reason: str | None,
    *,
    seeding: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
    issues: list[str] | None = None,
    applied: list[str] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    capability = config.capability
    body: dict[str, Any] = {
        "version": METHOD_STAGE_VERSION,
        "kind": METHOD_STAGE_KIND,
        "status": status,
        "reason": reason,
        "capability": {"domain": capability.domain, "representation": capability.representation, "version": capability.version},
        "budget": config.budget.model_dump(),
        "seeding": seeding,
        "issues": list(issues or []),
        "outcome": record["outcome"] if record else None,
        "record": record,
        "limitations": list(limitations or STAGE_LIMITATIONS),
        "experiment_executed": False,
        "established": False,
    }
    # Only present when the author declared framing fields, so stages without them keep their fingerprints.
    if applied:
        body["declared_framing"] = applied
    return {**body, "stage_fingerprint": canonical_fingerprint(body)}


def unavailable_stage(config: MethodStageConfig, reason: str) -> dict[str, Any]:
    return _stage(config, "unavailable", reason)


def verify_stage(stage: Any) -> list[str]:
    """Problems with a stored stage output: a changed body, an invalid record, or a claim the stage never makes."""
    if not isinstance(stage, dict):
        return ["The stage output is not a mapping."]
    problems: list[str] = []
    body = {key: value for key, value in stage.items() if key != "stage_fingerprint"}
    if canonical_fingerprint(body) != stage.get("stage_fingerprint"):
        problems.append("The stage fingerprint does not match its contents.")
    if stage.get("experiment_executed") is not False or stage.get("established") is not False:
        problems.append("The stage claims an executed experiment or an established result.")
    record = stage.get("record")
    if record is not None:
        if not isinstance(record, dict):
            return [*problems, "The stage record is not a mapping."]
        problems += verify_record(record)
        if record.get("experiment_executed") is not False or record.get("established") is not False or record.get("validated") is not False:
            problems.append("The record claims an executed experiment or an established or validated result.")
        if stage.get("outcome") != record.get("outcome"):
            problems.append("The stage outcome differs from its record.")
    return problems
