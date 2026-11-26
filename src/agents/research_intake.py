"""User-facing entry point: submit a research problem and get an investigation or an explained gap . ``ResearchEntryPoint.submit`` validates a ``ResearchProblem``, records it with provenance, and matches it against
the capabilities this deployment actually has. Routing reads only explicit fields (the declared field, the requested
activities, a named capability); it never infers a field from the question text, and it abstains when more than one
capability could serve. A routed problem runs through the existing research graph; anything else returns a typed
result naming what is missing, with the recorded problem kept so it can be routed again later. Nothing here calls a model directly, generates candidates, runs code, touches the network or spends the experiment
budget. The graph's model adapter, retrieval and capabilities are supplied by the caller. With ``permissions`` set,
every selected capability, its execution class and the model's data classes are checked before the graph is built;
a refusal returns ``refused`` and nothing runs. Registered computation and method development also need a live
authorization record (``execution_authorizer``, ``authorization_journal``, and an ``ExplicitAuthorization``).
Literature planning and retrieval do not. A manifest or a caller-supplied label is not that record."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agents.capability_gaps import enrich_routing_gaps
from agents.decision_report import OUTCOME_MEANINGS, METHOD_OUTCOME_MEANINGS
from agents.evidence_recovery import EVIDENCE_UNRESOLVED
from agents.method_development import CandidateSeed, MeasurePreference, MethodBudget, SuccessCriterion
from agents.method_stage import MethodStageConfig
from agents.research_checkpoint import resume_research
from agents.research_graph import _citation_ids, build_research_graph
from agents.research_refinement import RefinementPolicy
from permissions.policy import LITERATURE_RUN_DATA
from science.independent_validation import canonical_fingerprint
from config.workspace import COMPUTATION_DOMAINS

INTAKE_VERSION = "b6.2"
Activity = Literal["literature", "computation", "method_development"]
ResultStatus = Literal["investigated", "invalid", "refused", "needs_information", "unsupported"]
EntryMode = Literal["idea", "gap", "hybrid"]
ENTRY_MODES: tuple[EntryMode, ...] = ("idea", "gap", "hybrid")
# Both entry modes converge on these artifact kinds in the shared research engine.
SHARED_RESEARCH_ARTIFACT_KINDS: tuple[str, ...] = (
    "research_question",
    "formalisation",
    "evidence_record",
    "claim",
    "hypothesis",
    "method",
    "experiment_spec",
    "execution_record",
    "evaluation_record",
    "verification_record",
    "decision_record",
    "conclusion_record",
)
MAX_TEXT = 4000
MAX_ITEMS = 50
_FIELD = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_MISSING = {
    "literature": ["an evidence source: no retrieval corpus is configured for this deployment"],
    "computation": [
        "registered operations for this field",
        "an experiment template and validator for their inputs",
        "an independent audit of their results",
    ],
    "method_development": [
        "a candidate representation for this field",
        "a validator that checks candidates before evaluation",
        "an evaluation capability with observations and declared measures",
        "a seeding adapter that frames the field's problem",
    ],
}
NON_CLAIMS = [
    "ARC investigated only with the capabilities listed under routing; accepting the question text does not mean other fields are supported.",
    "Selecting a candidate method is not evidence that a hypothesis, or any answer to the question, is true.",
    "Candidates came from the caller, from stated hypotheses, or from a capability's scripted generator; no model proposed them, and a constructed candidate is not a discovery.",
    "No experiment, generated code or network access ran, and the experiment budget is zero.",
]


def _text(value: Any, *, limit: int = MAX_TEXT) -> Any:
    if not isinstance(value, str):
        return value
    value = value.strip()
    if len(value) > limit:
        raise ValueError(f"must be at most {limit} characters")
    return value


class EvidenceReference(BaseModel):
    """Evidence the author already has. Corpus references are checked against what the run retrieved."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["corpus_chunk", "corpus_paper", "dataset", "url", "other"]
    reference: str = Field(min_length=1)
    note: str | None = None

    @field_validator("reference", "note", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return _text(value, limit=1000)


class ResourceLimits(BaseModel):
    """Optional caps that may only tighten the deployment's own limits."""

    model_config = ConfigDict(extra="forbid")

    max_refinement_rounds: int | None = Field(default=None, ge=1)
    max_refinement_tasks: int | None = Field(default=None, ge=1)
    method_budget: MethodBudget | None = None


class SafetyRequest(BaseModel):
    """What the author asks of ARC's controls. Approval can be added; execution and network access cannot be granted."""

    model_config = ConfigDict(extra="forbid")

    require_approval: bool = False
    allow_experiment_execution: bool = False
    allow_code_execution: bool = False
    allow_network: bool = False


class UploadMetadata(BaseModel):
    """Metadata for a user-supplied file. Bytes are not carried on the problem."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    media_type: str | None = None
    digest: str | None = None
    note: str | None = None

    @field_validator("name", "media_type", "digest", "note", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return _text(value, limit=1000)


class IdeaPayload(BaseModel):
    """Mode A — investigate an idea, theory, algorithm, or mechanism."""

    model_config = ConfigDict(extra="forbid")

    equations: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    predictions: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    failure_conditions: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    uploads: list[UploadMetadata] = Field(default_factory=list, max_length=MAX_ITEMS)

    @field_validator("equations", "predictions", "failure_conditions", mode="before")
    @classmethod
    def _items(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        items = [_text(item, limit=1000) for item in value]
        if any(not isinstance(item, str) or not item for item in items):
            raise ValueError("every item must be non-blank text")
        return items

    def has_content(self) -> bool:
        return bool(self.equations or self.predictions or self.failure_conditions or self.uploads)


class GapSourceReference(BaseModel):
    """A paper, DOI, URL, or other handle for Mode B gap investigation."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["doi", "arxiv", "url", "paper_id", "title", "other"]
    value: str = Field(min_length=1)
    note: str | None = None

    @field_validator("value", "note", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return _text(value, limit=1000)


class GapPayload(BaseModel):
    """Mode B — investigate a claimed research gap or limitation."""

    model_config = ConfigDict(extra="forbid")

    sources: list[GapSourceReference] = Field(default_factory=list, max_length=MAX_ITEMS)
    claimed_limitation: str | None = None

    @field_validator("claimed_limitation", mode="before")
    @classmethod
    def _limitation(cls, value: Any) -> Any:
        value = _text(value)
        return value or None

    def has_content(self) -> bool:
        return bool(self.sources or self.claimed_limitation)


class ResearchProblem(BaseModel):
    """A research problem as a person states it. Only the question is required; everything else is optional."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    entry_mode: EntryMode | None = None
    objective: str | None = None
    scope: str | None = None
    domain: str | None = None
    investigation: list[Activity] | None = None
    method_capability: str | None = None
    # A field-specific problem statement in the selected capability's own typed form (for example an algorithm task).
    method_task: dict[str, Any] | None = None
    assumptions: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    constraints: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    idea: IdeaPayload | None = None
    gap: GapPayload | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list, max_length=MAX_ITEMS)
    success_criteria: list[SuccessCriterion] = Field(default_factory=list, max_length=MAX_ITEMS)
    primary: MeasurePreference | None = None
    tie_breaks: list[MeasurePreference] = Field(default_factory=list, max_length=MAX_ITEMS)
    baselines: list[CandidateSeed] = Field(default_factory=list, max_length=MAX_ITEMS)
    candidates: list[CandidateSeed] = Field(default_factory=list, max_length=MAX_ITEMS)
    limits: ResourceLimits = Field(default_factory=ResourceLimits)
    safety: SafetyRequest = Field(default_factory=SafetyRequest)
    cost_mode: str | None = None  # economical | balanced | high_rigor

    @field_validator("question", mode="before")
    @classmethod
    def _question(cls, value: Any) -> Any:
        return _text(value)

    @field_validator("objective", "scope", "method_capability", mode="before")
    @classmethod
    def _optional(cls, value: Any) -> Any:
        value = _text(value)
        return value or None

    @field_validator("domain", mode="before")
    @classmethod
    def _domain(cls, value: Any) -> Any:
        value = _text(value, limit=40)
        if value in (None, ""):
            return None
        if not isinstance(value, str) or not _FIELD.fullmatch(value):
            raise ValueError("must be a lower-case field identifier such as 'physics' or 'computer_science'")
        return value

    @field_validator("assumptions", "constraints", mode="before")
    @classmethod
    def _items(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        items = [_text(item, limit=1000) for item in value]
        if any(not isinstance(item, str) or not item for item in items):
            raise ValueError("every item must be non-blank text")
        return items

    @field_validator("cost_mode", mode="before")
    @classmethod
    def _cost_mode(cls, value: Any) -> Any:
        if value in (None, ""):
            return None
        text = _text(value, limit=40)
        from contracts.enums import COST_MODES

        if text not in COST_MODES:
            raise ValueError("cost_mode must be economical, balanced, or high_rigor")
        return text


def _needs_task(config: MethodStageConfig) -> bool:
    return callable(getattr(config.seeding, "task_issues", None))


@dataclass(frozen=True)
class CapabilityDescriptor:
    """One thing this deployment can do, and what it relies on."""

    name: str
    activity: Activity
    domain: str | None
    evidence_source: str
    validator: str
    representation: str

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "activity": self.activity,
            "domain": self.domain,
            "evidence_source": self.evidence_source,
            "validator": self.validator,
            "representation": self.representation,
        }


def parse_problem(raw: ResearchProblem | dict[str, Any]) -> tuple[ResearchProblem | None, list[dict[str, str]]]:
    """Validate the shape, then the meaning. Errors name the field, a code and what to change."""
    if isinstance(raw, ResearchProblem):
        problem = raw
    else:
        try:
            problem = ResearchProblem.model_validate(raw)
        except ValidationError as exc:
            return None, [
                {"field": ".".join(str(part) for part in error["loc"]) or "problem", "code": error["type"], "message": error["msg"]}
                for error in exc.errors()
            ]
    return problem, _contradictions(problem)


def _contradictions(problem: ResearchProblem) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []

    def add(name: str, code: str, message: str) -> None:
        errors.append({"field": name, "code": code, "message": message})

    if not problem.question:
        add("question", "missing", "State the research question or problem.")
    seen: set[tuple[str, str]] = set()
    bounds: dict[str, dict[str, float]] = {}
    for index, item in enumerate(problem.success_criteria):
        if (item.measure, item.comparator) in seen:
            add(f"success_criteria.{index}", "duplicate_criterion", f"{item.measure} {item.comparator} is declared more than once; keep one threshold.")
        seen.add((item.measure, item.comparator))
        bounds.setdefault(item.measure, {})[item.comparator] = item.threshold
    for measure, bound in bounds.items():
        if "<=" in bound and ">=" in bound and bound[">="] > bound["<="]:
            add(
                "success_criteria",
                "contradictory_criteria",
                f"{measure} must be >= {bound['>=']} and <= {bound['<=']}; no value meets both. Change one threshold.",
            )
    preferences = [problem.primary.measure] if problem.primary else []
    for index, item in enumerate(problem.tie_breaks):
        if item.measure in preferences:
            add(f"tie_breaks.{index}", "duplicate_preference", f"{item.measure} is already used to rank candidates; a tie-break must use another measure.")
        preferences.append(item.measure)
    for name in ("baselines", "candidates"):
        for index, seed in enumerate(getattr(problem, name)):
            if seed.origin != "caller" or seed.source is not None:
                add(f"{name}.{index}", "invalid_origin", "A submitted candidate is caller-supplied; remove its origin and source.")
    keys = [(item.kind, item.reference) for item in problem.evidence]
    if len(set(keys)) != len(keys):
        add("evidence", "duplicate_evidence", "The same evidence reference is listed more than once.")
    if problem.investigation is not None and len(set(problem.investigation)) != len(problem.investigation):
        add("investigation", "duplicate_activity", "An activity is requested more than once.")
    if problem.entry_mode is not None and problem.entry_mode not in ENTRY_MODES:
        add("entry_mode", "invalid_entry_mode", "entry_mode must be idea, gap, or hybrid.")
    if problem.entry_mode == "idea" and problem.gap is not None and problem.gap.has_content() and (
        problem.idea is None or not problem.idea.has_content()
    ):
        add(
            "entry_mode",
            "entry_mode_mismatch",
            "entry_mode is idea but only gap fields were supplied; use entry_mode=gap or hybrid, or clear gap.",
        )
    if problem.entry_mode == "gap" and problem.idea is not None and problem.idea.has_content() and (
        problem.gap is None or not problem.gap.has_content()
    ):
        add(
            "entry_mode",
            "entry_mode_mismatch",
            "entry_mode is gap but only idea fields were supplied; use entry_mode=idea or hybrid, or clear idea.",
        )
    if problem.gap is not None:
        keys = [(item.kind, item.value) for item in problem.gap.sources]
        if len(set(keys)) != len(keys):
            add("gap.sources", "duplicate_gap_source", "The same gap source is listed more than once.")
    return errors


def resolve_entry_mode(problem: ResearchProblem) -> EntryMode:
    """Explicit mode wins; otherwise infer from idea/gap payloads; bare questions default to idea."""
    if problem.entry_mode is not None:
        return problem.entry_mode
    has_idea = problem.idea is not None and problem.idea.has_content()
    has_gap = problem.gap is not None and problem.gap.has_content()
    if has_idea and has_gap:
        return "hybrid"
    if has_gap:
        return "gap"
    return "idea"


def with_resolved_entry_mode(problem: ResearchProblem) -> ResearchProblem:
    mode = resolve_entry_mode(problem)
    if problem.entry_mode == mode:
        return problem
    return problem.model_copy(update={"entry_mode": mode})


def entry_mode_abstentions(problem: ResearchProblem) -> list[dict[str, str]]:
    """Incomplete Mode A/B payloads become needs_information — not invented research."""
    mode = resolve_entry_mode(problem)
    missing: list[dict[str, str]] = []
    if mode == "gap":
        gap = problem.gap
        if gap is None or not gap.has_content():
            missing.append(
                {
                    "field": "gap",
                    "code": "gap_details_required",
                    "message": "Gap-driven research needs a claimed limitation and/or a source (DOI, arXiv id, URL, or paper).",
                }
            )
        elif not gap.claimed_limitation and not gap.sources:
            missing.append(
                {
                    "field": "gap.claimed_limitation",
                    "code": "gap_details_required",
                    "message": "State the claimed limitation or attach at least one prior-art source.",
                }
            )
    if mode == "hybrid":
        idea_ok = problem.idea is not None and problem.idea.has_content()
        gap_ok = problem.gap is not None and problem.gap.has_content()
        if not idea_ok or not gap_ok:
            missing.append(
                {
                    "field": "entry_mode",
                    "code": "hybrid_details_required",
                    "message": "Hybrid mode needs both idea fields (equations/predictions/failure conditions/uploads) and gap fields (limitation and/or sources).",
                }
            )
    return missing


def safety_refusals(problem: ResearchProblem) -> list[dict[str, str]]:
    """Requests ARC's controls do not allow. These are refusals, not judgements about the problem."""
    refused = {
        "allow_experiment_execution": "ARC cannot execute experiments: the experiment budget is zero. Remove the request; experiments can be specified and approved, not run.",
        "allow_code_execution": "ARC does not run generated or candidate code. Remove the request.",
        "allow_network": "ARC does not access the network or download data. Supply evidence through the configured corpus.",
    }
    return [
        {"field": f"safety.{name}", "code": "safety_refused", "message": message}
        for name, message in refused.items()
        if getattr(problem.safety, name)
    ]


def record_intake(problem: ResearchProblem, *, source: str) -> dict[str, Any]:
    """The problem exactly as accepted, its provenance, and what the author left open."""
    dumped = problem.model_dump(mode="json")
    body = {
        "version": INTAKE_VERSION,
        "kind": "research_intake",
        "problem": dumped,
        "problem_fingerprint": canonical_fingerprint(dumped),
        "provenance": {"source": source, "received_via": "agents.research_intake.ResearchEntryPoint", "intake_version": INTAKE_VERSION},
        "unresolved": _unresolved(problem),
    }
    return {**body, "intake_fingerprint": canonical_fingerprint(body)}


def verify_intake(intake: Any) -> list[str]:
    if not isinstance(intake, dict):
        return ["The intake record is not a mapping."]
    problems = []
    body = {key: value for key, value in intake.items() if key != "intake_fingerprint"}
    if canonical_fingerprint(body) != intake.get("intake_fingerprint"):
        problems.append("The intake fingerprint does not match its contents.")
    if canonical_fingerprint(intake.get("problem")) != intake.get("problem_fingerprint"):
        problems.append("The problem fingerprint does not match the problem.")
    return problems


def _unresolved(problem: ResearchProblem) -> list[str]:
    notes = []
    mode = resolve_entry_mode(problem)
    notes.append(f"Entry mode is {mode} (idea and gap modes share the same research graph).")
    if problem.objective is None:
        notes.append("No objective was given; the investigation addresses the question as stated.")
    if problem.scope is None:
        notes.append("No scope was given; each capability states the scope its evidence covers.")
    if problem.domain is None:
        notes.append("No field was declared; only field-neutral capabilities can be selected. ARC does not infer a field from the question text.")
    if not problem.success_criteria:
        notes.append("No success criteria were given; criteria used by any capability are its declared defaults, marked as proposed.")
    if not problem.baselines:
        notes.append("No baselines were given; baselines used by any capability are its declared defaults, marked as proposed.")
    if not problem.evidence:
        notes.append("No evidence was supplied; evidence comes only from the configured corpus.")
    if mode in {"idea", "hybrid"} and (problem.idea is None or not problem.idea.has_content()):
        notes.append("Idea mode has no equations, predictions, failure conditions, or upload metadata yet; ARC will formalise from the question and assumptions alone.")
    if mode in {"gap", "hybrid"} and problem.gap is not None and problem.gap.sources and not problem.gap.claimed_limitation:
        notes.append("Gap sources were given without an explicit claimed limitation; ARC will treat verifying the stated gap as part of the investigation.")
    for item in problem.evidence:
        if item.kind == "dataset":
            notes.append(f"Dataset {item.reference} is recorded, but no capability reads external datasets.")
        elif item.kind == "url":
            notes.append(f"URL {item.reference} is recorded, but ARC does not access the network.")
        elif item.kind == "other":
            notes.append(f"Reference {item.reference} is recorded, but no capability reads it.")
    if problem.gap is not None:
        for item in problem.gap.sources:
            if item.kind in {"url", "doi", "arxiv"}:
                notes.append(
                    f"Gap source {item.kind}:{item.value} is recorded for prior-art planning; live retrieval stays grant-gated and is not enabled by intake alone."
                )
    if problem.objective or problem.scope:
        notes.append("The stated objective and scope are recorded and passed to the planner, report and method development.")
    if problem.assumptions or problem.constraints:
        notes.append("Assumptions and constraints are recorded and passed to the planner, report and method development.")
    return notes


def problem_formalisation(problem: ResearchProblem) -> dict[str, Any]:
    """Declared research fields that must reach planning and reporting"""
    mode = resolve_entry_mode(problem)
    idea = problem.idea.model_dump(mode="json") if problem.idea is not None else None
    gap = problem.gap.model_dump(mode="json") if problem.gap is not None else None
    return {
        "entry_mode": mode,
        "entry_mode_explicit": problem.entry_mode is not None,
        "shared_artifact_kinds": list(SHARED_RESEARCH_ARTIFACT_KINDS),
        "objective": problem.objective,
        "scope": problem.scope,
        "domain": problem.domain,
        "assumptions": list(problem.assumptions),
        "constraints": list(problem.constraints),
        "success_criteria": [item.model_dump(mode="json") for item in problem.success_criteria],
        "baselines": [item.model_dump(mode="json") for item in problem.baselines],
        "idea": idea,
        "gap": gap,
        "idea_artifact": {
            "kind": "idea_formalisation",
            "present": bool(problem.idea is not None and problem.idea.has_content()),
            "equations": list(problem.idea.equations) if problem.idea else [],
            "predictions": list(problem.idea.predictions) if problem.idea else [],
            "failure_conditions": list(problem.idea.failure_conditions) if problem.idea else [],
            "uploads": [item.model_dump(mode="json") for item in problem.idea.uploads] if problem.idea else [],
        }
        if mode in {"idea", "hybrid"}
        else None,
        "gap_artifact": {
            "kind": "gap_formalisation",
            "present": bool(problem.gap is not None and problem.gap.has_content()),
            "claimed_limitation": problem.gap.claimed_limitation if problem.gap else None,
            "sources": [item.model_dump(mode="json") for item in problem.gap.sources] if problem.gap else [],
            "baseline_count": len(problem.baselines),
        }
        if mode in {"gap", "hybrid"}
        else None,
        "cost_mode": problem.cost_mode or "balanced",
    }


def _adapter_authorizer(adapter: Any) -> Any:
    """The authorizer gating ``adapter``: its own, or its router's when it is a routed model."""
    authorizer = getattr(adapter, "authorizer", None)
    if authorizer is not None:
        return authorizer
    return getattr(getattr(adapter, "router", None), "authorizer", None)


def _model_identities(adapter: Any) -> list[Any]:
    """Every model identity a call through ``adapter`` can reach. A routed model has one per built provider."""
    providers = getattr(getattr(adapter, "router", None), "providers", None)
    if isinstance(providers, dict) and providers:
        return [provider.identity for provider in providers.values()]
    identity = getattr(adapter, "identity", None)
    return [identity] if identity is not None else []


@dataclass
class ResearchEntryPoint:
    """One deployment of ARC: its model adapter, evidence source, enabled capabilities and limits."""

    adapter: Any
    executor: Any = None
    computation_domains: frozenset[str] = frozenset()
    method_capabilities: tuple[MethodStageConfig, ...] = ()
    checkpoint_store: Any = None
    persistence: Any = None
    require_approval: bool = True
    evidence_judgement: bool = True
    max_refinement_rounds: int = 1
    max_refinement_tasks: int = 2
    graph_options: dict[str, Any] = field(default_factory=dict)
    # A permissions.PermissionAuthorizer. When set, the adapter must be gated by the same authorizer.
    permissions: Any = None
    # One budget.manager.BudgetManager for this run. The adapter and executor must be gated by it.
    budget: Any = None
    # One observability.RunEventRecorder for this run, shared with the provider and executor.
    events: Any = None
    # A runtime.manager.Cancellation. Checked at graph node boundaries; unset runs are not cancellable.
    cancellation: Any = None
    # Live authorizer, file journal, and explicit principal decision for in-process execution.
    # Literature planning and retrieval do not use these. A label or a manifest is not a decision.
    execution_authorizer: Any = None
    authorization_journal: Any = None
    explicit_authorization: Any = None
    # Callables supplied by composition. The entry point does not name a domain.
    domain_runners: tuple[Any, ...] = ()
    # Optional CP-02 registry used only to name matching manifests for gaps (WF-08). Never auto-enables.
    capability_registry: Any = None

    def __post_init__(self) -> None:
        if self.permissions is not None:
            if not callable(getattr(self.permissions, "check_capability", None)):
                raise ValueError("permissions must be a PermissionAuthorizer")
            if _adapter_authorizer(self.adapter) is not self.permissions:
                raise ValueError("With permissions set, the adapter must be a model provider gated by the same authorizer")
        if self.budget is not None:
            if getattr(self.adapter, "budget", None) is not self.budget:
                raise ValueError("the model is not gated by the entry point's budget")
            if self.executor is not None and getattr(self.executor, "budget", None) is not self.budget:
                raise ValueError("the tool executor is not gated by the entry point's budget")
        unknown = set(self.computation_domains) - COMPUTATION_DOMAINS
        if unknown:
            raise ValueError(f"No registered operations exist for {', '.join(sorted(unknown))}")
        if any(not isinstance(config, MethodStageConfig) for config in self.method_capabilities):
            raise ValueError("method_capabilities must be MethodStageConfig instances")
        self.computation_domains = frozenset(self.computation_domains)
        self.method_capabilities = tuple(self.method_capabilities)


    @staticmethod
    def _method_name(config: MethodStageConfig) -> str:
        return f"method_development:{config.capability.domain}:{config.capability.representation}"

    def capabilities(self) -> list[CapabilityDescriptor]:
        found = []
        if self.executor is not None:
            found.append(
                CapabilityDescriptor(
                    name="literature_review",
                    activity="literature",
                    domain=None,
                    evidence_source="the configured retrieval corpus",
                    validator="verbatim quote checks and claim labels",
                    representation="retrieved passages, claims, one hypothesis and its critique",
                )
            )
        for domain in sorted(self.computation_domains):
            found.append(
                CapabilityDescriptor(
                    name=f"registered_operations:{domain}",
                    activity="computation",
                    domain=domain,
                    evidence_source="registered in-process operations",
                    validator="experiment templates and independent audits",
                    representation="template parameters of a registered operation",
                )
            )
        for config in self.method_capabilities:
            capability = config.capability
            found.append(
                CapabilityDescriptor(
                    name=self._method_name(config),
                    activity="method_development",
                    domain=capability.domain,
                    evidence_source="observations supplied by the capability",
                    validator=f"{capability.representation} validation and E1 decisions",
                    representation=capability.representation,
                )
            )
        return found

    def route(self, problem: ResearchProblem) -> dict[str, Any]:
        """Match the problem to capabilities by its explicit fields only; abstain rather than guess."""
        available = self.capabilities()
        notes: list[str] = []
        if problem.investigation is not None:
            activities = list(problem.investigation)
            if "literature" not in activities:
                activities.insert(0, "literature")
                notes.append("Every ARC investigation starts from the configured corpus, so the literature review was added.")
        else:
            activities = ["literature"]
            served = {item.activity for item in available if item.domain is not None and item.domain == problem.domain}
            method_inputs = bool(
                problem.candidates or problem.baselines or problem.success_criteria or problem.primary or problem.tie_breaks or problem.method_task
            )
            if "computation" in served:
                activities.append("computation")
            method_configs = [config for config in self.method_capabilities if config.capability.domain == problem.domain]
            if method_inputs or any(not _needs_task(config) for config in method_configs):
                activities.append("method_development")
            elif method_configs:
                notes.append(
                    f"Method development in {problem.domain} needs a typed task ('method_task'); none was given, so it was not selected."
                )
            if problem.domain is not None and not served:
                notes.append(
                    f"ARC has no capability specific to {problem.domain}; only the field-neutral literature review applies."
                )
        selected: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []
        abstentions: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        if problem.method_task is not None and "method_development" not in activities:
            errors.append({"field": "method_task", "code": "not_used", "message": "A task was given but method development was not requested; request it or remove the task."})
        for activity in activities:
            if activity != "literature" and problem.domain is None:
                abstentions.append(
                    {
                        "activity": activity,
                        "reason": "no_field_declared",
                        "message": f"{activity} needs a declared field; ARC will not guess one from the question text. Set 'domain'.",
                    }
                )
                continue
            matches = [item for item in available if item.activity == activity and item.domain in (None, problem.domain)]
            if activity == "method_development" and problem.method_capability is not None:
                matches = [item for item in matches if item.representation == problem.method_capability]
            if not matches:
                gaps.append(
                    {
                        "activity": activity,
                        "domain": problem.domain,
                        "reason": "no_capability",
                        "missing": list(_MISSING[activity]),
                    }
                )
            elif len(matches) > 1:
                abstentions.append(
                    {
                        "activity": activity,
                        "reason": "ambiguous",
                        "options": [item.name for item in matches],
                        "message": f"More than one capability could serve {activity}; name one with 'method_capability'.",
                    }
                )
            elif activity == "method_development":
                kind, items = self._task_check(problem, matches[0])
                if kind == "selected":
                    selected += items
                elif kind == "gap":
                    gaps += items
                elif kind == "abstain":
                    abstentions += items
                else:
                    errors += items
            else:
                selected.append(matches[0].describe())
        status = "invalid" if errors else "needs_information" if abstentions else "unsupported" if gaps else "routed"
        return {
            "status": status,
            "activities": activities,
            "selected": selected,
            "gaps": gaps,
            "abstentions": abstentions,
            "errors": errors,
            "notes": notes,
            "available": [item.describe() for item in available],
        }

    def _task_check(self, problem: ResearchProblem, match: CapabilityDescriptor) -> tuple[str, list[dict[str, Any]]]:
        """Whether the matched method capability can take this problem's typed task, by the capability's own rules."""
        config = next(item for item in self.method_capabilities if self._method_name(item) == match.name)
        if not _needs_task(config):
            if problem.method_task is None:
                return "selected", [match.describe()]
            return "invalid", [{"field": "method_task", "code": "not_accepted", "message": f"{match.name} takes no typed task; remove 'method_task'."}]
        if problem.method_task is None:
            return "abstain", [
                {
                    "activity": "method_development",
                    "reason": "task_required",
                    "message": f"{match.name} needs a typed task in 'method_task'; ARC will not derive one from the question text.",
                }
            ]
        issues = config.seeding.task_issues(problem.method_task)
        invalid = [item for item in issues if item["code"] != "outside_capability"]
        if invalid:
            return "invalid", [
                {"field": "method_task" if item["field"] == "task" else f"method_task.{item['field']}", "code": item["code"], "message": item["message"]}
                for item in invalid
            ]
        if issues:
            return "gap", [
                {"activity": "method_development", "domain": problem.domain, "reason": "outside_capability", "missing": [item["message"] for item in issues]}
            ]
        return "selected", [match.describe()]


    def submit(self, raw: ResearchProblem | dict[str, Any], *, source: str = "caller", run_id: str | None = None) -> dict[str, Any]:
        """Validate, record, route and, when supported, investigate one problem."""
        problem, errors = parse_problem(raw)
        if problem is None or errors:
            return _result("invalid", None, errors=errors)
        problem = with_resolved_entry_mode(problem)
        intake = record_intake(problem, source=source)
        refusals = safety_refusals(problem)
        if refusals:
            return _result("refused", intake, errors=refusals)
        limit_errors = self._limit_errors(problem)
        if limit_errors:
            return _result("invalid", intake, errors=limit_errors)
        mode_gaps = entry_mode_abstentions(problem)
        if mode_gaps:
            return _result("needs_information", intake, errors=mode_gaps)
        routing = enrich_routing_gaps(self.route(problem), registry=self.capability_registry)
        if routing["status"] != "routed":
            return _result(routing["status"], intake, routing=routing, errors=routing["errors"], permissions=self._permission_record())
        denied = self._permission_denials(routing)
        if denied:
            return _result("refused", intake, routing=routing, errors=denied, permissions=self._permission_record())
        return self._investigate(problem, intake, routing, run_id)

    def _permission_denials(self, routing: dict[str, Any]) -> list[dict[str, str]]:
        """Check every selected capability, its execution class and the model's data before anything runs."""
        if self.permissions is None:
            return []
        decisions = []
        for item in routing["selected"]:
            decisions.append(self.permissions.check_capability(item["activity"]))
            if item["activity"] in ("computation", "method_development"):
                decisions.append(self.permissions.check_execution("in_process_registered"))
        identities = _model_identities(self.adapter)
        if not identities:
            decisions.append(self.permissions.check_model_call(None, LITERATURE_RUN_DATA))
        for identity in identities:
            decisions.append(
                self.permissions.check_model_call(identity.provider, LITERATURE_RUN_DATA, locality=identity.locality)
            )
        return [
            {"field": f"permissions.{decision.action}", "code": decision.reason, "message": f"{decision.target}: {decision.message}"}
            for decision in decisions
            if not decision.allowed
        ]

    def _permission_record(self) -> dict[str, Any] | None:
        return None if self.permissions is None else self.permissions.record()

    def resubmit(self, intake: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
        """Route a previously recorded problem again, for example after a capability was added."""
        problems = verify_intake(intake)
        if problems:
            raise ValueError("; ".join(problems))
        return self.submit(intake["problem"], source=intake["provenance"]["source"], run_id=run_id)

    def resume(self, result: dict[str, Any], decision: dict[str, Any] | None = None) -> dict[str, Any]:
        """Continue a paused/interrupted run from its stored checkpoint without rerunning earlier stages."""
        if self.checkpoint_store is None:
            raise ValueError("Resuming needs the deployment's checkpoint store")
        intake = result.get("intake")
        problems = verify_intake(intake)
        run = result.get("run") or {}
        if problems or not run.get("run_id") or not run.get("checkpoint_id"):
            raise ValueError("; ".join(problems) or "The result has no stored checkpoint to resume")
        checkpoint = self.checkpoint_store.load(run["run_id"], run["checkpoint_id"])
        if checkpoint.question != intake["problem"]["question"]:
            raise ValueError("The checkpoint belongs to a different problem")
        resumed = resume_research(
            checkpoint,
            store=self.checkpoint_store,
            decision=decision,
            executor=self.executor,
            budget=self.budget,
            permissions_prior=result.get("permissions") if isinstance(result.get("permissions"), dict) else None,
            permissions_current=self._permission_record(),
        )
        prior = result.get("artifacts") or {}
        state = {**resumed, "research_report": prior.get("research_report"), "synthesis": prior.get("synthesis")}
        return _investigated(intake, result["routing"], state, resumed_from=checkpoint.checkpoint_id, permissions=self._permission_record())

    def _limit_errors(self, problem: ResearchProblem) -> list[dict[str, str]]:
        errors = []
        limits = problem.limits
        for name, ceiling in (("max_refinement_rounds", self.max_refinement_rounds), ("max_refinement_tasks", self.max_refinement_tasks)):
            value = getattr(limits, name)
            if value is not None and value > ceiling:
                errors.append(
                    {"field": f"limits.{name}", "code": "exceeds_deployment_limit", "message": f"{name} may be at most {ceiling} in this deployment."}
                )
        if limits.method_budget is not None:
            ceilings = [config.budget for config in self.method_capabilities if config.capability.domain == problem.domain]
            for key, value in limits.method_budget.model_dump().items():
                ceiling = min((getattr(budget, key) for budget in ceilings), default=None)
                if ceiling is not None and value > ceiling:
                    errors.append(
                        {
                            "field": f"limits.method_budget.{key}",
                            "code": "exceeds_deployment_limit",
                            "message": f"{key} may be at most {ceiling} in this deployment.",
                        }
                    )
        return errors

    def _cost_policy(self, problem: ResearchProblem) -> Any:
        from efficiency.cost_policy import resolve_cost_mode_policy

        return resolve_cost_mode_policy(problem.cost_mode)

    def _graph_refinement_policy(self, problem: ResearchProblem) -> RefinementPolicy:
        """The refinement policy ``build_research_graph`` will store for this problem."""
        limits = problem.limits
        options = self.graph_options
        cost = self._cost_policy(problem)
        rounds = limits.max_refinement_rounds
        if rounds is None:
            rounds = options.get("max_refinement_rounds", cost.max_refinement_rounds)
        if rounds is None:
            rounds = self.max_refinement_rounds
        tasks = limits.max_refinement_tasks
        if tasks is None:
            tasks = options.get("max_refinement_tasks", self.max_refinement_tasks)
        return RefinementPolicy(
            max_rounds=max(1, int(rounds)),
            max_tasks=max(1, int(tasks)),
            max_task_attempts=options.get("max_task_attempts", 1),
            max_planning_attempts=options.get("max_refinement_planning_attempts", 1),
            max_stalls=options.get("max_stalls", 1),
        )

    def _begin_before_calls(
        self,
        run_id: str,
        question: str,
        policy: RefinementPolicy,
        formalisation: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Persist the run before any model or tool call. A disabled service does nothing."""
        if self.persistence is None or not getattr(self.persistence, "enabled", False):
            return None
        try:
            self.persistence.begin_run(
                run_id=run_id,
                question=question,
                configuration=self.persistence.run_configuration(
                    policy.model_dump(),
                    formalisation=formalisation,
                ),
                stage="plan",
            )
        except Exception as exc:
            from persistence.errors import PersistenceError

            if isinstance(exc, PersistenceError):
                return {
                    "error": "persistence_unavailable",
                    "lifecycle": "failed",
                    "stop_reason": "persistence_unavailable",
                    "status": "failed",
                    "follow_up_executed": False,
                }
            raise
        return None

    def _investigate(self, problem: ResearchProblem, intake: dict[str, Any], routing: dict[str, Any], run_id: str | None) -> dict[str, Any]:
        chosen = {item["activity"]: item for item in routing["selected"]}
        method = None
        if "method_development" in chosen:
            name = chosen["method_development"]["name"]
            config = next(item for item in self.method_capabilities if self._method_name(item) == name)
            budget = problem.limits.method_budget or config.budget
            method = MethodStageConfig(capability=config.capability, seeding=config.seeding, budget=budget)
        domains = {chosen[key]["domain"] for key in ("computation", "method_development") if key in chosen} & self.computation_domains
        policy = self._graph_refinement_policy(problem)
        formalisation = problem_formalisation(problem)
        run_id = run_id or f"run-{uuid.uuid4().hex[:16]}"
        recorder_run = getattr(self.events, "run_id", None)
        if isinstance(recorder_run, str) and recorder_run != run_id:
            raise ValueError("the event recorder belongs to a different run")
        # The run row has to exist before the graph's first model or tool call, so a reservation is durable.
        failure = self._begin_before_calls(run_id, problem.question, policy, formalisation=formalisation)
        if failure is not None:
            return _investigated(intake, routing, failure, permissions=self._permission_record())
        from science.physics_workflow import catalogs_for_domains

        cost_policy = self._cost_policy(problem)
        # Hypothesis candidate count is independent of method_budget.max_candidates.
        max_hypothesis_candidates = self.graph_options.get("max_candidates", cost_policy.max_candidates)
        if not isinstance(max_hypothesis_candidates, int) or max_hypothesis_candidates < 1:
            max_hypothesis_candidates = cost_policy.max_candidates
        max_hypothesis_candidates = max(max_hypothesis_candidates, cost_policy.max_candidates) if problem.cost_mode == "high_rigor" else min(
            max_hypothesis_candidates, cost_policy.max_candidates
        )
        # Apply cost-mode router preference when the adapter exposes a ModelRouter.
        router = getattr(self.adapter, "router", None)
        if router is not None and hasattr(router, "set_cost_mode_policy"):
            router.set_cost_mode_policy(cost_policy.record())
        graph = build_research_graph(
            self.adapter,
            self.executor,
            evidence_judgement=self.evidence_judgement,
            computation_domains=domains,
            operation_catalogs=catalogs_for_domains(domains),
            max_refinement_rounds=policy.max_rounds,
            max_refinement_tasks=policy.max_tasks,
            max_planning_attempts=int(self.graph_options.get("max_planning_attempts", 3)),
            max_candidates=max_hypothesis_candidates,
            max_subquestions=cost_policy.max_subquestions,
            checkpoint_store=self.checkpoint_store,
            require_approval=self.require_approval or problem.safety.require_approval,
            run_id=run_id,
            persistence=self.persistence,
            method_development=method,
            events=self.events,
            budget=self.budget,
            cancellation=self.cancellation,
            execution_authorizer=self.execution_authorizer if self.execution_authorizer is not None else self.permissions,
            authorization_journal=self.authorization_journal,
            explicit_authorization=self.explicit_authorization,
            **{
                key: value
                for key, value in self.graph_options.items()
                if key not in {"max_refinement_rounds", "max_refinement_tasks", "max_planning_attempts", "max_candidates", "max_subquestions", "cost_mode_policy"}
            },
        )
        initial: dict[str, Any] = {
            "question": problem.question,
            "problem_context": formalisation,
            "cost_mode_policy": cost_policy.record(),
        }
        if method is not None:
            initial["method_seeds"] = [seed.model_dump(mode="json", exclude={"origin", "source"}) for seed in problem.candidates]
            initial["method_preferences"] = {
                "assumptions": list(problem.assumptions),
                "constraints": list(problem.constraints),
                "success_criteria": [item.model_dump(mode="json") for item in problem.success_criteria],
                "primary": problem.primary.model_dump(mode="json") if problem.primary else None,
                "tie_breaks": [item.model_dump(mode="json") for item in problem.tie_breaks],
                "baselines": [item.model_dump(mode="json") for item in problem.baselines],
                "task": problem.method_task,
            }
        outcome = graph.invoke(initial)
        if isinstance(outcome, dict):
            for runner in self.domain_runners:
                runner(
                    outcome,
                    run_id=run_id,
                    question=problem.question,
                    authorizer=self.execution_authorizer if self.execution_authorizer is not None else self.permissions,
                    journal=self.authorization_journal,
                    explicit=self.explicit_authorization,
                )
        return _investigated(intake, routing, outcome, permissions=self._permission_record())




def _result(
    status: ResultStatus,
    intake: dict[str, Any] | None,
    *,
    errors: list[dict[str, str]] | None = None,
    routing: dict[str, Any] | None = None,
    run: dict[str, Any] | None = None,
    findings: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    evidence_check: dict[str, Any] | None = None,
    permissions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "version": INTAKE_VERSION,
        "kind": "research_investigation",
        "status": status,
        "intake": intake,
        "errors": list(errors or []),
        "routing": routing,
        "run": run,
        "findings": findings,
        "evidence_check": evidence_check,
        "artifacts": artifacts,
        "unresolved": list((intake or {}).get("unresolved") or []),
        "non_claims": list(NON_CLAIMS),
        "experiment_executed": False,
        "established": False,
    }
    if permissions is not None:
        body["permissions"] = permissions
    body["lines"] = _lines(body)
    return {**body, "result_fingerprint": canonical_fingerprint(body)}


def _investigated(
    intake: dict[str, Any],
    routing: dict[str, Any],
    state: dict[str, Any],
    *,
    resumed_from: str | None = None,
    permissions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run = {
        "run_id": state.get("run_id"),
        "lifecycle": state.get("lifecycle") or state.get("status"),
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "error": state.get("error"),
        "checkpoint_id": state.get("saved_checkpoint_id") or state.get("checkpoint_id"),
        "approval": state.get("approval"),
        "resumed_from": resumed_from,
    }
    artifacts = {
        "synthesis": state.get("synthesis"),
        "hypotheses": state.get("hypotheses"),
        "research_report": state.get("research_report"),
        "decision_records": state.get("decision_records"),
        "decision_report": state.get("decision_report"),
        "method_development": state.get("method_development"),
        "ari_plan": state.get("ari_plan"),
        "ari_plan_history": state.get("ari_plan_history"),
        "ari_evidence": state.get("ari_evidence"),
        "ari_synthesis": state.get("ari_synthesis"),
        "ari_gaps": state.get("ari_gaps"),
        "nmd_hypotheses": state.get("nmd_hypotheses"),
        "nmd_methods": state.get("nmd_methods"),
        "nmd_assessments": state.get("nmd_assessments"),
        "exp_lifecycle": state.get("exp_lifecycle"),
        "exp_design": state.get("exp_design"),
        "exp_readiness": state.get("exp_readiness"),
        "exp_evaluations": state.get("exp_evaluations"),
        "exp_comparisons": state.get("exp_comparisons"),
        "exp_reproducibility": state.get("exp_reproducibility"),
        "iv_lifecycle": state.get("iv_lifecycle"),
        "iv_verification": state.get("iv_verification"),
        "iv_counterexamples": state.get("iv_counterexamples"),
        "iv_decision": state.get("iv_decision"),
        "iv_revision": state.get("iv_revision"),
        "iv_iteration_index": state.get("iv_iteration_index"),
        "iv_fingerprint_history": state.get("iv_fingerprint_history"),
        "rejected_candidates": state.get("rejected_candidates"),
    }
    declared = {item["reference"] for item in intake["problem"]["evidence"] if item["kind"] in {"corpus_chunk", "corpus_paper"}}
    cited = _citation_ids(state["evidence"]) if isinstance(state.get("evidence"), list) else set()
    evidence_check = {"retrieved": sorted(declared & cited), "not_retrieved": sorted(declared - cited)} if declared else None
    return _result(
        "investigated",
        intake,
        routing=routing,
        run=run,
        findings=_findings(state),
        artifacts=artifacts,
        evidence_check=evidence_check,
        permissions=permissions,
    )


def _findings(state: dict[str, Any]) -> dict[str, Any]:
    records = state.get("decision_records") if isinstance(state.get("decision_records"), dict) else {}
    decisions = records.get("decisions") or []
    question = next((item for item in decisions if item["subject"]["kind"] == "question"), None)
    hypotheses = [
        {"subject_id": item["subject"]["subject_id"], "statement": item["subject"]["statement"], "outcome": item["outcome"], "meaning": OUTCOME_MEANINGS[item["outcome"]]}
        for item in decisions
        if item["subject"]["kind"] == "hypothesis"
    ]
    stage = state.get("method_development") if isinstance(state.get("method_development"), dict) else None
    method = None
    if stage is not None:
        record = stage.get("record") or {}
        method = {
            "status": stage.get("status"),
            "reason": stage.get("reason"),
            "outcome": stage.get("outcome"),
            "meaning": METHOD_OUTCOME_MEANINGS.get(stage.get("outcome") or "", ""),
            "selected": (record.get("selection") or {}).get("candidate_id"),
            "declared_framing": stage.get("declared_framing") or [],
        }
        generation = (stage.get("seeding") or {}).get("generation")
        if generation is not None:
            method["generated"] = {"generator": generation["generator"], "accepted": generation["accepted"], "rejected": generation["rejected"]}
    lifecycle = state.get("lifecycle") or state.get("status")
    categories = []
    if state.get("stop_reason") == EVIDENCE_UNRESOLVED or state.get("error") == "Insufficient evidence":
        categories.append({"category": "insufficient_evidence", "detail": "The corpus did not supply the evidence the question needs."})
    elif state.get("error"):
        categories.append({"category": "run_failed", "detail": str(state["error"])})
    if lifecycle == "paused":
        categories.append({"category": "awaiting_approval", "detail": "The run paused for a human decision on a consequential action; nothing ran."})
    if lifecycle == "rejected":
        categories.append({"category": "approval_refused", "detail": "An approval was refused. A refusal is not evidence about any hypothesis."})
    for item in hypotheses:
        if item["outcome"] == "refuted":
            categories.append({"category": "scientific_rejection", "detail": f"{item['subject_id']} was refuted within the scope of its checks."})
        elif item["outcome"] == "blocked":
            categories.append({"category": "blocked", "detail": f"A required check on {item['subject_id']} could not run."})
    if stage is not None and stage.get("status") == "unavailable":
        categories.append({"category": "capability_unavailable", "detail": f"Method development did not run: {stage.get('reason')}."})
    return {
        "question": None if question is None else {"outcome": question["outcome"], "meaning": OUTCOME_MEANINGS[question["outcome"]]},
        "hypotheses": hypotheses,
        "method_development": method,
        "categories": categories,
    }


def _lines(body: dict[str, Any]) -> list[str]:
    status = body["status"]
    lines = [f"Status: {status}."]
    lines += [f"Input {item['field']}: {item['message']} ({item['code']})" for item in body["errors"]]
    routing = body["routing"]
    if routing:
        lines += [f"Capability used: {item['name']} ({item['activity']})." for item in routing["selected"]]
        lines += [f"Missing for {item['activity']} in {item['domain']}: {'; '.join(item['missing'])}." for item in routing["gaps"]]
        lines += [f"Abstained on {item['activity']}: {item['message']}" for item in routing["abstentions"]]
        lines += [f"Note: {text}" for text in routing["notes"]]
    run = body["run"]
    if run:
        lines.append(f"Run {run['run_id']}: lifecycle {run['lifecycle']}, stop reason {run['stop_reason'] or 'none'}.")
        if run["lifecycle"] == "paused":
            lines.append(f"Resume from checkpoint {run['checkpoint_id']} with an approval decision.")
    findings = body["findings"]
    if findings:
        if findings["question"]:
            lines.append(f"Question: {findings['question']['outcome']}. {findings['question']['meaning']}")
        lines += [f"{item['subject_id']}: {item['outcome']}. {item['meaning']}" for item in findings["hypotheses"]]
        method = findings["method_development"]
        if method:
            detail = f"{method['outcome']}. {method['meaning']}" if method["outcome"] else f"{method['status']} ({method['reason']})."
            lines.append(f"Method development: {detail}")
            if method.get("generated"):
                made = method["generated"]
                lines.append(f"Generated candidates: {made['accepted']} accepted, {made['rejected']} rejected by {made['generator']} (scripted; no model).")
        lines += [f"Finding type {item['category']}: {item['detail']}" for item in findings["categories"]]
    check = body["evidence_check"]
    if check and check["not_retrieved"]:
        lines.append(f"Supplied evidence not retrieved in this run: {', '.join(check['not_retrieved'])}.")
    lines += [f"Unresolved: {text}" for text in body["unresolved"]]
    for request in (body.get("permissions") or {}).get("pending_approvals") or []:
        grant = f" Grant needed: {request['required_grant']}." if request["grantable"] else " No grant can allow it."
        lines.append(f"Permission refused for {request['action']} {request['target']} ({request['reason']}).{grant}")
    if status != "investigated" and body["intake"]:
        lines.append(f"The problem is recorded (fingerprint {body['intake']['problem_fingerprint'][:16]}) and can be routed again later.")
    lines += [f"Non-claim: {text}" for text in body["non_claims"]]
    return lines
