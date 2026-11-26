"""Field-neutral method development: construct, check, diagnose, revise, compare and select candidates (, B.6, C6). The engine owns the problem specification, candidate lineage, the bounded revision loop, baseline comparison,
selection against predeclared criteria, and the run record. A domain capability owns everything field-specific:
the candidate representation, static validation, identity of candidates, evaluation checks, and the diagnosis that
proposes revisions. Decisions come from the E1 decision function; the engine never declares an outcome. Nothing here generates or runs code, calls a model, or spends the experiment budget. A selected candidate met the
predeclared criteria within its scope. It is not validated, established, reproduced elsewhere, or novel."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.decision_record import (
    ArtifactRef,
    CheckerIdentity,
    CheckResult,
    CheckScope,
    DecisionRecord,
    DecisionSubject,
    Dependency,
    EvidenceKind,
    ReviewerLedger,
    decide,
    reviewer_entry,
)
from agents.decision_report import render_decision_report
from science.independent_validation import canonical_fingerprint

METHOD_DEVELOPMENT_VERSION = "c6.0"
MAX_CANDIDATES = 50
MAX_REVISIONS = 50
MAX_DEPTH = 10
NON_CLAIMS = [
    "A selected candidate met the predeclared criteria within its stated scope; it is not validated, established or reproduced independently.",
    "Novelty was not assessed; nothing here is a discovery claim.",
    "Candidates came from declared seeds, a domain generator's scripted constructions and domain transformations; the engine invented none of them, and no model proposed, ranked or preferred them.",
    "A hypothesis-derived seed restates a stated hypothesis, which may itself be model-written; it was checked like any other candidate, not trusted.",
]
Outcome = Literal["candidate_selected", "tied", "no_candidate_met_criteria", "blocked", "rejected"]


def _nonblank(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


class SuccessCriterion(BaseModel):
    """A measurable condition declared before any candidate is evaluated."""

    model_config = ConfigDict(extra="forbid")

    measure: str
    comparator: Literal["<=", ">="]
    threshold: float

    @field_validator("measure")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    def met(self, value: float | None) -> bool:
        if value is None:
            return False
        return value <= self.threshold if self.comparator == "<=" else value >= self.threshold


class MeasurePreference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measure: str
    direction: Literal["minimize", "maximize"]

    @field_validator("measure")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class MethodBudget(BaseModel):
    """Bounds on the loop. Baselines do not count against ``max_candidates``."""

    model_config = ConfigDict(extra="forbid")

    max_candidates: int = Field(ge=1, le=MAX_CANDIDATES)
    max_revisions: int = Field(ge=0, le=MAX_REVISIONS)
    max_depth: int = Field(ge=0, le=MAX_DEPTH)


class CandidateSeed(BaseModel):
    """A starting candidate or baseline: a domain-owned payload, why it is worth trying, and where it came from.

    ``caller`` seeds were supplied by whoever started the run; ``hypothesis`` seeds were converted from a stated
    hypothesis; ``generated`` seeds were constructed by a domain generator, whose ``source`` names the strategy.
    None is invented by the engine.
    """

    model_config = ConfigDict(extra="forbid")

    payload: dict[str, Any]
    rationale: str
    origin: Literal["caller", "hypothesis", "generated"] = "caller"
    source: ArtifactRef | None = None

    @field_validator("rationale")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class ProblemSpecification(BaseModel):
    """A field-neutral research problem. Criteria, measures and baselines are fixed here, before results exist."""

    model_config = ConfigDict(extra="forbid")

    problem_id: str
    domain: str
    question: str
    objective: str
    scope: str
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    evidence: list[ArtifactRef] = Field(default_factory=list)
    required_evidence: list[EvidenceKind] = Field(min_length=1)
    success_criteria: list[SuccessCriterion] = Field(min_length=1)
    primary: MeasurePreference
    # Differences in a measure no larger than this are ties; a candidate must beat a baseline by more.
    resolution: float = Field(gt=0)
    tie_breaks: list[MeasurePreference] = Field(default_factory=list)
    baselines: list[CandidateSeed] = Field(min_length=1)
    budget: MethodBudget
    domain_inputs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("problem_id", "domain", "question", "objective", "scope")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    @model_validator(mode="after")
    def _distinct(self) -> "ProblemSpecification":
        if len(set(self.required_evidence)) != len(self.required_evidence):
            raise ValueError("duplicate evidence kind")
        return self

    def fingerprint(self) -> str:
        return canonical_fingerprint(self.model_dump(mode="json"))


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: dict[str, Any]
    rationale: str

    @field_validator("rationale")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class DiagnosisFinding(BaseModel):
    """What the domain found wrong with a candidate, the observations behind it, and the revisions it justifies."""

    model_config = ConfigDict(extra="forbid")

    weakness: str
    evidence: list[str] = Field(default_factory=list)
    revisions: list[Revision] = Field(default_factory=list)

    @field_validator("weakness")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class CandidateEvaluation(BaseModel):
    """A domain's evaluation of one candidate: measures, E1 check results and supporting artifacts."""

    model_config = ConfigDict(extra="forbid")

    measures: dict[str, float] = Field(default_factory=dict)
    checks: list[CheckResult] = Field(min_length=1)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)


class CapabilityUnavailable(RuntimeError):
    """The domain could not obtain what evaluation needs (data, an instrument, a tool). Says nothing about any candidate."""


@dataclass(frozen=True)
class Observations:
    """Domain data used for evaluation. Only ``reference``, ``fingerprint`` and ``summary`` enter the record."""

    reference: str
    fingerprint: str
    summary: dict[str, Any]
    data: Any = field(default=None, compare=False)


class MethodCapability(Protocol):
    """The boundary between the shared engine and one field. Every field-specific decision is made behind it."""

    domain: str
    representation: str
    version: str

    def problem_issues(self, problem: ProblemSpecification) -> list[str]: ...

    def observations(self, problem: ProblemSpecification) -> Observations: ...

    def validate(self, problem: ProblemSpecification, payload: dict[str, Any]) -> list[str]: ...

    def canonical_key(self, problem: ProblemSpecification, payload: dict[str, Any]) -> str: ...

    def evaluate(
        self, problem: ProblemSpecification, candidate_id: str, payload: dict[str, Any], observations: Observations
    ) -> CandidateEvaluation: ...

    def diagnose(
        self,
        problem: ProblemSpecification,
        payload: dict[str, Any],
        evaluation: CandidateEvaluation,
        observations: Observations,
        shortfalls: list[str],
    ) -> DiagnosisFinding: ...

    def generator_dependencies(self) -> list[Dependency]: ...

    def reviewers(self) -> list[dict[str, Any]]: ...

    def limitations(self, problem: ProblemSpecification) -> list[str]: ...


@dataclass
class _Pending:
    role: Literal["baseline", "candidate"]
    origin: Literal["baseline", "caller_seed", "hypothesis_seed", "generated_seed", "revision"]
    payload: dict[str, Any]
    rationale: str
    parent_id: str | None = None
    diagnosis_id: str | None = None
    depth: int = 0
    source: dict[str, Any] | None = None


_LINEAGE = ("candidate_id", "role", "origin", "payload", "rationale", "parent_id", "diagnosis_id", "depth")


def _lineage(item: dict[str, Any]) -> dict[str, Any]:
    # ``source`` is fingerprinted only when present, so records written before it existed still verify.
    body = {key: item[key] for key in _LINEAGE}
    if item.get("source") is not None:
        body["source"] = item["source"]
    return body


def _candidate(pending: _Pending, candidate_id: str, *, status: str, **extra: Any) -> dict[str, Any]:
    body = {
        "candidate_id": candidate_id,
        "role": pending.role,
        "origin": pending.origin,
        "payload": pending.payload,
        "rationale": pending.rationale,
        "parent_id": pending.parent_id,
        "diagnosis_id": pending.diagnosis_id,
        "depth": pending.depth,
        **({"source": pending.source} if pending.source is not None else {}),
    }
    return {
        **body,
        "status": status,
        "issues": extra.get("issues", []),
        "duplicate_of": extra.get("duplicate_of"),
        "canonical_key": extra.get("canonical_key"),
        "fingerprint": canonical_fingerprint(body),
    }


def develop_methods(
    problem: ProblemSpecification | dict[str, Any],
    seeds: list[CandidateSeed | dict[str, Any]],
    capability: MethodCapability,
) -> dict[str, Any]:
    """Run one bounded method-development investigation and return its fingerprinted record."""
    problem = problem if isinstance(problem, ProblemSpecification) else ProblemSpecification.model_validate(problem)
    seeds = [seed if isinstance(seed, CandidateSeed) else CandidateSeed.model_validate(seed) for seed in seeds]
    run = _Run(problem, seeds, capability)
    return run.execute()


class _Run:
    def __init__(self, problem: ProblemSpecification, seeds: list[CandidateSeed], capability: MethodCapability) -> None:
        self.problem = problem
        self.seeds = seeds
        self.capability = capability
        self.candidates: list[dict[str, Any]] = []
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.decisions: dict[str, DecisionRecord] = {}
        self.diagnoses: list[dict[str, Any]] = []
        self.comparisons: list[dict[str, Any]] = []
        self.shortfalls: dict[str, list[str]] = {}
        self.notes: list[str] = []
        self.observations: Observations | None = None
        self.revisions = 0
        self.evaluated = 0


    def execute(self) -> dict[str, Any]:
        issues = self._problem_issues()
        if issues:
            return self._record("rejected", "problem_rejected", issues=issues)
        generator = list(self.capability.generator_dependencies())
        self.ledger = ReviewerLedger(
            generator=generator,
            entries=[reviewer_entry(generator=generator, **fields) for fields in self.capability.reviewers()],
        )
        pending = deque(
            [_Pending("baseline", "baseline", seed.payload, seed.rationale) for seed in self.problem.baselines]
            + [
                _Pending(
                    "candidate",
                    f"{seed.origin}_seed",
                    seed.payload,
                    seed.rationale,
                    source=seed.source.model_dump(mode="json") if seed.source else None,
                )
                for seed in self.seeds
            ]
        )
        try:
            self.observations = self.capability.observations(self.problem)
        except CapabilityUnavailable as exc:
            for item in pending:
                self._blocked(item, str(exc) or type(exc).__name__)
            return self._record("blocked", "observations_unavailable")
        stop_reason = "no_pending_candidates"
        keys: dict[str, str] = {}
        while pending:
            item = pending.popleft()
            if item.role == "candidate" and self.evaluated >= self.problem.budget.max_candidates:
                stop_reason = "candidate_budget_exhausted"
                for left in [item, *pending]:
                    self.candidates.append(_candidate(left, self._next_id(), status="not_evaluated"))
                break
            self._step(item, keys, pending)
        selection = self._select()
        outcome: Outcome = {"selected": "candidate_selected", "tied": "tied"}.get(selection["status"], "no_candidate_met_criteria")
        return self._record(outcome, stop_reason, selection=selection)

    def _problem_issues(self) -> list[str]:
        issues: list[str] = []
        if self.problem.domain != self.capability.domain:
            issues.append(f"Problem domain {self.problem.domain} is not served by the {self.capability.domain} capability.")
        if not self.seeds:
            issues.append("No candidate seed was given, so there is nothing to develop.")
        if not issues:
            issues += self.capability.problem_issues(self.problem)
        return issues

    def _next_id(self) -> str:
        return f"cand-{len(self.candidates) + 1:03d}"

    def _step(self, item: _Pending, keys: dict[str, str], pending: deque[_Pending]) -> None:
        candidate_id = self._next_id()
        issues = self.capability.validate(self.problem, item.payload)
        if issues:
            self.candidates.append(_candidate(item, candidate_id, status="invalid", issues=issues))
            return
        key = self.capability.canonical_key(self.problem, item.payload)
        if key in keys:
            self.candidates.append(_candidate(item, candidate_id, status="duplicate", duplicate_of=keys[key], canonical_key=key))
            return
        keys[key] = candidate_id
        record = _candidate(item, candidate_id, status="evaluated", canonical_key=key)
        self.candidates.append(record)
        evaluation = self.capability.evaluate(self.problem, candidate_id, item.payload, self.observations)
        if item.role == "candidate":
            self.evaluated += 1
        self.evaluations[candidate_id] = evaluation.model_dump(mode="json")
        self.decisions[candidate_id] = self._decide(record, evaluation.checks)
        if item.role == "baseline":
            return
        shortfalls = self._shortfalls(candidate_id, evaluation)
        self.shortfalls[candidate_id] = shortfalls
        if shortfalls:
            self._revise(item, candidate_id, evaluation, shortfalls, pending)

    def _decide(self, record: dict[str, Any], checks: list[CheckResult]) -> DecisionRecord:
        subject = DecisionSubject(
            subject_id=record["candidate_id"],
            kind="candidate",
            statement=f"{record['role'].capitalize()} {record['candidate_id']} ({self.capability.representation}) meets the objective: {self.problem.objective}",
            scope=self.problem.scope,
            required_evidence=list(self.problem.required_evidence),
        )
        provenance = [ArtifactRef(kind="candidate", reference=record["candidate_id"], fingerprint=record["fingerprint"])]
        provenance.append(ArtifactRef(kind="problem", reference=self.problem.problem_id, fingerprint=self.problem.fingerprint()))
        if self.observations is not None:
            provenance.append(ArtifactRef(kind="observations", reference=self.observations.reference, fingerprint=self.observations.fingerprint))
        return decide(subject, checks, ledger=self.ledger, provenance=provenance)

    def _blocked(self, item: _Pending, reason: str) -> None:
        candidate_id = self._next_id()
        record = _candidate(item, candidate_id, status="blocked")
        self.candidates.append(record)
        reviewer = self.ledger.entries[0] if self.ledger.entries else None
        if reviewer is None:
            return
        check = CheckResult(
            check_id=f"evaluation:{candidate_id}",
            purpose="Evaluate the candidate against the domain's observations.",
            subject_id=candidate_id,
            status="blocked",
            category=reviewer.method,
            evidence_kind=self.problem.required_evidence[0],
            scope=CheckScope(description=self.problem.scope, covers_subject=False),
            findings=[f"Observations were unavailable: {reason}. Nothing was evaluated, so this says nothing about the candidate."],
            provenance=[ArtifactRef(kind="candidate", reference=candidate_id, fingerprint=record["fingerprint"])],
            abstention_reasons=["tool_failure"],
            checker=CheckerIdentity(implementation=f"{self.capability.domain} capability", version=self.capability.version),
            reviewer_id=reviewer.reviewer_id,
        )
        self.decisions[candidate_id] = self._decide(record, [check])


    def _shortfalls(self, candidate_id: str, evaluation: CandidateEvaluation) -> list[str]:
        decision = self.decisions[candidate_id]
        shortfalls: list[str] = []
        if decision.outcome != "supported_within_scope":
            shortfalls.append(f"Decision is {decision.outcome}, not supported within scope.")
        for criterion in self.problem.success_criteria:
            value = evaluation.measures.get(criterion.measure)
            if not criterion.met(value):
                shortfalls.append(f"Criterion {criterion.measure} {criterion.comparator} {criterion.threshold} not met (value {value}).")
        compared = [self._compare(candidate_id, baseline["candidate_id"]) for baseline in self._baselines()]
        comparable = [item for item in compared if item["outcome"] != "not_comparable"]
        if not comparable:
            shortfalls.append("No declared baseline could be compared, so improvement over a baseline is not shown.")
        for item in comparable:
            if item["outcome"] != "better":
                shortfalls.append(f"Not better than baseline {item['baseline_id']} on {item['measure']} ({item['outcome']}).")
        return shortfalls

    def _baselines(self) -> list[dict[str, Any]]:
        return [item for item in self.candidates if item["role"] == "baseline"]

    def _compare(self, candidate_id: str, baseline_id: str) -> dict[str, Any]:
        measure, direction = self.problem.primary.measure, self.problem.primary.direction
        value = self.evaluations.get(candidate_id, {}).get("measures", {}).get(measure)
        reference = self.evaluations.get(baseline_id, {}).get("measures", {}).get(measure)
        if value is None or reference is None:
            outcome = "not_comparable"
        else:
            gain = (reference - value) if direction == "minimize" else (value - reference)
            outcome = "better" if gain > self.problem.resolution else "worse" if gain < -self.problem.resolution else "tie"
        comparison = {
            "candidate_id": candidate_id,
            "baseline_id": baseline_id,
            "measure": measure,
            "direction": direction,
            "candidate_value": value,
            "baseline_value": reference,
            "resolution": self.problem.resolution,
            "outcome": outcome,
            "declared_before_results": True,
        }
        self.comparisons.append(comparison)
        return comparison

    def _revise(
        self, item: _Pending, candidate_id: str, evaluation: CandidateEvaluation, shortfalls: list[str], pending: deque[_Pending]
    ) -> None:
        budget = self.problem.budget
        if item.depth >= budget.max_depth:
            self.notes.append(f"{candidate_id} was not revised: revision depth {budget.max_depth} reached.")
            return
        if self.revisions >= budget.max_revisions:
            self.notes.append(f"{candidate_id} was not revised: the revision budget of {budget.max_revisions} is spent.")
            return
        finding = self.capability.diagnose(self.problem, item.payload, evaluation, self.observations, shortfalls)
        diagnosis_id = f"diag-{len(self.diagnoses) + 1:03d}"
        proposed = []
        for revision in finding.revisions:
            if self.revisions >= budget.max_revisions:
                self.notes.append(f"A revision of {candidate_id} was dropped: the revision budget of {budget.max_revisions} is spent.")
                break
            self.revisions += 1
            proposed.append(revision.model_dump(mode="json"))
            pending.append(_Pending("candidate", "revision", revision.payload, revision.rationale, candidate_id, diagnosis_id, item.depth + 1))
        self.diagnoses.append(
            {
                "diagnosis_id": diagnosis_id,
                "candidate_id": candidate_id,
                "shortfalls": shortfalls,
                "weakness": finding.weakness,
                "evidence": finding.evidence,
                "revisions": proposed,
            }
        )

    def _select(self) -> dict[str, Any]:
        """Choose among eligible candidates by the predeclared primary measure, then the declared tie-breaks."""
        eligible = [cid for cid, items in self.shortfalls.items() if not items]
        reasons = {cid: items for cid, items in self.shortfalls.items() if items}
        basis = [f"Eligible: supported within scope, every success criterion met, better than every comparable baseline on {self.problem.primary.measure}."]
        if not eligible:
            return {"status": "none", "candidate_id": None, "tied": [], "eligible": [], "not_eligible": reasons, "basis": basis}
        contenders = eligible
        for preference in [self.problem.primary, *self.problem.tie_breaks]:
            values = {cid: self.evaluations[cid]["measures"].get(preference.measure) for cid in contenders}
            known = {cid: value for cid, value in values.items() if value is not None}
            if not known:
                continue
            best = min(known.values()) if preference.direction == "minimize" else max(known.values())
            contenders = [cid for cid, value in known.items() if abs(value - best) <= self.problem.resolution]
            basis.append(f"{preference.direction} {preference.measure}: kept {', '.join(contenders)}.")
            if len(contenders) == 1:
                break
        if len(contenders) == 1:
            return {"status": "selected", "candidate_id": contenders[0], "tied": [], "eligible": eligible, "not_eligible": reasons, "basis": basis}
        basis.append("The declared measures do not separate these candidates; none is preferred.")
        return {"status": "tied", "candidate_id": None, "tied": contenders, "eligible": eligible, "not_eligible": reasons, "basis": basis}


    def _record(self, outcome: Outcome, stop_reason: str, *, issues: list[str] | None = None, selection: dict[str, Any] | None = None) -> dict[str, Any]:
        decisions = {cid: record.model_dump(mode="json") for cid, record in self.decisions.items()}
        lifecycle = {"rejected": "problem_rejected", "blocked": "failed"}.get(outcome, "limited" if stop_reason == "candidate_budget_exhausted" else "completed")
        records = {
            "version": METHOD_DEVELOPMENT_VERSION,
            "status": "decided" if decisions or outcome != "rejected" else "unavailable",
            "reason": "problem_rejected" if outcome == "rejected" else None,
            "source": "method_development",
            "decisions": list(decisions.values()),
        }
        body = {
            "version": METHOD_DEVELOPMENT_VERSION,
            "kind": "method_development",
            "problem": self.problem.model_dump(mode="json"),
            "problem_fingerprint": self.problem.fingerprint(),
            "capability": {"domain": self.capability.domain, "representation": self.capability.representation, "version": self.capability.version},
            "seeds": [seed.model_dump(mode="json") for seed in self.seeds],
            "observations": None
            if self.observations is None
            else {"reference": self.observations.reference, "fingerprint": self.observations.fingerprint, "summary": self.observations.summary},
            "candidates": self.candidates,
            "evaluations": self.evaluations,
            "decisions": decisions,
            "diagnoses": self.diagnoses,
            "comparisons": self.comparisons,
            "selection": selection or {"status": "none", "candidate_id": None, "tied": [], "eligible": [], "not_eligible": {}, "basis": []},
            "outcome": outcome,
            "stop_reason": stop_reason,
            "problem_issues": issues or [],
            "budget_used": {"candidates": self.evaluated, "revisions": self.revisions},
            "notes": self.notes,
            "limitations": [] if outcome == "rejected" else list(self.capability.limitations(self.problem)),
            "non_claims": NON_CLAIMS,
            "experiment_executed": False,
            "established": False,
            "validated": False,
            "decision_report": render_decision_report(records, status=outcome, lifecycle=lifecycle, stop_reason=stop_reason),
        }
        return {**body, "record_fingerprint": canonical_fingerprint(body)}


def verify_record(record: dict[str, Any]) -> list[str]:
    """Problems with a stored record: a changed body, a decision that does not follow from its checks, or broken lineage."""
    problems: list[str] = []
    body = {key: value for key, value in record.items() if key != "record_fingerprint"}
    if canonical_fingerprint(body) != record.get("record_fingerprint"):
        problems.append("The record fingerprint does not match its contents.")
    try:
        problem = ProblemSpecification.model_validate(record["problem"])
        if problem.fingerprint() != record["problem_fingerprint"]:
            problems.append("The problem fingerprint does not match the problem.")
    except (ValueError, KeyError) as exc:
        problems.append(f"The problem specification is invalid: {exc}")
    ids = {item["candidate_id"] for item in record.get("candidates", [])}
    for item in record.get("candidates", []):
        if canonical_fingerprint(_lineage(item)) != item["fingerprint"]:
            problems.append(f"Candidate {item['candidate_id']} does not match its fingerprint.")
        if item["parent_id"] is not None and item["parent_id"] not in ids:
            problems.append(f"Candidate {item['candidate_id']} names a parent that is not in the record.")
    for cid, decision in record.get("decisions", {}).items():
        try:
            DecisionRecord.model_validate(decision)
        except ValueError as exc:
            problems.append(f"Decision for {cid} does not follow from its checks: {exc}")
    return problems


def reproduce(record: dict[str, Any], capability: MethodCapability) -> dict[str, Any]:
    """Rerun the investigation from its stored problem and seeds and report whether every artifact is identical."""
    rerun = develop_methods(record["problem"], record["seeds"], capability)
    differences = [
        key
        for key in ("problem_fingerprint", "capability", "observations", "candidates", "evaluations", "decisions", "diagnoses", "comparisons", "selection", "outcome")
        if rerun.get(key) != record.get(key)
    ]
    return {
        "reproduced": not differences and rerun["record_fingerprint"] == record.get("record_fingerprint"),
        "differences": differences,
        "record_fingerprint": record.get("record_fingerprint"),
        "rerun_fingerprint": rerun["record_fingerprint"],
    }
