"""Field-neutral check results, reviewer ledger and decision records (E1, and B.6). A decision is computed from check results by evidence kind, status, category and scope.
It never reads a checker's name. A decision is a verdict on an idea at its current level:
``supported_within_scope`` is not a validated or established result."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from science.independent_validation import canonical_fingerprint

DECISION_RECORD_VERSION = "e1.1"

CheckStatus = Literal["passed", "failed", "inconclusive", "blocked"]
CheckCategory = Literal["mechanical", "model", "empirical", "human"]
                                                                                                               
EvidenceKind = Literal["literature_support", "mathematical", "software", "simulated_performance", "empirical"]
EVIDENCE_KINDS: tuple[str, ...] = ("literature_support", "mathematical", "software", "simulated_performance", "empirical")
InconclusiveReason = Literal["insufficient_evidence", "conflicting_evidence", "out_of_scope", "prediction_not_compared"]
# ``refused`` is a domain refusal of malformed or out-of-envelope input; ``approval_refused`` is a person declining to
# let a check run. Neither is evidence about the subject.
BlockedReason = Literal["tool_failure", "audit_rejected", "unsupported", "refused", "approval_refused"]
INCONCLUSIVE_REASONS = frozenset({"insufficient_evidence", "conflicting_evidence", "out_of_scope", "prediction_not_compared"})
BLOCKED_REASONS = frozenset({"tool_failure", "audit_rejected", "unsupported", "refused", "approval_refused"})
Outcome = Literal["supported_within_scope", "refuted", "promising_but_unvalidated", "inconclusive", "conflicting", "blocked"]
Independence = Literal["independent", "partially_independent", "not_independent"]
DependencyKind = Literal["model", "implementation", "specification", "evidence_view"]
ReviewerRole = Literal["evidence", "feasibility", "adversarial", "validation", "mechanical_verifier", "human"]
# A failed check from these categories is a refutation within its scope; a model's failure verdict is an objection.
REFUTING_CATEGORIES = frozenset({"mechanical", "empirical", "human"})


def _nonblank(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


def _nonblank_items(values: list[str]) -> list[str]:
    return [_nonblank(item) for item in values]


class ArtifactRef(BaseModel):
    """Where a value came from: an artifact kind, its identifier, and its fingerprint when one exists."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    reference: str
    fingerprint: str | None = None

    @field_validator("kind", "reference")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class EvidenceItem(BaseModel):
    """One piece of evidence a check used. ``verified_by`` names the non-model reviewer that confirmed it exists as stated."""

    model_config = ConfigDict(extra="forbid")

    reference: str
    role: Literal["supports", "contradicts", "context"]
    detail: str
    verified_by: str | None = None
    source: str | None = None

    @field_validator("reference", "detail")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("source")
    @classmethod
    def _source(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value)


class CheckScope(BaseModel):
    """What the check covered. ``covers_subject`` is false when it covered less than the subject claims."""

    model_config = ConfigDict(extra="forbid")

    description: str
    covers_subject: bool

    @field_validator("description")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class CheckerIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    implementation: str
    version: str

    @field_validator("implementation", "version")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class CheckResult(BaseModel):
    """The result of one check on one subject.

    ``failed`` means the evidence goes against the subject within ``scope``; it needs a counterexample
    or contradicting evidence. ``inconclusive`` means the check ran without deciding. ``blocked`` means
    it could not run. Neither of the last two says anything for or against the subject.
    """

    model_config = ConfigDict(extra="forbid")

    check_id: str
    purpose: str
    subject_id: str
    status: CheckStatus
    category: CheckCategory
    evidence_kind: EvidenceKind
    scope: CheckScope
    findings: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    counterexamples: list[str] = Field(default_factory=list)
    provenance: list[ArtifactRef] = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    abstention_reasons: list[str] = Field(default_factory=list)
    checker: CheckerIdentity
    reviewer_id: str
    established: Literal[False] = False

    @field_validator("check_id", "purpose", "subject_id", "reviewer_id")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("findings", "counterexamples", "assumptions", "limitations", "uncertainty")
    @classmethod
    def _items(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @model_validator(mode="after")
    def _consistent(self) -> "CheckResult":
        reasons = set(self.abstention_reasons)
        if len(reasons) != len(self.abstention_reasons):
            raise ValueError("duplicate abstention reason")
        if self.status == "passed":
            if reasons:
                raise ValueError("a passed check does not abstain")
            if not any(item.role == "supports" for item in self.evidence):
                raise ValueError("a passed check needs supporting evidence")
        elif self.status == "failed":
            if reasons:
                raise ValueError("a failed check does not abstain")
            if not (self.counterexamples or any(item.role == "contradicts" for item in self.evidence)):
                raise ValueError("a failed check needs a counterexample or contradicting evidence")
        elif self.status == "inconclusive":
            if not reasons or not reasons <= INCONCLUSIVE_REASONS:
                raise ValueError(f"an inconclusive check needs reasons from {sorted(INCONCLUSIVE_REASONS)}")
        elif not reasons or not reasons <= BLOCKED_REASONS:
            raise ValueError(f"a blocked check needs reasons from {sorted(BLOCKED_REASONS)}")
        return self

    def fingerprint(self) -> str:
        return canonical_fingerprint(self.model_dump(mode="json"))


class Dependency(BaseModel):
    """Something a reviewer or the generator relies on: a model, an implementation, a specification or an evidence view."""

    model_config = ConfigDict(extra="forbid")

    kind: DependencyKind
    identity: str

    @field_validator("identity")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


def classify_independence(
    method: str, dependencies: list[Dependency], generator: list[Dependency]
) -> tuple[Independence, list[str]]:
    """Independence of a reviewer from whatever produced the subject, from shared dependencies only ."""
    shared = sorted({(item.kind, item.identity) for item in dependencies} & {(item.kind, item.identity) for item in generator})
    kinds = {kind for kind, _ in shared}
    named = [f"{kind} {identity}" for kind, identity in shared]
    if method == "model":
        if not any(item.kind == "model" for item in dependencies):
            raise ValueError("a model reviewer must name its model")
        if "model" in kinds:
            return "not_independent", [f"Shares {', '.join(named)} with the generator; another prompt to the same model is the same reviewer."]
        if shared:
            return "partially_independent", [f"Uses a different model but shares {', '.join(named)} with the generator."]
        return "independent", ["Uses a different model and shares no dependency with the generator."]
    if "implementation" in kinds:
        return "not_independent", [f"Reuses {', '.join(named)} that produced the subject."]
    if shared:
        return "partially_independent", [f"Uses a {method} reasoning path but shares {', '.join(named)} with the generator."]
    return "independent", [f"Uses a {method} reasoning path and shares no dependency with the generator."]


class ReviewerEntry(BaseModel):
    """One reviewer: who or what reviewed, how, what it saw and found, and how independent it is."""

    model_config = ConfigDict(extra="forbid")

    reviewer_id: str
    role: ReviewerRole
    method: CheckCategory
    implementation: str
    artifacts_reviewed: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    outcome: str
    dependencies: list[Dependency] = Field(min_length=1)
    independence: Independence
    independence_basis: list[str] = Field(min_length=1)

    @field_validator("reviewer_id", "implementation", "outcome")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("artifacts_reviewed", "findings", "independence_basis")
    @classmethod
    def _items(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)


def reviewer_entry(*, generator: list[Dependency], **fields: Any) -> ReviewerEntry:
    """A ledger entry whose independence is computed, never declared."""
    dependencies = [item if isinstance(item, Dependency) else Dependency.model_validate(item) for item in fields["dependencies"]]
    independence, basis = classify_independence(fields["method"], dependencies, generator)
    return ReviewerEntry(**{**fields, "dependencies": dependencies, "independence": independence, "independence_basis": basis})


class ReviewerLedger(BaseModel):
    """Every reviewer of a run, classified against the generator of the subjects."""

    model_config = ConfigDict(extra="forbid")

    generator: list[Dependency] = Field(min_length=1)
    entries: list[ReviewerEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _computed(self) -> "ReviewerLedger":
        ids = [entry.reviewer_id for entry in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate reviewer id")
        for entry in self.entries:
            if (entry.independence, entry.independence_basis) != classify_independence(entry.method, entry.dependencies, self.generator):
                raise ValueError(f"independence of {entry.reviewer_id} does not follow from its dependencies")
        return self

    def entry(self, reviewer_id: str) -> ReviewerEntry:
        for item in self.entries:
            if item.reviewer_id == reviewer_id:
                return item
        raise ValueError(f"reviewer {reviewer_id} is not in the ledger")


class DecisionSubject(BaseModel):
    """The idea being decided, its claimed scope, and the evidence kinds a positive decision needs."""

    model_config = ConfigDict(extra="forbid")

    subject_id: str
    kind: Literal["question", "hypothesis", "candidate"]
    statement: str
    scope: str
    required_evidence: list[EvidenceKind] = Field(min_length=1)

    @field_validator("subject_id", "statement", "scope")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("required_evidence")
    @classmethod
    def _distinct(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("duplicate evidence kind")
        return values


class Objection(BaseModel):
    """An open objection from a reviewer. Only ``demonstrated`` objections hold back a positive decision."""

    model_config = ConfigDict(extra="forbid")

    objection_id: str
    reviewer_id: str
    statement: str
    severity: Literal["demonstrated", "potential"]

    @field_validator("objection_id", "reviewer_id", "statement")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonblank(value)


class Disagreement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_ids: list[str] = Field(min_length=2)
    description: str


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["supporting_side", "contradicting_side", "scope_difference"]
    statement: str
    favored_if: str


class SeparatingInvestigation(BaseModel):
    """A proposed investigation that would separate the readings of one conflict . It is never run here."""

    model_config = ConfigDict(extra="forbid")

    check_id: str
    sources: list[str] = Field(min_length=2)
    references: list[str] = Field(min_length=2)
    interpretations: list[Interpretation] = Field(min_length=3, max_length=3)
    investigation: str
    why_informative: str
    why_inexpensive: str
    executed: Literal[False] = False


class DecisionRecord(BaseModel):
    """One decision on one subject. Its outcome is recomputed from its checks on validation, so it cannot be declared."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["e1.1"] = DECISION_RECORD_VERSION
    subject: DecisionSubject
    outcome: Outcome
    rationale: list[str] = Field(min_length=1)
    deciding_checks: list[str]
    checks: list[CheckResult]
    check_fingerprints: dict[str, str]
    not_assessed: list[EvidenceKind]
    scope_covers_subject: bool
    open_objections: list[Objection] = Field(default_factory=list)
    disagreements: list[Disagreement] = Field(default_factory=list)
    separating_investigations: list[SeparatingInvestigation] = Field(default_factory=list)
    investigation_note: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    ledger: ReviewerLedger
    independent_support: bool
    maturity: Literal["candidate", "checked"] | None
    provenance: list[ArtifactRef] = Field(min_length=1)
    established: Literal[False] = False
    validated: Literal[False] = False

    @model_validator(mode="after")
    def _derived(self) -> "DecisionRecord":
        _validate_inputs(self.subject, self.checks, self.ledger, self.open_objections)
        if self.check_fingerprints != {check.check_id: check.fingerprint() for check in self.checks}:
            raise ValueError("check fingerprints do not match the checks")
        expected = _evaluate(self.subject, self.checks, self.ledger, self.open_objections)
        for key, value in expected.items():
            if getattr(self, key) != value:
                raise ValueError(f"{key} does not follow from the checks")
        return self

    def fingerprint(self) -> str:
        return canonical_fingerprint(self.model_dump(mode="json"))


def _validate_inputs(subject: DecisionSubject, checks: list[CheckResult], ledger: ReviewerLedger, objections: list[Objection]) -> None:
    ids = [check.check_id for check in checks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate check id")
    for check in checks:
        if check.subject_id != subject.subject_id:
            raise ValueError(f"check {check.check_id} is about {check.subject_id}, not {subject.subject_id}")
        if ledger.entry(check.reviewer_id).method != check.category:
            raise ValueError(f"check {check.check_id} category differs from its reviewer's method")
        for item in check.evidence:
            if item.verified_by is not None and ledger.entry(item.verified_by).method == "model":
                raise ValueError("a model cannot verify evidence")
    for objection in objections:
        ledger.entry(objection.reviewer_id)


def _supports(check: CheckResult) -> bool:
    """A passed check is support; a model's pass counts only with evidence a non-model reviewer verified."""
    if check.status != "passed":
        return False
    return check.category != "model" or any(item.role == "supports" and item.verified_by for item in check.evidence)


def _evaluate(
    subject: DecisionSubject, checks: list[CheckResult], ledger: ReviewerLedger, objections: list[Objection]
) -> dict[str, Any]:
    """precedence: blocked, refuted, conflicting, supported within scope, promising, inconclusive."""
    required = list(subject.required_evidence)
    by_kind = {kind: [check for check in checks if check.evidence_kind == kind] for kind in required}
    support = [check for check in checks if _supports(check)]
    failed = [check for check in checks if check.status == "failed"]
    demonstrated = [item for item in objections if item.severity == "demonstrated"]
    disagreements = [
        Disagreement(
            check_ids=[check.check_id, other.check_id],
            description=f"{check.check_id} passed while {other.check_id} failed on {check.evidence_kind}.",
        )
        for check in support
        for other in failed
        if other.evidence_kind == check.evidence_kind
    ]
    covering = all(any(_supports(check) and check.scope.covers_subject for check in by_kind[kind]) for kind in required)
    blocked = [check for kind in required for check in by_kind[kind] if check.status == "blocked"]
    refuting = [check for check in failed if check.category in REFUTING_CATEGORIES]
    conflicted = [
        check for kind in required for check in by_kind[kind] if "conflicting_evidence" in check.abstention_reasons
    ] + [check for item in disagreements for check in checks if check.check_id in item.check_ids and check.status == "failed"]
    missing = [kind for kind in required if not by_kind[kind]]
    rationale: list[str]

    if blocked:
        outcome, deciding = "blocked", blocked
        rationale = [f"Required check {check.check_id} could not run: {', '.join(check.abstention_reasons)}." for check in blocked]
    elif refuting:
        outcome, deciding = "refuted", refuting
        rationale = [
            f"{check.category.capitalize()} check {check.check_id} failed within its scope ({check.scope.description})."
            for check in refuting
        ]
        if support:
            rationale.append("A refutation outweighs passing checks and endorsements; they are kept as disagreements.")
    elif conflicted:
        outcome, deciding = "conflicting", _unique_checks(conflicted)
        rationale = [f"Check {check.check_id} records conflicting evidence or disagrees with another check." for check in deciding]
    elif not missing and not failed and not demonstrated and covering and all(
        _supports(check) for kind in required for check in by_kind[kind]
    ):
        outcome, deciding = "supported_within_scope", [check for kind in required for check in by_kind[kind]]
        rationale = [f"Every required {kind} check passed and covers the subject's scope." for kind in required]
    elif missing and support and not failed and not demonstrated and all(
        _supports(check) for kind in required for check in by_kind[kind]
    ):
        outcome, deciding = "promising_but_unvalidated", support
        rationale = [f"No {kind} check ran, so the idea is not validated." for kind in missing]
        rationale.append("Every check that ran supports it.")
    else:
        outcome = "inconclusive"
        deciding = [check for kind in required for check in by_kind[kind] if not _supports(check)] + failed
        deciding = _unique_checks(deciding)
        rationale = [f"No {kind} check ran." for kind in missing]
        rationale += [f"Check {check.check_id} is {check.status} and does not decide the subject." for check in deciding]
        rationale += [f"Open demonstrated objection {item.objection_id}." for item in demonstrated]
        if not covering and not missing:
            rationale.append("Passing checks cover less than the subject's scope.")
        if not rationale:
            rationale.append("No check supports or refutes the subject.")

    investigations: list[SeparatingInvestigation] = []
    note = None
    if outcome == "conflicting":
        investigations, unaddressed = _separating_investigations(deciding, disagreements)
        if unaddressed:
            note = "No separating investigation is proposed for: " + " ".join(unaddressed)
    independent = any(
        ledger.entry(check.reviewer_id).independence == "independent" for check in deciding if _supports(check)
    )
    maturity = None
    if subject.kind in ("hypothesis", "candidate"):
        mechanical = any(check.category == "mechanical" for check in deciding)
        maturity = "checked" if outcome == "supported_within_scope" and mechanical else "candidate"
    return {
        "outcome": outcome,
        "rationale": rationale,
        "deciding_checks": [check.check_id for check in deciding],
        "not_assessed": [kind for kind in EVIDENCE_KINDS if not any(_supports(check) and check.evidence_kind == kind for check in checks)],
        "scope_covers_subject": covering,
        "disagreements": disagreements,
        "separating_investigations": investigations,
        "investigation_note": note,
        "independent_support": independent,
        "maturity": maturity,
    }


def _verified_sources(check: CheckResult, role: str) -> list[str]:
    return _unique_text(
        item.source
        for item in check.evidence
        if item.role == role and item.source and (item.verified_by or check.category != "model")
    )


def _separating_investigations(
    conflicted: list[CheckResult], disagreements: list[Disagreement]
) -> tuple[list[SeparatingInvestigation], list[str]]:
    """One proposal per conflict whose two sides rest on verified evidence from distinct sources.

    Inspecting cited sources and one targeted retrieval are the permitted actions that exist for literature
    evidence; no other evidence kind has an investigation capability yet, so its conflicts get no proposal.
    """
    proposals: list[SeparatingInvestigation] = []
    unaddressed: list[str] = []
    for check in conflicted:
        if "conflicting_evidence" not in check.abstention_reasons:
            continue
        supporting = _verified_sources(check, "supports")
        contradicting = [source for source in _verified_sources(check, "contradicts") if source not in supporting]
        if check.evidence_kind != "literature_support":
            unaddressed.append(f"{check.check_id} ({check.evidence_kind} has no permitted investigation capability).")
            continue
        if not supporting or not contradicting:
            unaddressed.append(f"{check.check_id} (no verified evidence from distinct sources on both sides).")
            continue
        references = _unique_text(item.reference for item in check.evidence if item.role in ("supports", "contradicts"))
        pro, con = ", ".join(supporting), ", ".join(contradicting)
        proposals.append(
            SeparatingInvestigation(
                check_id=check.check_id,
                sources=[*supporting, *contradicting],
                references=references,
                interpretations=[
                    Interpretation(
                        label="supporting_side",
                        statement=f"The subject holds as {pro} report; the contradicting statement does not apply to it.",
                        favored_if=f"The context of {con} concerns a different setting, condition or measure, or qualifies the statement.",
                    ),
                    Interpretation(
                        label="contradicting_side",
                        statement=f"The subject does not hold, as {con} report.",
                        favored_if=f"{con} and {pro} describe the same setting and measure, and {con} reports the more direct test.",
                    ),
                    Interpretation(
                        label="scope_difference",
                        statement="Both statements hold, each in its own setting, so the subject needs a narrower scope.",
                        favored_if="The sources state different settings, conditions or measures, and each statement is consistent within its own.",
                    ),
                ],
                investigation=(
                    f"Inspect the cited sources ({', '.join([*supporting, *contradicting])}) and retrieve the passages that state "
                    f"the setting, conditions and measure behind references {', '.join(references)}; compare them with the subject's scope."
                ),
                why_informative=(
                    "The three readings differ only in whether both sides describe the same setting and measure; the stated "
                    "settings decide between them, and the evidence already collected does not state them."
                ),
                why_inexpensive=(
                    "It reads sources already cited and needs at most one targeted retrieval, both permitted actions within the "
                    "existing refinement budget. It runs no computation, model call or experiment."
                ),
            )
        )
    for item in disagreements:
        unaddressed.append(
            f"{' and '.join(item.check_ids)} (a verdict against the subject with no counterexample the passing check could test)."
        )
    return proposals, unaddressed


def _unique_text(values: Any) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _unique_checks(checks: list[CheckResult]) -> list[CheckResult]:
    seen: set[str] = set()
    return [check for check in checks if not (check.check_id in seen or seen.add(check.check_id))]


def decide(
    subject: DecisionSubject,
    checks: list[CheckResult],
    *,
    ledger: ReviewerLedger,
    provenance: list[ArtifactRef],
    objections: list[Objection] | None = None,
    limitations: list[str] | None = None,
) -> DecisionRecord:
    """The decision on ``subject`` from its checks. The ledger is narrowed to the reviewers the decision cites."""
    objections = list(objections or [])
    _validate_inputs(subject, checks, ledger, objections)
    cited = {check.reviewer_id for check in checks} | {item.reviewer_id for item in objections}
    cited |= {item.verified_by for check in checks for item in check.evidence if item.verified_by}
    narrowed = ReviewerLedger(generator=ledger.generator, entries=[entry for entry in ledger.entries if entry.reviewer_id in cited])
    derived = _evaluate(subject, checks, narrowed, objections)
    notes = list(limitations or [])
    if derived["outcome"] in ("supported_within_scope", "promising_but_unvalidated") and not derived["independent_support"]:
        notes.append("No reviewer independent of the generator supports this decision.")
    for check in checks:
        if check.status == "failed" and check.category not in REFUTING_CATEGORIES:
            notes.append(f"Check {check.check_id} is a {check.category} verdict against the subject; it is an objection, not a refutation.")
    return DecisionRecord(
        subject=subject,
        checks=checks,
        check_fingerprints={check.check_id: check.fingerprint() for check in checks},
        open_objections=objections,
        assumptions=_merged(check.assumptions for check in checks),
        limitations=_merged([*(check.limitations for check in checks), notes]),
        uncertainty=_merged(check.uncertainty for check in checks),
        ledger=narrowed,
        provenance=provenance,
        **derived,
    )


def _merged(groups: Any) -> list[str]:
    seen: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.append(item)
    return seen
