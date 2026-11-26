"""Preregistration contract and readiness gates for a held-out discovery evaluation (; D3 first). A protocol fixes, before any held-out result exists, what is evaluated (capability, task scope, code and generator
identities), how (budgets, baselines, selection, metrics, thresholds, case rules), against what (references and
their verification), and under which limits. ``preregister`` freezes a complete protocol into a record written once;
``assess_readiness`` says what still blocks a locked run. What the fingerprints do and do not establish: * A fingerprint shows that content has not changed since it was computed. Any substantive change to the protocol, the evaluated code or the configuration changes it, and the tools here refuse to proceed on a mismatch.
* It does not show who wrote anything, that a held-out set was withheld from developers, or that a reference was checked against its source. Those are attestations by named people with evidence, recorded separately.
* Records are local files written with exclusive create, so these tools never overwrite one. Someone with write access can still delete or edit files and recompute fingerprints; there is no external signature or timestamp."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agents.method_development import MAX_CANDIDATES, MAX_DEPTH, MAX_REVISIONS
from science.comparison_programs import FAMILIES, MAX_SIZE, MIN_SIZE, parse_task
from science.d3_problem_set import FROZEN as DEVELOPMENT_FROZEN
from science.d3_problem_set import ROOT, ProblemSet, load_problem_set
from science.independent_validation import canonical_fingerprint

PREREGISTRATION_KIND = "evaluation_preregistration"
CASES = ("failed", "blocked", "unsupported", "tied", "excluded", "inconclusive")
STATUSES = (
    "not_ready",
    "awaiting_independent_set",
    "awaiting_reference_verification",
    "awaiting_independent_review",
    "ready_for_authorized_evaluation",
)
CODE_FILES = (
    "src/science/comparison_programs.py",
    "src/science/comparison_generator.py",
    "src/science/comparison_candidates.py",
    "src/science/comparison_seeding.py",
    "src/science/d3_problem_set.py",
    "src/science/d3_baseline.py",
    "src/agents/method_development.py",
    "src/agents/method_stage.py",
    "src/agents/decision_record.py",
    "src/evaluation/discovery_protocol.py",
    "src/evaluation/locked_run.py",
)
INTEGRITY = {
    "enforced": [
        "A protocol, preregistration, run lock or run result whose content differs from its recorded fingerprint is detected.",
        "Preregistration refuses an incomplete protocol, unresolved decisions, code that differs from the recorded identities, and a development set other than the frozen one.",
        "Records are written with exclusive create; these tools refuse to overwrite a preregistration, a run lock or a run result.",
        "A second locked attempt for the same preregistration and held-out set is refused; a repeat needs a new protocol version whose change record names the earlier attempt and a reason.",
        "A run whose code, protocol, configuration or held-out set differs from the preregistered identities is invalidated in its record.",
    ],
    "attested_not_enforced": [
        "Who authored the held-out set, and that its author is independent of the generator's developers.",
        "That a second person verified the held-out answers and the cited references against their sources.",
        "That the held-out set was withheld from developers and the generator until preregistration.",
        "That a person authorized the evaluation run.",
    ],
    "not_guaranteed": [
        "A person with write access can delete or edit local files and recompute fingerprints; nothing here signs records or timestamps them externally.",
        "Version control history is the only external trail, and these tools do not commit anything.",
    ],
}
_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(ValueError):
    """A protocol, preregistration or evidence record is invalid or does not match."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")




class Hypothesis(_Strict):
    hypothesis_id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    metric_id: str
    threshold_id: str


class Metric(_Strict):
    metric_id: str = Field(min_length=1)
    role: Literal["primary", "secondary"]
    kind: Literal["rate", "count"]
    better: Literal["higher", "lower"]
    calculation: Literal["generated_selection_rate", "verified_optimum_rate", "evaluator_contradictions", "case_counts"]
    definition: str = Field(min_length=1)
    scored_against: Literal["baselines", "verified_external_reference", "exhaustive_check_and_derived_bounds", "none"]


class Threshold(_Strict):
    threshold_id: str = Field(min_length=1)
    metric_id: str
    comparator: Literal[">=", "<="]
    value: float | None = None
    status: Literal["set", "unresolved", "descriptive"]
    decision_owner: str | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "Threshold":
        if self.status == "set" and (self.value is None or not math.isfinite(self.value)):
            raise ValueError(f"threshold {self.threshold_id} is set but has no finite value")
        if self.status == "unresolved" and (self.value is not None or not self.decision_owner):
            raise ValueError(f"unresolved threshold {self.threshold_id} has no value and names who decides it")
        if self.status == "descriptive" and self.value is not None:
            raise ValueError(f"descriptive threshold {self.threshold_id} has no acceptance value")
        return self


class CaseRule(_Strict):
    case: Literal["failed", "blocked", "unsupported", "tied", "excluded", "inconclusive"]
    treatment: Literal["in_denominator_not_success", "excluded_from_denominator_with_reason"]
    reported: Literal[True] = True


class Decision(_Strict):
    decision_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    status: Literal["unresolved", "decided"]
    resolution: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Decision":
        if (self.status == "decided") != bool(self.resolution):
            raise ValueError(f"decision {self.decision_id}: a decided item records its resolution, an unresolved one does not")
        return self


class TaskScope(_Strict):
    capability: Literal["comparison_program"]
    domain: Literal["computer_science"]
    families: list[str] = Field(min_length=1)
    sizes: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _supported(self) -> "TaskScope":
        if not set(self.families) <= set(FAMILIES):
            raise ValueError(f"families outside the capability: {sorted(set(self.families) - set(FAMILIES))}")
        if any(size < MIN_SIZE or size > MAX_SIZE for size in self.sizes):
            raise ValueError(f"sizes must be from {MIN_SIZE} to {MAX_SIZE}")
        return self


class DevelopmentIdentity(_Strict):
    dataset_id: Literal["d3-development"]
    dataset_version: str
    fingerprint: str
    baseline_result_fingerprint: str
    use: Literal["provenance_and_leakage_audit_only"]


class CodeIdentity(_Strict):
    files: dict[str, str] = Field(min_length=1)
    generator: dict[str, Any]
    capability_version: str
    evaluator: str = Field(min_length=1)


class GenerationConfig(_Strict):
    generator: str
    strategies: list[str] = Field(min_length=1)
    method_budget: dict[str, int]
    random_seeds: list[int]
    randomness: Literal["none", "seeded"]
    model_used: Literal[False]

    @model_validator(mode="after")
    def _consistent(self) -> "GenerationConfig":
        if (self.randomness == "none") != (not self.random_seeds):
            raise ValueError("a generator without randomness lists no seeds; a seeded one lists them")
        if set(self.method_budget) != {"max_candidates", "max_revisions", "max_depth"}:
            raise ValueError("the method budget names max_candidates, max_revisions and max_depth")
        limits = {"max_candidates": (1, MAX_CANDIDATES), "max_revisions": (0, MAX_REVISIONS), "max_depth": (0, MAX_DEPTH)}
        for key, (low, high) in limits.items():
            if not low <= self.method_budget[key] <= high:
                raise ValueError(f"{key} {self.method_budget[key]} is outside the deployment's limits {low}-{high}")
        return self


class ComparisonRules(_Strict):
    baselines: Literal["declared_per_problem_as_data"]
    selection_rule: str = Field(min_length=1)
    primary_measure: str
    tie_breaks: list[str]
    resolution: float = Field(gt=0)
    criterion: str = Field(min_length=1)


class ReferencePolicy(_Strict):
    ground_truth: list[Literal["verified_external_reference"]] = Field(min_length=1)
    validity_floors: list[Literal["arc_derived_lower_bound"]]
    unverified_citations: Literal["reported_only"]
    verification_required_for: list[Literal["development_published_values", "held_out_scored_references"]] = Field(min_length=1)


class HeldOutIdentity(_Strict):
    dataset_id: str
    dataset_version: str
    fingerprint: str

    @model_validator(mode="after")
    def _not_development(self) -> "HeldOutIdentity":
        if self.dataset_id.startswith("d3-development") or self.fingerprint in {entry["fingerprint"] for entry in DEVELOPMENT_FROZEN.values()}:
            raise ValueError("the development set cannot be named as a held-out set")
        if not _SHA256.match(self.fingerprint):
            raise ValueError("the held-out fingerprint is a SHA-256 hex digest")
        return self


class HeldOutRequirements(_Strict):
    required_attestations: list[Literal["authorship", "independent_verification", "access_control", "evaluation_authorization"]]
    excluded_attesters: list[str] = Field(min_length=1)
    leakage_rule: Literal["no_task_identical_to_a_development_task"]
    access_rule: str = Field(min_length=1)

    @model_validator(mode="after")
    def _complete(self) -> "HeldOutRequirements":
        missing = {"authorship", "independent_verification", "access_control", "evaluation_authorization"} - set(self.required_attestations)
        if missing:
            raise ValueError(f"held-out requirements omit attestations: {sorted(missing)}")
        return self


class ExecutionLimits(_Strict):
    permitted_operations: list[Literal["in_process_program_interpretation", "local_file_read", "exclusive_local_file_write"]] = Field(min_length=1)
    network: Literal[False]
    model_calls: Literal[False]
    code_execution: Literal[False]
    database: Literal[False]
    experiment_execution_budget: Literal[0]
    max_wall_seconds_per_problem: float = Field(gt=0, le=3600)


class Analysis(_Strict):
    planned_analysis: list[str] = Field(min_length=1)
    report_format: list[str] = Field(min_length=1)
    permitted_deviations: list[str]
    forbidden: list[str] = Field(min_length=1)


class ChangeRecord(_Strict):
    version: str
    date: str
    change: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    supersedes: str | None = None
    repeats_run: str | None = None


class EvaluationProtocol(_Strict):
    protocol_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    protocol_version: str
    status: Literal["draft", "complete"]
    synthetic: bool = False
    objective: str = Field(min_length=1)
    hypotheses: list[Hypothesis] = Field(min_length=1)
    questions: list[str]
    scope: TaskScope
    development: DevelopmentIdentity
    code: CodeIdentity
    generation: GenerationConfig
    comparison: ComparisonRules
    metrics: list[Metric] = Field(min_length=1)
    thresholds: list[Threshold] = Field(min_length=1)
    case_rules: list[CaseRule]
    correctness_requirements: list[str] = Field(min_length=1)
    independence_requirements: list[str] = Field(min_length=1)
    reference_policy: ReferencePolicy
    held_out: HeldOutIdentity | None = None
    held_out_requirements: HeldOutRequirements
    execution: ExecutionLimits
    analysis: Analysis
    decisions: list[Decision]
    change_record: list[ChangeRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "EvaluationProtocol":
        if not _VERSION.match(self.protocol_version):
            raise ValueError("protocol_version is MAJOR.MINOR.PATCH")
        metrics = {metric.metric_id: metric for metric in self.metrics}
        thresholds = {threshold.threshold_id: threshold for threshold in self.thresholds}
        if len(metrics) != len(self.metrics) or len(thresholds) != len(self.thresholds):
            raise ValueError("metric and threshold ids must be unique")
        if not any(metric.role == "primary" for metric in self.metrics):
            raise ValueError("at least one primary metric is required")
        for hypothesis in self.hypotheses:
            if hypothesis.metric_id not in metrics or hypothesis.threshold_id not in thresholds:
                raise ValueError(f"hypothesis {hypothesis.hypothesis_id} names an unknown metric or threshold")
            if thresholds[hypothesis.threshold_id].metric_id != hypothesis.metric_id:
                raise ValueError(f"hypothesis {hypothesis.hypothesis_id} tests a threshold on another metric")
        for threshold in self.thresholds:
            metric = metrics.get(threshold.metric_id)
            if metric is None:
                raise ValueError(f"threshold {threshold.threshold_id} names an unknown metric")
            # A threshold that points against its metric's direction would contradict the metric's definition.
            if (metric.better == "higher") != (threshold.comparator == ">="):
                raise ValueError(f"threshold {threshold.threshold_id} points the wrong way for {metric.metric_id}, where {metric.better} is better")
            if threshold.value is not None:
                if metric.kind == "rate" and not 0 <= threshold.value <= 1:
                    raise ValueError(f"threshold {threshold.threshold_id}: a rate threshold is from 0 to 1")
                if metric.kind == "count" and (threshold.value < 0 or threshold.value != int(threshold.value)):
                    raise ValueError(f"threshold {threshold.threshold_id}: a count threshold is a non-negative whole number")
            if metric.calculation == "case_counts":
                raise ValueError(f"threshold {threshold.threshold_id}: case counts are reported, not thresholded")
        per_metric = [threshold.metric_id for threshold in self.thresholds]
        if len(set(per_metric)) != len(per_metric):
            raise ValueError("one threshold per metric; two thresholds on one metric would be ambiguous or contradictory")
        for metric in self.metrics:
            if metric.role == "primary" and metric.scored_against == "none":
                raise ValueError(f"primary metric {metric.metric_id} must be scored against something")
        covered = [rule.case for rule in self.case_rules]
        if sorted(covered) != sorted(CASES):
            raise ValueError(f"case rules must cover each of {', '.join(CASES)} exactly once")
        if self.comparison.primary_measure in self.comparison.tie_breaks:
            raise ValueError("the primary measure cannot also be a tie-break")
        if self.development.dataset_version not in DEVELOPMENT_FROZEN or DEVELOPMENT_FROZEN[self.development.dataset_version]["fingerprint"] != self.development.fingerprint:
            raise ValueError("the development identity is not a frozen development set")
        if self.change_record[-1].version != self.protocol_version:
            raise ValueError("the last change record must describe this protocol version")
        if self.status == "complete" and self.unresolved():
            raise ValueError(f"a protocol with unresolved items cannot be complete: {', '.join(self.unresolved())}")
        return self

    def unresolved(self) -> list[str]:
        return [f"threshold:{item.threshold_id}" for item in self.thresholds if item.status == "unresolved"] + [
            f"decision:{item.decision_id}" for item in self.decisions if item.status == "unresolved"
        ]


def fingerprint_protocol(protocol: EvaluationProtocol) -> str:
    """Canonical fingerprint of the validated protocol: key order, whitespace and defaults do not matter, content does."""
    return canonical_fingerprint(protocol.model_dump(mode="json"))


def load_protocol(path: Path | str) -> EvaluationProtocol:
    try:
        return EvaluationProtocol.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"cannot read {path}: {exc}") from exc
    except ValidationError as exc:
        raise ProtocolError(f"{path} is not a valid protocol: {exc.errors()[0]['msg']}") from exc


def code_fingerprints(files: tuple[str, ...] = CODE_FILES) -> dict[str, str]:
    """SHA-256 of each file with line endings normalised."""
    return {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files}


def code_drift(protocol: EvaluationProtocol) -> list[str]:
    """Evaluated files whose current content differs from the protocol's recorded identity."""
    current = code_fingerprints(tuple(protocol.code.files))
    return [name for name, digest in protocol.code.files.items() if current.get(name) != digest]




def _record_fingerprint(record: dict[str, Any]) -> str:
    return canonical_fingerprint({key: value for key, value in record.items() if key != "record_fingerprint"})


def preregistration_path(directory: Path, protocol: EvaluationProtocol) -> Path:
    return Path(directory) / f"{protocol.protocol_id}_v{protocol.protocol_version}.prereg.json"


def _earlier(directory: Path, protocol_id: str) -> list[dict[str, Any]]:
    records = []
    for path in sorted(Path(directory).glob(f"{protocol_id}_v*.prereg.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def preregister(protocol: EvaluationProtocol, directory: Path | str, *, created_at: str, allow_synthetic: bool = False) -> Path:
    """Freeze a complete protocol into a preregistration record written once. Refuses rather than overwrites."""
    if protocol.synthetic and not allow_synthetic:
        raise ProtocolError("a synthetic test protocol cannot be preregistered as a real evaluation")
    problems: list[str] = []
    if protocol.status != "complete" or protocol.unresolved():
        problems.append(f"the protocol is not complete; unresolved: {', '.join(protocol.unresolved()) or 'status is draft'}")
    drift = code_drift(protocol)
    if drift:
        problems.append(f"evaluated code differs from the recorded identity: {', '.join(drift)}")
    if problems:
        raise ProtocolError("; ".join(problems))
    directory = Path(directory)
    earlier = [item for item in _earlier(directory, protocol.protocol_id) if item["protocol"]["protocol_version"] != protocol.protocol_version]
    if earlier:
        latest = max(earlier, key=lambda item: tuple(int(part) for part in item["protocol"]["protocol_version"].split(".")))
        change = protocol.change_record[-1]
        if change.supersedes != latest["protocol_fingerprint"]:
            raise ProtocolError(
                f"an amendment must name the preregistration it supersedes ({latest['protocol_fingerprint']}) in its change record"
            )
    record: dict[str, Any] = {
        "kind": PREREGISTRATION_KIND,
        "synthetic": protocol.synthetic,
        "protocol": protocol.model_dump(mode="json"),
        "protocol_fingerprint": fingerprint_protocol(protocol),
        "code_identity": code_fingerprints(tuple(protocol.code.files)),
        "development": protocol.development.model_dump(mode="json"),
        "held_out": protocol.held_out.model_dump(mode="json") if protocol.held_out else None,
        "created_at": created_at,
        "integrity": INTEGRITY,
    }
    record["record_fingerprint"] = _record_fingerprint(record)
    path = preregistration_path(directory, protocol)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\r\n") as handle:
            handle.write(json.dumps(record, indent=2) + "\n")
    except FileExistsError as exc:
        raise ProtocolError(f"{path.name} already exists; a preregistration is never overwritten (amend with a new protocol version)") from exc
    return path


def verify_preregistration(record: dict[str, Any], protocol: EvaluationProtocol | None = None) -> list[str]:
    """Issues with a preregistration record, and with the protocol and code about to be used, if given."""
    issues: list[str] = []
    if record.get("kind") != PREREGISTRATION_KIND:
        return ["not a preregistration record"]
    if record.get("record_fingerprint") != _record_fingerprint(record):
        issues.append("the preregistration record was edited after it was written")
    try:
        frozen = EvaluationProtocol.model_validate(record["protocol"])
    except ValidationError as exc:
        return [*issues, f"the preregistered protocol is invalid: {exc.errors()[0]['msg']}"]
    if fingerprint_protocol(frozen) != record.get("protocol_fingerprint"):
        issues.append("the preregistered protocol does not match its fingerprint")
    if protocol is not None and fingerprint_protocol(protocol) != record.get("protocol_fingerprint"):
        issues.append("the protocol differs from the preregistered one; amend it as a new version")
    drift = code_drift(frozen)
    if drift:
        issues.append(f"evaluated code changed since preregistration: {', '.join(drift)}")
    return issues




class HeldOutReference(_Strict):
    reference_id: str
    value: int | None
    origin: Literal["published", "arc_derived"]
    scored: bool

    @model_validator(mode="after")
    def _consistent(self) -> "HeldOutReference":
        if self.scored and self.origin != "published":
            raise ValueError("only an external reference can be scored; an ARC-derived bound is a validity floor")
        return self


class HeldOutSet(_Strict):
    """What readiness needs to know about a held-out set: identity, tasks for the leakage audit, and references."""

    dataset_id: str
    dataset_version: str
    fingerprint: str
    kind: Literal["held_out"]
    synthetic: bool = False
    tasks: list[dict[str, Any]] = Field(min_length=1)
    references: list[HeldOutReference]

    def identity(self) -> HeldOutIdentity:
        return HeldOutIdentity(dataset_id=self.dataset_id, dataset_version=self.dataset_version, fingerprint=self.fingerprint)


class Attestation(_Strict):
    kind: Literal["authorship", "independent_verification", "access_control", "evaluation_authorization"]
    attester: str = Field(min_length=1)
    role: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    date: str = Field(min_length=1)
    evidence_reference: str = Field(min_length=1)
    subject_fingerprint: str
    synthetic: bool = False


class ReferenceVerification(_Strict):
    reference_id: str
    value: int
    source_id: str = Field(min_length=1)
    locator: str = Field(min_length=1)
    verified_by: str = Field(min_length=1)
    method: Literal["checked_against_source_text"]
    evidence_reference: str = Field(min_length=1)
    synthetic: bool = False


class Readiness(_Strict):
    status: Literal[
        "not_ready",
        "awaiting_independent_set",
        "awaiting_reference_verification",
        "awaiting_independent_review",
        "ready_for_authorized_evaluation",
    ]
    blockers: dict[str, list[str]]
    protocol_fingerprint: str
    synthetic: bool


def _independent(name: str, protocol: EvaluationProtocol) -> bool:
    return name.strip().lower() not in {item.strip().lower() for item in protocol.held_out_requirements.excluded_attesters}


def assess_readiness(
    protocol: EvaluationProtocol,
    *,
    preregistration: dict[str, Any] | None = None,
    held_out: HeldOutSet | None = None,
    reference_verifications: list[ReferenceVerification] | None = None,
    attestations: list[Attestation] | None = None,
    development: ProblemSet | None = None,
    allow_synthetic: bool = False,
) -> Readiness:
    """The first unmet gate is the status; every gate's blockers are listed. Nothing here creates evidence."""
    verifications = list(reference_verifications or [])
    statements = list(attestations or [])
    synthetic = protocol.synthetic or bool(held_out and held_out.synthetic) or any(item.synthetic for item in [*verifications, *statements])
    blockers: dict[str, list[str]] = {status: [] for status in STATUSES[:-1]}
    if synthetic and not allow_synthetic:
        blockers["not_ready"].append("synthetic test evidence cannot support a real evaluation")

    gate = blockers["not_ready"]
    gate += [f"unresolved {item}" for item in protocol.unresolved()]
    if protocol.status != "complete":
        gate.append("the protocol is a draft")
    if preregistration is None:
        gate.append("no preregistration record")
    else:
        gate += verify_preregistration(preregistration, protocol)
    if not preregistration:
        gate += [f"evaluated code differs from the protocol: {name}" for name in code_drift(protocol)]

    gate = blockers["awaiting_independent_set"]
    if held_out is None:
        gate.append("no held-out set has been provided")
    else:
        if protocol.held_out is None:
            gate.append("the protocol names no held-out identity")
        elif protocol.held_out != held_out.identity():
            gate.append("the held-out set differs from the identity named in the protocol")
        development = development or load_problem_set()
        known = {canonical_fingerprint(problem.task) for problem in development.problems}
        overlap = [index for index, task in enumerate(held_out.tasks) if canonical_fingerprint({k: v for k, v in task.items() if v is not None}) in known]
        if overlap:
            gate.append(f"held-out tasks identical to development tasks: positions {overlap}")
        for index, task in enumerate(held_out.tasks):
            parsed, errors = parse_task(task)
            if parsed is None:
                gate.append(f"held-out task {index} is not a valid task: {errors[0]['message']}")
            elif parsed.family not in protocol.scope.families or parsed.size not in protocol.scope.sizes:
                gate.append(f"held-out task {index} is outside the preregistered scope")

    gate = blockers["awaiting_reference_verification"]
    accepted = {
        (item.reference_id, item.value)
        for item in verifications
        if _independent(item.verified_by, protocol) and (allow_synthetic or not item.synthetic)
    }
    required = protocol.reference_policy.verification_required_for
    if "development_published_values" in required:
        development = development or load_problem_set()
        pending = [
            ref.reference_id
            for problem in development.problems
            for ref in problem.references
            if ref.origin == "published" and (ref.reference_id, ref.value) not in accepted
        ]
        if pending:
            gate.append(f"{len(pending)} development published values are not verified against their sources")
    if "held_out_scored_references" in required:
        if held_out is None:
            gate.append("held-out references cannot be verified before a held-out set exists")
        else:
            pending = [ref.reference_id for ref in held_out.references if ref.scored and (ref.reference_id, ref.value) not in accepted]
            if pending:
                gate.append(f"{len(pending)} scored held-out references are not verified against their sources")

    gate = blockers["awaiting_independent_review"]
    subject = held_out.fingerprint if held_out else None
    record_fingerprint = (preregistration or {}).get("record_fingerprint")
    valid = [item for item in statements if allow_synthetic or not item.synthetic]
    by_kind: dict[str, list[Attestation]] = {}
    for item in valid:
        expected = record_fingerprint if item.kind == "evaluation_authorization" else subject
        if item.subject_fingerprint != expected:
            gate.append(f"a {item.kind} attestation by {item.attester} refers to other content")
        elif not _independent(item.attester, protocol):
            gate.append(f"{item.attester} is excluded from attesting {item.kind}")
        else:
            by_kind.setdefault(item.kind, []).append(item)
    for kind in protocol.held_out_requirements.required_attestations:
        if not by_kind.get(kind):
            gate.append(f"no qualifying {kind} attestation")
    authors = {item.attester.strip().lower() for item in by_kind.get("authorship", [])}
    if by_kind.get("independent_verification") and all(item.attester.strip().lower() in authors for item in by_kind["independent_verification"]):
        gate.append("the held-out set was verified only by its own author")

    status = next((name for name in STATUSES[:-1] if blockers[name]), "ready_for_authorized_evaluation")
    return Readiness(status=status, blockers=blockers, protocol_fingerprint=fingerprint_protocol(protocol), synthetic=synthetic)
