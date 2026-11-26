"""Frozen D3 development problem sets for the comparison-program capability . A problem set is benchmark data: tasks, declared criteria and baselines, and references with their provenance. It
holds no generator output, and this module does not import any generator, so changing generator code cannot change
a frozen set or how it loads. Freeze procedure: 1. A version is written once, as ``datasets/science/d3_development_v<major>.json``, with ``status: frozen`` and a change-log entry for its version.
2. Its canonical fingerprint (``python -m science.d3_problem_set <file>``) is added to ``FROZEN`` below.
3. ``load_problem_set`` refuses a file whose fingerprint is not the one registered for its version, so any edit to problems, references, baselines or criteria fails to load until it becomes a new version with a new change-log entry and a new registered fingerprint. Earlier versions and their fingerprints stay.
4. Baseline results are recorded separately, naming the set's version and fingerprint (``science.d3_baseline``)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from science.independent_validation import canonical_fingerprint

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "datasets" / "science"
FROZEN: dict[str, dict[str, str]] = {
    "1.0.0": {
        "file": "d3_development_v1.json",
        "fingerprint": "5570557d54ab0a321f472d199e80ca161ac485cab9860b22c7a32c3ea09d0c15",
    },
}
CURRENT_VERSION = "1.0.0"
_PROBLEM_ID = re.compile(r"^d3d-(sort|select|minmax|merge)-[0-9]{2}(-[a-z0-9]+)*$")


class ProblemSetError(ValueError):
    """The file is not a frozen, valid problem set."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Strict):
    citation: str = Field(min_length=1)
    locations: list[str] = Field(min_length=1)
    consulted: bool


class Reference(_Strict):
    reference_id: str
    quantity: Literal["worst_case_lower_bound", "worst_case_optimum"]
    value: int | None = Field(default=None, ge=0)
    origin: Literal["arc_derived", "published"]
    status: Literal["derived_in_record", "cited_unverified", "unresolved"]
    role: Literal["validity_floor", "reported_only", "none"]
    source_ids: list[str]
    location: str | None
    transcription: Literal["capability_table", "assistant_recollection"] | None
    claim: str = Field(min_length=1)
    applicability: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> "Reference":
        if self.origin == "arc_derived":
            if self.status != "derived_in_record" or self.source_ids or self.quantity != "worst_case_lower_bound":
                raise ValueError("an ARC-derived reference is a lower bound argued in the record, with no source")
            if self.role != "validity_floor" or self.value is None:
                raise ValueError("a derived lower bound has a value and serves only as a validity floor")
        else:
            if not self.source_ids or not self.location or self.transcription is None:
                raise ValueError("a published reference names its sources, location and transcription")
            if self.status == "derived_in_record":
                raise ValueError("a published value is cited, not derived")
            if self.role == "validity_floor":
                raise ValueError("an unverified published value cannot be used as ground truth")
        if self.status == "unresolved" and (self.value is not None or self.role != "none"):
            raise ValueError("an unresolved reference has no value and no role")
        return self


class Criterion(_Strict):
    measure: str
    comparator: Literal["<=", ">=", "<", ">"]
    threshold: float


class Preference(_Strict):
    measure: str
    direction: Literal["minimize", "maximize"]


class Evaluation(_Strict):
    measures: list[str] = Field(min_length=1)
    success_criteria: list[Criterion] = Field(min_length=1)
    primary: Preference
    tie_breaks: list[Preference]
    budget_note: str


class Baseline(_Strict):
    payload: dict[str, Any]
    rationale: str = Field(min_length=1)


class Problem(_Strict):
    problem_id: str
    dataset_version: str
    family: Literal["sort", "select", "min_max", "merge"]
    difficulty: Literal["easy", "intermediate", "difficult"]
    difficulty_rationale: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    task: dict[str, Any]
    objective: str = Field(min_length=1)
    evaluation: Evaluation
    baselines: list[Baseline] = Field(min_length=1)
    references: list[Reference] = Field(min_length=1)
    assumptions: list[str]
    scope_restrictions: list[str] = Field(min_length=1)
    unresolved: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> "Problem":
        if not _PROBLEM_ID.match(self.problem_id):
            raise ValueError(f"problem id {self.problem_id!r} does not follow d3d-<family>-<size>[-qualifier]")
        if self.task.get("family") != self.family:
            raise ValueError("the task's family differs from the problem's family")
        if not any(ref.origin == "arc_derived" for ref in self.references):
            raise ValueError("every problem records its derived lower bound")
        if any(ref.transcription == "assistant_recollection" for ref in self.references) and not self.unresolved:
            raise ValueError("a recalled value must be listed as an unresolved reference question")
        return self


class Authorship(_Strict):
    author: str
    human_reviewed: bool
    reviewer: str | None
    reviewed_at: str | None
    disclosure: str


class ProblemSet(_Strict):
    dataset_id: Literal["d3-development"]
    dataset_version: str
    status: Literal["frozen"]
    frozen_on: str
    kind: Literal["development"]
    held_out: Literal[False]
    milestone: Literal["D3"]
    statement: str
    authorship: Authorship
    reference_policy: dict[str, Any]
    evaluation_protocol: dict[str, Any]
    sources: dict[str, Source]
    problems: list[Problem] = Field(min_length=1)
    change_log: list[dict[str, str]] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "ProblemSet":
        ids = [problem.problem_id for problem in self.problems]
        if len(set(ids)) != len(ids):
            raise ValueError("problem ids are not unique")
        for problem in self.problems:
            if problem.dataset_version != self.dataset_version:
                raise ValueError(f"{problem.problem_id} names version {problem.dataset_version}, not {self.dataset_version}")
            for ref in problem.references:
                missing = [source for source in ref.source_ids if source not in self.sources]
                if missing:
                    raise ValueError(f"{ref.reference_id} cites unknown sources {missing}")
                if ref.status == "cited_unverified" and any(self.sources[source].consulted for source in ref.source_ids):
                    raise ValueError(f"{ref.reference_id} is marked unverified but cites a consulted source; record the verification instead")
        if self.change_log[-1].get("version") != self.dataset_version:
            raise ValueError("the last change-log entry must describe this version")
        return self

    def problem(self, problem_id: str) -> Problem:
        return next(problem for problem in self.problems if problem.problem_id == problem_id)


def fingerprint(raw: Any) -> str:
    """Canonical fingerprint of the parsed file: independent of key order, whitespace and line endings."""
    return canonical_fingerprint(raw)


def load_problem_set(path: Path | str | None = None, *, version: str = CURRENT_VERSION) -> ProblemSet:
    """Load a frozen version; refuse it if its content differs from the registered fingerprint or fails the schema."""
    if version not in FROZEN:
        raise ProblemSetError(f"version {version!r} is not a registered frozen version ({', '.join(FROZEN)})")
    entry = FROZEN[version]
    target = Path(path) if path is not None else DATASET_DIR / entry["file"]
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProblemSetError(f"cannot read {target}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("dataset_version") != version:
        raise ProblemSetError(f"{target} does not declare version {version}")
    actual = fingerprint(raw)
    if actual != entry["fingerprint"]:
        raise ProblemSetError(
            f"{target} has fingerprint {actual}, not the frozen {entry['fingerprint']}; a changed set needs a new version and change-log entry"
        )
    try:
        return ProblemSet.model_validate(raw)
    except ValidationError as exc:
        raise ProblemSetError(f"{target} fails the schema: {exc.errors()[0]['msg']}") from exc


def compatibility_issues(problem_set: ProblemSet) -> dict[str, list[str]]:
    """Where a recorded problem no longer matches the capability as implemented. Empty means compatible."""
    from science.comparison_candidates import EVIDENCE, MEASURES, REGISTERED
    from science.comparison_programs import lower_bound, parse_task, program_issues

    protocol = problem_set.evaluation_protocol
    issues: dict[str, list[str]] = {}
    for problem in problem_set.problems:
        found: list[str] = []
        task, errors = parse_task(problem.task)
        if task is None:
            issues[problem.problem_id] = [f"task not accepted: {error['field']}: {error['message']}" for error in errors]
            continue
        if list(protocol.get("required_evidence") or []) != list(EVIDENCE):
            found.append("required evidence differs from the capability's evidence kinds")
        unknown = [measure for measure in problem.evaluation.measures if measure not in MEASURES]
        if unknown:
            found.append(f"measures unknown to the capability: {unknown}")
        derived = next(ref for ref in problem.references if ref.reference_id.endswith(":information_bound"))
        if derived.value != lower_bound(task):
            found.append(f"recorded information bound {derived.value} differs from the capability's {lower_bound(task)}")
        if problem.evaluation.success_criteria[0].threshold != task.comparisons_budget:
            found.append("the success threshold differs from the task's comparison budget")
        for baseline in problem.baselines:
            payload = baseline.payload
            if "registered" in payload:
                if payload["registered"] not in REGISTERED:
                    found.append(f"unknown registered baseline {payload['registered']}")
            elif program_issues(payload.get("program"), task.size):
                found.append(f"baseline program is malformed: {baseline.rationale}")
        if found:
            issues[problem.problem_id] = found
    return issues


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name, fingerprint(json.loads(Path(name).read_text(encoding="utf-8"))))
