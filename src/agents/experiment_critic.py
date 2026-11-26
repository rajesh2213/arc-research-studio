"""Deterministic critique of a completed evaluation report.

The critic reads report and specification fields. It does not retrieve
documents, call a model, or run an experiment. A follow-up is one
revalidated specification, not an executed run.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agents.experiment_artifacts import spec_hash
from agents.experiment_registry import METHODS
from agents.research_schemas import ExperimentSpec

Disposition = Literal["accept_with_caveats", "reject_conclusion", "propose_follow_up"]


def _text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


class Finding(BaseModel):
    """One observation tied to a field that was actually supplied."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Literal["demonstrated", "unknown"]
    detail: str
    source: str

    @field_validator("code", "detail", "source")
    @classmethod
    def _required(cls, value: str) -> str:
        return _text(value)


class MetricChange(BaseModel):
    """A direction copied from a report field, not recomputed here."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    direction: Literal["higher", "lower", "unchanged", "unknown"]
    source: str

    @field_validator("metric", "source")
    @classmethod
    def _required(cls, value: str) -> str:
        return _text(value)


class FollowUp(BaseModel):
    """One proposed specification. ``executable`` stays false."""

    model_config = ConfigDict(extra="forbid")

    reason: str
    uncertainty: str
    role: Literal["baseline", "candidate"]
    parameter: str
    previous: str | int | float | bool
    value: str | int | float | bool
    spec_sha256: str
    executable: Literal[False] = False

    @field_validator("reason", "uncertainty", "parameter", "spec_sha256")
    @classmethod
    def _required(cls, value: str) -> str:
        return _text(value)


class Critique(BaseModel):
    """A bounded critique. It is not a new experiment result."""

    model_config = ConfigDict(extra="forbid")

    findings: list[Finding] = Field(min_length=1)
    metric_changes: list[MetricChange]
    disposition: Disposition
    follow_up: FollowUp | None = None
    uncertainties: list[Finding]


def critique_report(
    report: dict[str, Any],
    *,
    spec: ExperimentSpec | None = None,
    follow_up: ExperimentSpec | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Critique ``report``. A list of follow-ups is rejected."""
    if not isinstance(report, dict) or not isinstance(report.get("status"), str):
        raise ValueError("Critique input is invalid")
    if isinstance(follow_up, list):
        raise ValueError("At most one follow-up is allowed")
    findings: list[dict[str, str]] = []
    uncertainties: list[dict[str, str]] = []
    status = report["status"]
    if status != "completed":
        findings.append(
            _finding(
                "run_status",
                "demonstrated",
                "The run status is not completed.",
                "status",
            )
        )
        return _critique("reject_conclusion", findings, [], None, uncertainties)

    if report.get("generalization") is True or report.get("held_out") is True:
        findings.append(
            _finding(
                "generalization",
                "demonstrated",
                "The report marks a development result as held out or generalized.",
                "generalization" if report.get("generalization") is True else "held_out",
            )
        )
        return _critique("reject_conclusion", findings, [], None, uncertainties)
    if report.get("held_out") is False and report.get("generalization") is False:
        findings.append(
            _finding(
                "development_set",
                "demonstrated",
                "The comparison used the development set and does not show generalization.",
                "held_out",
            )
        )
    else:
        uncertainties.append(
            _finding(
                "development_set",
                "unknown",
                "held_out or generalization was not reported.",
                "held_out",
            )
        )
    if report.get("statistical_significance") is not None:
        findings.append(
            _finding(
                "significance",
                "demonstrated",
                "Statistical significance is present without a recorded test.",
                "statistical_significance",
            )
        )
        return _critique("reject_conclusion", findings, _metric_changes(report), None, uncertainties)
    if "statistical_significance" not in report:
        uncertainties.append(
            _finding(
                "significance",
                "unknown",
                "statistical_significance was not reported.",
                "statistical_significance",
            )
        )
    conclusion = report.get("conclusion")
    if isinstance(conclusion, str) and _overclaims(conclusion, report):
        findings.append(
            _finding(
                "conclusion",
                "demonstrated",
                "The conclusion claims significance or generalization that the report fields do not support.",
                "conclusion",
            )
        )
        return _critique("reject_conclusion", findings, _metric_changes(report), None, uncertainties)
    if "conclusion" not in report:
        uncertainties.append(
            _finding(
                "conclusion",
                "unknown",
                "No conclusion field was supplied.",
                "conclusion",
            )
        )
    if spec is not None and report.get("spec_sha256") != spec_hash(spec):
        findings.append(
            _finding(
                "spec_hash",
                "demonstrated",
                "The report hash does not match the supplied specification.",
                "spec_sha256",
            )
        )
        return _critique("reject_conclusion", findings, _metric_changes(report), None, uncertainties)
    if "paired_uncertainty" not in report:
        uncertainties.append(
            _finding(
                "paired_uncertainty",
                "unknown",
                "Paired uncertainty was not reported.",
                "paired_uncertainty",
            )
        )
    changes = _metric_changes(report)
    directions = {item["direction"] for item in changes}
    proposed: dict[str, Any] | None = None
    disposition: Disposition = "accept_with_caveats"
    if "unknown" in directions and len(changes) == 0:
        uncertainties.append(
            _finding(
                "metric_changes",
                "unknown",
                "Metric directions were not reported.",
                "differences",
            )
        )
    if follow_up is not None:
        if spec is None:
            raise ValueError("Follow-up specification is invalid")
        proposed = _validated_follow_up(spec, follow_up, changes)
        if "higher" in directions and "lower" in directions:
            disposition = "propose_follow_up"
        else:
            raise ValueError("Follow-up specification is invalid")
    elif "higher" in directions and "lower" in directions:
        uncertainties.append(
            _finding(
                "follow_up",
                "unknown",
                "No follow-up specification was supplied.",
                "differences",
            )
        )
    if not findings:
        findings.append(
            _finding(
                "report",
                "demonstrated",
                "The report did not support a stronger claim.",
                "status",
            )
        )
    return _critique(disposition, findings, changes, proposed, uncertainties)


def _validated_follow_up(
    spec: ExperimentSpec,
    follow_up: ExperimentSpec | dict[str, Any],
    changes: list[dict[str, str]],
) -> dict[str, Any]:
    if "lower" not in {item["direction"] for item in changes}:
        raise ValueError("Follow-up specification is invalid")
    try:
        proposed = (
            follow_up
            if isinstance(follow_up, ExperimentSpec)
            else ExperimentSpec.model_validate(follow_up)
        )
        proposed = ExperimentSpec.model_validate(proposed.model_dump())
    except (ValidationError, TypeError, ValueError):
        raise ValueError("Follow-up specification is invalid") from None
    original = ExperimentSpec.model_validate(spec.model_dump())
    if original.model_dump(exclude={"baseline", "candidate"}) != proposed.model_dump(
        exclude={"baseline", "candidate"}
    ):
        raise ValueError("Follow-up specification is invalid")
    found: list[tuple[str, str, Any, Any]] = []
    for role in ("baseline", "candidate"):
        current = getattr(original, role)
        revised = getattr(proposed, role)
        if current.name != revised.name:
            raise ValueError("Follow-up specification is invalid")
        allowed = METHODS.get(revised.name, frozenset())
        for key in set(current.parameters) | set(revised.parameters):
            if current.parameters.get(key) == revised.parameters.get(key):
                continue
            if key not in allowed:
                raise ValueError("Follow-up specification is invalid")
            found.append((role, key, current.parameters.get(key), revised.parameters.get(key)))
    if len(found) != 1:
        raise ValueError("Follow-up specification is invalid")
    role, parameter, previous, value = found[0]
    if parameter not in METHODS[getattr(proposed, role).name]:
        raise ValueError("Follow-up specification is invalid")
    return FollowUp(
        reason="At least one reported metric is lower on the development set.",
        uncertainty="Whether that direction remains after this one-parameter change is unknown.",
        role=role,  # type: ignore[arg-type]
        parameter=parameter,
        previous=previous,
        value=value,
        spec_sha256=spec_hash(proposed),
        executable=False,
    ).model_dump()


def _metric_changes(report: dict[str, Any]) -> list[dict[str, str]]:
    per_query = report.get("per_query")
    if not isinstance(per_query, list):
        return []
    changes = []
    seen: set[tuple[str, str, str]] = set()
    for item in per_query:
        if not isinstance(item, dict):
            continue
        query_id = item.get("query_id")
        metrics = item.get("metrics")
        if not isinstance(query_id, str) or not isinstance(metrics, dict):
            continue
        for name, payload in metrics.items():
            if not isinstance(payload, dict):
                continue
            direction = payload.get("direction")
            if direction not in {"higher", "lower", "unchanged"}:
                direction = "unknown"
            source = f"per_query.{query_id}.metrics.{name}.direction"
            key = (name, direction, source)
            if key in seen:
                continue
            seen.add(key)
            changes.append({"metric": name, "direction": direction, "source": source})
    return changes


def _overclaims(conclusion: str, report: dict[str, Any]) -> bool:
    text = conclusion.casefold()
    if "generaliz" in text and report.get("generalization") is not True:
        return True
    if "significant" in text and report.get("statistical_significance") is None:
        return True
    return False


def _finding(code: str, severity: str, detail: str, source: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "detail": detail, "source": source}


def _critique(
    disposition: Disposition,
    findings: list[dict[str, str]],
    changes: list[dict[str, str]],
    follow_up: dict[str, Any] | None,
    uncertainties: list[dict[str, str]],
) -> dict[str, Any]:
    if disposition != "propose_follow_up":
        follow_up = None
    return Critique(
        findings=findings,
        metric_changes=changes,
        disposition=disposition,
        follow_up=follow_up,
        uncertainties=uncertainties,
    ).model_dump()
