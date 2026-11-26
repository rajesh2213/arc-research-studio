"""Validated experiment specifications from proposed hypotheses.

Generation fills an approved template and checks the result. It does not run
the named operation, spend the experiment-execution budget, or mark a
hypothesis established.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_serializer, model_validator

from agents.research_schemas import Hypothesis
from science.dimensions import parse_dimension, unit_matches
from science.constant_acceleration import MAX_NEWTONIAN_SPEED
from science.constant_jerk import peak_speed
from science.projectile_motion import projectile_peak_speed
from science.simple_harmonic_motion import harmonic_envelope_problem
from science.experiment_templates import APPROVED_OPERATIONS, get_template
from science.operation_contract import CONTRACTS_BY_OPERATION

SPEC_SCHEMA_VERSION = 1
_SPEC_ID = re.compile(r"^spec-[a-z0-9]{8,32}$")
_HYPOTHESIS_ID = re.compile(r"^hypothesis-[a-z0-9]+(?:-[a-z0-9]+)*$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_ACTION_ID = re.compile(r"^act-[a-z0-9]+(?:-[a-z0-9]+)*$")
_DECISION_ID = re.compile(r"^decision-[a-z0-9]+(?:-[a-z0-9]+)*$")
_SECRET_MARKERS = ("sk-", "openai_api_key", "database_url")
_REQUEST_FIELDS = {
    "specification_id",
    "hypothesis_id",
    "task_id",
    "template_id",
    "template_version",
    "operation",
    "planned_settings",
    "trials",
    "absolute_tolerance",
    "relative_tolerance",
    "schema_version",
}
_MESSAGES = {
    "malformed": "Specification request is invalid",
    "unknown_hypothesis": "Hypothesis was not found",
    "mismatched_hypothesis": "Hypothesis reference does not match the research state",
    "invalid_hypothesis": "Hypothesis status is not a proposal",
    "incomplete": "Hypothesis is too vague to operationalize",
    "unknown_template": "Experiment template is not approved",
    "unknown_operation": "Experiment operation is not registered",
    "invalid_reference": "Evidence reference is not available",
    "invalid_range": "Parameter is outside the approved range",
    "invalid_unit": "Unit is not supported",
    "incompatible_dimensions": "Dimensions are not compatible",
    "invalid_baseline": "Baseline does not keep the planned scenario with template reference values",
    "invalid_controls": "Controls do not match the hypothesis and template",
    "invalid_output": "Expected outputs do not match the approved template",
    "invalid_metric": "Metric is not approved for this template",
    "invalid_criteria": "Success criteria do not match the approved template",
    "limit_exceeded": "Specification limit exceeded",
    "outside_model_envelope": "Planned motion is outside the operation's model envelope",
    "missing_task": "No plan_experiment task matches this hypothesis",
    "mismatched_task": "Task reference does not match the research state",
    "unsupported": "Specification action is not supported",
    "mismatched_approval": "Approval does not match this specification",
    "approval_required": "Approval is required",
}
_WARNINGS = (
    "A validated specification records a planned configuration.",
    "The experiment-execution budget remains zero.",
    "Template validation covers the specification schema and the approved operation.",
)
_SINGLE_HYPOTHESIS = "hypothesis-001"


class NamedValue(BaseModel):
    """One named magnitude and its unit."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    unit: str

    @field_validator("name", "unit")
    @classmethod
    def _text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("malformed")
        return value.strip()

    @field_validator("value", mode="before")
    @classmethod
    def _finite(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("malformed")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("malformed")
        return number


class ParameterSpec(BaseModel):
    """An allowed range for one template parameter."""

    model_config = ConfigDict(extra="forbid")

    name: str
    unit: str
    dimension: str
    minimum: float
    maximum: float
    role: Literal["independent", "controlled"]


class OutputField(BaseModel):
    """One planned output column."""

    model_config = ConfigDict(extra="forbid")

    name: str
    unit: str
    dimension: str


class ResourceLimits(BaseModel):
    """Caps copied from the approved template.

    Each template sets only the caps that apply to it; unset caps are omitted from
    dumps, so a template's limits and their fingerprint contain only its own caps.
    """

    model_config = ConfigDict(extra="forbid")

    max_sample_count: int | None = None
    max_duration_seconds: float | None = None
    max_abs_state: float | None = None
    max_input_size: int | None = None
    max_trials: int
    max_absolute_tolerance: float
    max_relative_tolerance: float
    experiment_execution_budget: Literal[0] = 0

    @model_serializer(mode="wrap")
    def _set_caps_only(self, handler: Any) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class SpecReproducibility(BaseModel):
    """Identity of the planned configuration. There is no result hash."""

    model_config = ConfigDict(extra="forbid")

    canonicalization: Literal["json_sort_keys_separators"] = "json_sort_keys_separators"
    hash_algorithm: Literal["sha256"] = "sha256"
    fingerprint: str | None = None
    result_fingerprint: None = None
    template_id: str
    template_version: str
    schema_version: int = SPEC_SCHEMA_VERSION


class SpecApproval(BaseModel):
    """A decision bound to one specification fingerprint."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    decision_id: str | None = None
    fingerprint: str
    status: Literal["pending", "approved", "rejected"]
    execution_status: Literal["not_executed", "execution_unavailable"]
    executed: Literal[False] = False


class ExperimentSpecification(BaseModel):
    """A planned experiment. Validation does not run it."""

    model_config = ConfigDict(extra="forbid")

    specification_id: str
    schema_version: int = SPEC_SCHEMA_VERSION
    run_id: str | None = None
    hypothesis_id: str
    task_id: str | None = None
    question: str
    hypothesis_statement: str
    rationale: str
    supporting_references: list[str] = Field(default_factory=list)
    contradicting_references: list[str] = Field(default_factory=list)
    unresolved_references: list[str] = Field(default_factory=list)
    objective: str
    predictions: list[str] = Field(min_length=1)
    falsifying_observations: list[str] = Field(min_length=1)
    template_id: str
    template_version: str
    operation: str
    operation_version: str
    independent_variables: list[ParameterSpec] = Field(min_length=1)
    controlled_variables: list[ParameterSpec] = Field(default_factory=list)
    assumptions: list[str] = Field(min_length=1)
    missing_information: list[str] = Field(default_factory=list)
    baseline: list[NamedValue] = Field(min_length=1)
    planned_settings: list[NamedValue] = Field(min_length=1)
    trials: int
    expected_outputs: list[OutputField] = Field(min_length=1)
    metrics: list[str] = Field(min_length=1)
    success_criteria: list[str] = Field(min_length=1)
    failure_conditions: list[str] = Field(min_length=1)
    validation_procedure: str
    absolute_tolerance: float
    relative_tolerance: float
    resource_limits: ResourceLimits
    prerequisites: list[str] = Field(min_length=1)
    reproducibility: SpecReproducibility
    lifecycle: Literal["proposed", "validated", "incomplete", "rejected", "awaiting_approval"]
    execution_status: Literal["not_executed", "execution_unavailable"]
    executed: Literal[False] = False
    approval: SpecApproval | None = None

    @field_validator("specification_id")
    @classmethod
    def _spec_id(cls, value: str) -> str:
        if _SPEC_ID.fullmatch(value) is None:
            raise ValueError("malformed")
        return value

    @field_validator("hypothesis_id")
    @classmethod
    def _hypothesis_id(cls, value: str) -> str:
        if _HYPOTHESIS_ID.fullmatch(value) is None:
            raise ValueError("malformed")
        return value

    @model_validator(mode="after")
    def _budget(self) -> ExperimentSpecification:
        if self.resource_limits.experiment_execution_budget != 0:
            raise ValueError("limit_exceeded")
        if self.reproducibility.result_fingerprint is not None:
            raise ValueError("unsupported")
        return self


class SpecificationResult(BaseModel):
    """The outcome of generation, validation, or an approval decision."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    generated: bool
    executed: Literal[False] = False
    execution_status: Literal["not_executed", "execution_unavailable"]
    lifecycle: Literal["proposed", "validated", "incomplete", "rejected", "awaiting_approval"]
    specification: ExperimentSpecification | None = None
    errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    experiment_execution_budget: Literal[0] = 0
    experiment_executed: Literal[False] = False
    hypothesis_established: Literal[False] = False


def generate_experiment_specification(raw: dict[str, Any]) -> SpecificationResult:
    """Build one specification from research state and an approved template."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if not isinstance(raw, dict):
        return _empty("spec-rejected", "malformed", "rejected")
    state = raw.get("state")
    request = raw.get("request")
    if not isinstance(state, dict) or not isinstance(request, dict):
        return _empty(_safe_spec_id(request), "malformed", "rejected")
    if _contains_secret(request):
        return _empty(_safe_spec_id(request), "malformed", "rejected")
    unknown = set(request) - _REQUEST_FIELDS
    if unknown:
        return _empty(_safe_spec_id(request), "unsupported", "rejected")
    try:
        parsed = _parse_request(request)
    except ValidationError as exc:
        return _empty(_safe_spec_id(request), _code_from(str(exc)), "rejected")
    except ValueError as exc:
        return _empty(_safe_spec_id(request), _code_from(str(exc)), "rejected")
    return _generate(state, parsed)


def validate_supplied_specification(
    specification: ExperimentSpecification | dict[str, Any],
    state: dict[str, Any],
) -> SpecificationResult:
    """Check a caller-supplied specification. Invalid values stay unchanged."""
    if not isinstance(state, dict):
        return _empty("spec-rejected", "malformed", "rejected")
    if isinstance(specification, ExperimentSpecification):
        spec = specification
    elif isinstance(specification, dict):
        if _contains_secret(specification):
            return _empty(_safe_spec_id(specification), "malformed", "rejected")
        try:
            spec = ExperimentSpecification.model_validate(specification)
        except ValidationError as exc:
            return _empty(_safe_spec_id(specification), _code_from(str(exc)), "rejected")
    else:
        return _empty("spec-rejected", "malformed", "rejected")
    errors, warnings, checks = _assess(spec, state)
    if errors:
        return _from_spec(spec, errors=errors, warnings=warnings, checks=checks, lifecycle="rejected")
    fingerprint = configuration_fingerprint(spec)
    supplied = spec.reproducibility.fingerprint
    if supplied is not None and supplied != fingerprint:
        return _from_spec(
            spec,
            errors=[{"code": "mismatched_approval", "message": _MESSAGES["mismatched_approval"]}],
            warnings=warnings,
            checks=checks,
            lifecycle="rejected",
        )
    checked = spec.model_copy(
        update={
            "lifecycle": "validated",
            "execution_status": "not_executed",
            "executed": False,
            "reproducibility": spec.reproducibility.model_copy(update={"fingerprint": fingerprint}),
        }
    )
    return _from_spec(checked, errors=[], warnings=warnings, checks=checks, lifecycle="validated")


def request_specification_approval(specification: ExperimentSpecification) -> SpecificationResult:
    """Record a pending decision for this fingerprint. The operation stays unrun."""
    if specification.lifecycle != "validated" or specification.reproducibility.fingerprint is None:
        return _from_spec(
            specification,
            errors=[{"code": "approval_required", "message": _MESSAGES["approval_required"]}],
            warnings=[],
            checks=["approval"],
            lifecycle="rejected",
        )
    approval = SpecApproval(
        action_id=_action_id(specification.specification_id),
        fingerprint=specification.reproducibility.fingerprint,
        status="pending",
        execution_status="not_executed",
        executed=False,
    )
    waiting = specification.model_copy(
        update={"lifecycle": "awaiting_approval", "execution_status": "not_executed", "approval": approval}
    )
    return _from_spec(waiting, errors=[], warnings=list(_WARNINGS), checks=["approval"], lifecycle="awaiting_approval")


def decide_specification_approval(
    specification: ExperimentSpecification,
    decision: dict[str, Any],
) -> SpecificationResult:
    """Apply one explicit decision. Approval leaves the operation unrun."""
    if specification.lifecycle != "awaiting_approval" or specification.approval is None:
        return _from_spec(
            specification,
            errors=[{"code": "approval_required", "message": _MESSAGES["approval_required"]}],
            warnings=[],
            checks=["approval"],
            lifecycle=specification.lifecycle,
        )
    if not isinstance(decision, dict) or _contains_secret(decision):
        return _from_spec(
            specification,
            errors=[{"code": "malformed", "message": _MESSAGES["malformed"]}],
            warnings=[],
            checks=["approval"],
            lifecycle="awaiting_approval",
        )
    action_id = decision.get("action_id")
    fingerprint = decision.get("fingerprint")
    choice = decision.get("decision")
    decision_id = decision.get("decision_id")
    if (
        not isinstance(action_id, str)
        or _ACTION_ID.fullmatch(action_id) is None
        or not isinstance(decision_id, str)
        or _DECISION_ID.fullmatch(decision_id) is None
        or choice not in {"approved", "rejected"}
        or not isinstance(fingerprint, str)
    ):
        return _from_spec(
            specification,
            errors=[{"code": "malformed", "message": _MESSAGES["malformed"]}],
            warnings=[],
            checks=["approval"],
            lifecycle="awaiting_approval",
        )
    if action_id != specification.approval.action_id or fingerprint != specification.approval.fingerprint:
        return _from_spec(
            specification,
            errors=[{"code": "mismatched_approval", "message": _MESSAGES["mismatched_approval"]}],
            warnings=[],
            checks=["approval"],
            lifecycle="awaiting_approval",
        )
    if choice == "rejected":
        approval = specification.approval.model_copy(
            update={"status": "rejected", "decision_id": decision_id, "execution_status": "not_executed"}
        )
        rejected = specification.model_copy(
            update={"lifecycle": "rejected", "execution_status": "not_executed", "approval": approval}
        )
        return _from_spec(rejected, errors=[], warnings=list(_WARNINGS), checks=["approval"], lifecycle="rejected")
    approval = specification.approval.model_copy(
        update={
            "status": "approved",
            "decision_id": decision_id,
            "execution_status": "execution_unavailable",
        }
    )
    approved = specification.model_copy(
        update={
            "lifecycle": "validated",
            "execution_status": "execution_unavailable",
            "executed": False,
            "approval": approval,
        }
    )
    return _from_spec(
        approved,
        errors=[],
        warnings=[*_WARNINGS, "execution_unavailable"],
        checks=["approval", "capabilities"],
        lifecycle="validated",
        execution_status="execution_unavailable",
    )


def evaluated_parameters(operation: str, independent: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Independent variables that the operation's baseline comparison may change."""
    contract = CONTRACTS_BY_OPERATION.get(operation)
    if contract is None:
        return []
    return sorted(name for name in set(independent) if name in contract.varied_parameters)


def scenario_baseline(
    template: dict[str, Any],
    planned: dict[str, float],
    evaluated: list[str] | tuple[str, ...] | set[str],
) -> list[dict[str, Any]]:
    """The planned scenario with each evaluated parameter at the template's reference value.

    Every other setting, and every unit, is copied from the plan, so baseline and
    candidate describe the same scenario and differ only in what is evaluated.
    """
    reference = {item["name"]: item["value"] for item in template["baseline"]}
    return [
        {
            "name": parameter["name"],
            "value": reference[parameter["name"]] if parameter["name"] in evaluated else planned[parameter["name"]],
            "unit": parameter["unit"],
        }
        for parameter in template["parameters"]
    ]


def specification_baseline(specification: ExperimentSpecification, template: dict[str, Any]) -> list[dict[str, Any]]:
    """The baseline this specification must carry, rebuilt from its own plan and roles."""
    evaluated = evaluated_parameters(specification.operation, [item.name for item in specification.independent_variables])
    planned = {item.name: item.value for item in specification.planned_settings}
    return scenario_baseline(template, planned, evaluated)


def configuration_fingerprint(specification: ExperimentSpecification) -> str:
    """Hash the planned configuration. The hash excludes approval and results."""
    body = {
        "schema_version": specification.schema_version,
        "template_id": specification.template_id,
        "template_version": specification.template_version,
        "operation": specification.operation,
        "operation_version": specification.operation_version,
        "hypothesis_id": specification.hypothesis_id,
        "hypothesis_statement": specification.hypothesis_statement,
        "question": specification.question,
        "rationale": specification.rationale,
        "objective": specification.objective,
        "predictions": list(specification.predictions),
        "falsifying_observations": list(specification.falsifying_observations),
        "supporting_references": sorted(specification.supporting_references),
        "contradicting_references": sorted(specification.contradicting_references),
        "unresolved_references": sorted(specification.unresolved_references),
        "assumptions": list(specification.assumptions),
        "independent_variables": _sorted_dump(specification.independent_variables),
        "controlled_variables": _sorted_dump(specification.controlled_variables),
        "baseline": _sorted_dump(specification.baseline),
        "planned_settings": _sorted_dump(specification.planned_settings),
        "trials": specification.trials,
        "expected_outputs": _sorted_dump(specification.expected_outputs),
        "metrics": sorted(specification.metrics),
        "success_criteria": list(specification.success_criteria),
        "failure_conditions": list(specification.failure_conditions),
        "validation_procedure": specification.validation_procedure,
        "absolute_tolerance": specification.absolute_tolerance,
        "relative_tolerance": specification.relative_tolerance,
        "resource_limits": specification.resource_limits.model_dump(mode="json"),
        "missing_information": list(specification.missing_information),
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _generate(state: dict[str, Any], request: dict[str, Any]) -> SpecificationResult:
    spec_id = request["specification_id"]
    template = get_template(request["template_id"], request["template_version"])
    if template is None:
        return _empty(spec_id, "unknown_template", "rejected")
    operation = request.get("operation") or template["operation"]
    if operation != template["operation"] or operation not in APPROVED_OPERATIONS or not _operation_registered(operation):
        return _empty(spec_id, "unknown_operation", "rejected")
    hypothesis_item, hypothesis_error = _resolve_hypothesis(state, request["hypothesis_id"])
    if hypothesis_error is not None or hypothesis_item is None:
        return _empty(spec_id, hypothesis_error or "unknown_hypothesis", "rejected")
    if _contains_secret(hypothesis_item):
        return _empty(spec_id, "malformed", "rejected")
    record = hypothesis_item.get("record")
    try:
        hypothesis = Hypothesis.model_validate(record)
    except ValidationError:
        return _incomplete(
            spec_id,
            request,
            ["The hypothesis record is missing the fields required to operationalize it."],
        )
    task, task_error = _resolve_task(state, request, hypothesis)
    if task_error is not None:
        return _empty(spec_id, task_error, "rejected")
    missing = _operational_gaps(hypothesis, template)
    if missing:
        return _incomplete(spec_id, request, missing)
    question, question_error = _question(state)
    if question_error is not None:
        return _empty(spec_id, question_error, "rejected")
    references, reference_error = _classify_references(state, hypothesis)
    if reference_error is not None:
        return _empty(spec_id, reference_error, "rejected")
    try:
        spec = _build(state, request, hypothesis, template, question, references, task)
    except ValueError as exc:
        return _empty(spec_id, _code_from(str(exc)), "rejected")
    except ValidationError:
        return _empty(spec_id, "malformed", "rejected")
    errors, warnings, checks = _assess(spec, state)
    if errors:
        lifecycle: Literal["rejected", "incomplete"] = "incomplete" if any(item["code"] == "incomplete" for item in errors) else "rejected"
        return _from_spec(spec, errors=errors, warnings=warnings, checks=checks, lifecycle=lifecycle)
    fingerprint = configuration_fingerprint(spec)
    validated = spec.model_copy(
        update={
            "lifecycle": "validated",
            "execution_status": "not_executed",
            "reproducibility": spec.reproducibility.model_copy(update={"fingerprint": fingerprint}),
        }
    )
    return _from_spec(validated, errors=[], warnings=warnings, checks=checks, lifecycle="validated")


def _build(
    state: dict[str, Any],
    request: dict[str, Any],
    hypothesis: Hypothesis,
    template: dict[str, Any],
    question: str,
    references: dict[str, list[str]],
    task: dict[str, Any] | None,
) -> ExperimentSpecification:
    roles = _roles(hypothesis, template)
    settings = _planned(request["planned_settings"], template)
    baseline = scenario_baseline(
        template,
        {item.name: item.value for item in settings},
        evaluated_parameters(template["operation"], [item.name for item in roles["independent"]]),
    )
    assumptions = _dedupe([*hypothesis.assumptions, *template["assumptions"]])
    failure_conditions = _dedupe([*template["failure_conditions"], *hypothesis.failure_conditions])
    run_id = state.get("run_id")
    if run_id is not None and (not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None):
        raise ValueError("malformed")
    return ExperimentSpecification(
        specification_id=request["specification_id"],
        schema_version=SPEC_SCHEMA_VERSION,
        run_id=run_id if isinstance(run_id, str) else None,
        hypothesis_id=request["hypothesis_id"],
        task_id=None if task is None else task.get("task_id"),
        question=question,
        hypothesis_statement=hypothesis.hypothesis,
        rationale=hypothesis.motivation,
        supporting_references=references["supporting"],
        contradicting_references=references["contradicting"],
        unresolved_references=references["unresolved"],
        objective=template["objective"],
        predictions=list(hypothesis.predictions),
        falsifying_observations=list(hypothesis.failure_conditions),
        template_id=template["template_id"],
        template_version=template["template_version"],
        operation=template["operation"],
        operation_version=template["operation_version"],
        independent_variables=roles["independent"],
        controlled_variables=roles["controlled"],
        assumptions=assumptions,
        missing_information=[],
        baseline=[NamedValue.model_validate(item) for item in baseline],
        planned_settings=settings,
        trials=request["trials"],
        expected_outputs=[OutputField.model_validate(item) for item in template["expected_outputs"]],
        metrics=list(template["metrics"]),
        success_criteria=list(template["success_criteria"]),
        failure_conditions=failure_conditions,
        validation_procedure=template["validation_procedure"],
        absolute_tolerance=request["absolute_tolerance"],
        relative_tolerance=request["relative_tolerance"],
        resource_limits=ResourceLimits.model_validate(template["resource_limits"]),
        prerequisites=list(template["prerequisites"]),
        reproducibility=SpecReproducibility(
            template_id=template["template_id"],
            template_version=template["template_version"],
            schema_version=SPEC_SCHEMA_VERSION,
            fingerprint=None,
        ),
        lifecycle="proposed",
        execution_status="not_executed",
        executed=False,
    )


def _assess(
    spec: ExperimentSpecification,
    state: dict[str, Any],
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    errors: list[dict[str, str]] = []
    checks = [
        "schema",
        "hypothesis",
        "evidence",
        "template",
        "parameters",
        "baseline",
        "outputs",
        "criteria",
        "resources",
        "provenance",
        "capabilities",
    ]
    template = get_template(spec.template_id, spec.template_version)
    if template is None:
        errors.append(_error("unknown_template"))
        return errors, [], checks
    if spec.operation != template["operation"] or spec.operation not in APPROVED_OPERATIONS:
        errors.append(_error("unknown_operation"))
    elif not _operation_registered(spec.operation):
        errors.append(_error("unknown_operation"))
    if spec.operation_version != template["operation_version"]:
        errors.append(_error("unknown_operation"))
    hypothesis_item, hypothesis_error = _resolve_hypothesis(state, spec.hypothesis_id)
    if hypothesis_error is not None or hypothesis_item is None:
        errors.append(_error(hypothesis_error or "unknown_hypothesis"))
        return errors, [], checks
    try:
        hypothesis = Hypothesis.model_validate(hypothesis_item.get("record"))
    except ValidationError:
        errors.append(_error("incomplete"))
        return errors, [], checks
    if hypothesis.hypothesis != spec.hypothesis_statement or hypothesis.motivation != spec.rationale:
        errors.append(_error("mismatched_hypothesis"))
    if list(hypothesis.predictions) != list(spec.predictions):
        errors.append(_error("mismatched_hypothesis"))
    if list(hypothesis.failure_conditions) != list(spec.falsifying_observations):
        errors.append(_error("mismatched_hypothesis"))
    task, task_error = _resolve_task(state, {"hypothesis_id": spec.hypothesis_id, "task_id": spec.task_id}, hypothesis)
    if task_error is not None:
        errors.append(_error(task_error))
    elif task is not None and spec.task_id != task.get("task_id"):
        errors.append(_error("mismatched_task"))
    references, reference_error = _classify_references(state, hypothesis)
    if reference_error is not None:
        errors.append(_error(reference_error))
    elif references is not None and (
        sorted(spec.supporting_references) != sorted(references["supporting"])
        or sorted(spec.contradicting_references) != sorted(references["contradicting"])
        or sorted(spec.unresolved_references) != sorted(references["unresolved"])
    ):
        errors.append(_error("invalid_reference"))
    gaps = _operational_gaps(hypothesis, template)
    if gaps:
        errors.append(_error("incomplete"))
    _check_roles(spec, hypothesis, template, errors)
    _check_settings(spec, template, errors)
    _check_baseline(spec, template, errors)
    _check_outputs(spec, template, errors)
    _check_criteria(spec, template, hypothesis, errors)
    _check_resources(spec, template, errors)
    _check_provenance(spec, template, errors)
    if spec.executed is not False:
        errors.append(_error("unsupported"))
    question, question_error = _question(state)
    if question_error is not None or question != spec.question:
        errors.append(_error(question_error or "mismatched_task"))
    warnings = list(_WARNINGS) if not errors else []
    return errors, warnings, checks


def _check_roles(
    spec: ExperimentSpecification,
    hypothesis: Hypothesis,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    expected = _roles(hypothesis, template)
    actual_independent = {(item.name, item.role, item.unit, item.dimension) for item in spec.independent_variables}
    actual_controlled = {(item.name, item.role, item.unit, item.dimension) for item in spec.controlled_variables}
    wanted_independent = {(item.name, item.role, item.unit, item.dimension) for item in expected["independent"]}
    wanted_controlled = {(item.name, item.role, item.unit, item.dimension) for item in expected["controlled"]}
    if actual_independent != wanted_independent or actual_controlled != wanted_controlled:
        errors.append(_error("invalid_controls"))
    for item in [*spec.independent_variables, *spec.controlled_variables]:
        if item.minimum > item.maximum:
            errors.append(_error("invalid_range"))


def _check_settings(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    parameters = {item["name"]: item for item in template["parameters"]}
    seen = {item.name: item for item in spec.planned_settings}
    if set(seen) != set(parameters):
        errors.append(_error("invalid_range"))
        return
    for name, parameter in parameters.items():
        setting = seen[name]
        if setting.unit != parameter["unit"]:
            errors.append(_error("invalid_unit"))
            continue
        if not _unit_ok(setting.unit, parameter["dimension"]):
            errors.append(_error("incompatible_dimensions"))
        if parameter["integer"] and not setting.value.is_integer():
            errors.append(_error("invalid_range"))
        if setting.value < parameter["minimum"] or setting.value > parameter["maximum"]:
            errors.append(_error("invalid_range"))
    if "duration" in seen and "sample_count" in seen and seen["duration"].value == 0 and seen["sample_count"].value != 1:
        errors.append(_error("invalid_range"))
    envelope = template.get("model_envelope")
    if envelope is not None:
        check = MODEL_ENVELOPE_CHECKS.get(envelope)
        code = "unsupported" if check is None else check({name: item.value for name, item in seen.items()})
        if code is not None:
            errors.append(_error(code))


def _jerk_envelope(values: dict[str, float]) -> str | None:
    speed = peak_speed(values["v0"], values["a0"], values["jerk"], values["duration"])
    return "outside_model_envelope" if speed >= MAX_NEWTONIAN_SPEED else None


def _projectile_envelope(values: dict[str, float]) -> str | None:
    if values["g"] <= 0:
        return "invalid_range"
    speed = projectile_peak_speed(values["vx0"], values["vy0"], values["g"], values["duration"])
    return "outside_model_envelope" if speed >= MAX_NEWTONIAN_SPEED else None


def _harmonic_envelope(values: dict[str, float]) -> str | None:
    problem = harmonic_envelope_problem(values["x0"], values["v0"], values["omega"], values["duration"])
    if problem == "invalid_frequency":
        return "invalid_range"
    return None if problem is None else "outside_model_envelope"


def _reversed_prefix_envelope(values: dict[str, float]) -> str | None:
    return None if values["reversed_prefix"] <= values["input_size"] else "invalid_range"


# Template ``model_envelope`` name -> check of planned values, returning an error code or None.
MODEL_ENVELOPE_CHECKS = {
    "constant_jerk_peak_speed": _jerk_envelope,
    "projectile_peak_speed": _projectile_envelope,
    "harmonic_envelope": _harmonic_envelope,
    "reversed_prefix_within_size": _reversed_prefix_envelope,
}


def _check_baseline(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    if {item.name for item in spec.planned_settings} != {item["name"] for item in template["parameters"]}:
        errors.append(_error("invalid_baseline"))
        return
    actual = sorted((item.name, item.value, item.unit) for item in spec.baseline)
    expected = sorted((item["name"], float(item["value"]), item["unit"]) for item in specification_baseline(spec, template))
    if actual != expected:
        errors.append(_error("invalid_baseline"))


def _check_outputs(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    actual = sorted((item.name, item.unit, item.dimension) for item in spec.expected_outputs)
    expected = sorted((item["name"], item["unit"], item["dimension"]) for item in template["expected_outputs"])
    if actual != expected:
        errors.append(_error("invalid_output"))
        return
    for item in spec.expected_outputs:
        if not _unit_ok(item.unit, item.dimension):
            errors.append(_error("incompatible_dimensions"))


def _check_criteria(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    hypothesis: Hypothesis,
    errors: list[dict[str, str]],
) -> None:
    if list(spec.success_criteria) != list(template["success_criteria"]):
        errors.append(_error("invalid_criteria"))
    if list(spec.metrics) != list(template["metrics"]):
        errors.append(_error("invalid_metric"))
    if spec.validation_procedure != template["validation_procedure"]:
        errors.append(_error("invalid_criteria"))
    expected_failures = _dedupe([*template["failure_conditions"], *hypothesis.failure_conditions])
    if list(spec.failure_conditions) != expected_failures:
        errors.append(_error("invalid_criteria"))
    if spec.objective != template["objective"]:
        errors.append(_error("invalid_criteria"))


def _check_resources(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    if spec.resource_limits.model_dump(mode="json") != template["resource_limits"]:
        errors.append(_error("limit_exceeded"))
    if spec.trials != 1 or spec.trials > template["max_trials"]:
        errors.append(_error("limit_exceeded"))
    if spec.absolute_tolerance < 0 or spec.absolute_tolerance > template["max_absolute_tolerance"]:
        errors.append(_error("limit_exceeded"))
    if spec.relative_tolerance < 0 or spec.relative_tolerance > template["max_relative_tolerance"]:
        errors.append(_error("limit_exceeded"))
    if list(spec.prerequisites) != list(template["prerequisites"]):
        errors.append(_error("limit_exceeded"))


def _check_provenance(
    spec: ExperimentSpecification,
    template: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    info = spec.reproducibility
    if (
        info.template_id != template["template_id"]
        or info.template_version != template["template_version"]
        or info.schema_version != SPEC_SCHEMA_VERSION
        or info.hash_algorithm != "sha256"
        or info.canonicalization != "json_sort_keys_separators"
        or info.result_fingerprint is not None
    ):
        errors.append(_error("unsupported"))
    if spec.schema_version != SPEC_SCHEMA_VERSION:
        errors.append(_error("malformed"))


def _operational_gaps(hypothesis: Hypothesis, template: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if hypothesis.proposed_method != template["operation"]:
        missing.append("The proposed method is outside this approved template.")
    names = {item["name"] for item in template["parameters"]}
    outputs = set(template["dependent_outputs"])
    independent = set(hypothesis.variables.independent)
    dependent = set(hypothesis.variables.dependent)
    controlled = set(hypothesis.variables.controlled)
    if not independent:
        missing.append("The hypothesis needs an independent variable.")
    if not independent <= names:
        missing.append("An independent variable is outside this approved template.")
    if not controlled <= names:
        missing.append("A controlled variable is outside this approved template.")
    if dependent != outputs:
        missing.append("The dependent variables do not match the template outputs.")
    if independent | controlled != names:
        missing.append("Every template parameter needs a role on the hypothesis.")
    return missing


def _roles(hypothesis: Hypothesis, template: dict[str, Any]) -> dict[str, list[ParameterSpec]]:
    by_name = {item["name"]: item for item in template["parameters"]}
    independent = [
        _parameter_spec(by_name[name], "independent")
        for name in hypothesis.variables.independent
        if name in by_name
    ]
    controlled = [
        _parameter_spec(by_name[name], "controlled")
        for name in hypothesis.variables.controlled
        if name in by_name
    ]
    return {"independent": independent, "controlled": controlled}


def _parameter_spec(parameter: dict[str, Any], role: Literal["independent", "controlled"]) -> ParameterSpec:
    return ParameterSpec(
        name=parameter["name"],
        unit=parameter["unit"],
        dimension=parameter["dimension"],
        minimum=float(parameter["minimum"]),
        maximum=float(parameter["maximum"]),
        role=role,
    )


def _planned(settings: list[dict[str, Any]], template: dict[str, Any]) -> list[NamedValue]:
    parameters = {item["name"]: item for item in template["parameters"]}
    parsed: list[NamedValue] = []
    seen: set[str] = set()
    for item in settings:
        if not isinstance(item, dict):
            raise ValueError("malformed")
        name = item.get("name")
        if not isinstance(name, str) or name not in parameters or name in seen:
            raise ValueError("invalid_range")
        seen.add(name)
        parameter = parameters[name]
        value = item.get("value")
        unit = item.get("unit")
        if parameter["integer"]:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("invalid_range")
        if unit != parameter["unit"]:
            raise ValueError("invalid_unit")
        if not _unit_ok(str(unit), parameter["dimension"]):
            raise ValueError("incompatible_dimensions")
        parsed.append(NamedValue.model_validate({"name": name, "value": value, "unit": unit}))
    if seen != set(parameters):
        raise ValueError("invalid_range")
    return parsed


def _classify_references(
    state: dict[str, Any],
    hypothesis: Hypothesis,
) -> tuple[dict[str, list[str]] | None, str | None]:
    available = _evidence_ids(state)
    if any(reference not in available for reference in hypothesis.evidence_references):
        return None, "invalid_reference"
    supporting: set[str] = set()
    contradicting: set[str] = set()
    unresolved: set[str] = set()
    claims = state.get("claims")
    if not isinstance(claims, list):
        return None, "invalid_reference"
    for claim in claims:
        if not isinstance(claim, dict):
            return None, "invalid_reference"
        for bucket, key in (
            (supporting, "supporting_references"),
            (contradicting, "contradicting_references"),
            (unresolved, "unresolved_references"),
        ):
            values = claim.get(key) or []
            if not isinstance(values, list):
                return None, "invalid_reference"
            for reference in values:
                if isinstance(reference, str) and reference in available:
                    bucket.add(reference)
    cited = set(hypothesis.evidence_references)
    return {
        "supporting": sorted(cited & supporting),
        "contradicting": sorted(cited & contradicting),
        "unresolved": sorted((cited & unresolved) | (cited - supporting - contradicting - unresolved)),
    }, None


def _resolve_hypothesis(
    state: dict[str, Any],
    hypothesis_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    items = state.get("hypotheses")
    if not isinstance(items, list) or not items:
        return None, "unknown_hypothesis"
    explicit = [item for item in items if isinstance(item, dict) and item.get("hypothesis_id") == hypothesis_id]
    if len(explicit) > 1:
        return None, "mismatched_hypothesis"
    if len(explicit) == 1:
        item = explicit[0]
    elif (
        len(items) == 1
        and isinstance(items[0], dict)
        and items[0].get("hypothesis_id") is None
        and hypothesis_id == _SINGLE_HYPOTHESIS
    ):
        item = items[0]
    else:
        return None, "unknown_hypothesis"
    if item.get("kind") != "proposed" or item.get("established") is not False:
        return None, "invalid_hypothesis"
    return item, None


def _resolve_task(
    state: dict[str, Any],
    request: dict[str, Any],
    hypothesis: Hypothesis,
) -> tuple[dict[str, Any] | None, str | None]:
    plan = state.get("research_task_plan")
    if not isinstance(plan, dict):
        return None, "missing_task"
    if plan.get("experiment_executed") is True or plan.get("hypotheses_established") is True:
        return None, "invalid_hypothesis"
    tasks = [
        task
        for task in plan.get("tasks") or []
        if isinstance(task, dict) and task.get("task_type") == "plan_experiment"
    ]
    hypothesis_id = request["hypothesis_id"]
    matched = [task for task in tasks if task.get("hypothesis_id") == hypothesis_id and task.get("executed") is False]
    requested = request.get("task_id")
    if requested is not None:
        chosen = [task for task in matched if task.get("task_id") == requested]
        if not chosen:
            return None, "mismatched_task"
        task = chosen[0]
    elif len(matched) == 1:
        task = matched[0]
    else:
        return None, "missing_task"
    available = _evidence_ids(state)
    for reference in task.get("evidence_references") or []:
        if reference not in available or reference not in hypothesis.evidence_references:
            return None, "invalid_reference"
    return task, None


def _question(state: dict[str, Any]) -> tuple[str, str | None]:
    plan = state.get("research_task_plan")
    plan_question = plan.get("question") if isinstance(plan, dict) else None
    state_question = state.get("question")
    if isinstance(plan_question, str) and plan_question.strip():
        if isinstance(state_question, str) and state_question.strip() and state_question.strip() != plan_question.strip():
            return "", "mismatched_task"
        return plan_question.strip(), None
    if isinstance(state_question, str) and state_question.strip():
        return state_question.strip(), None
    return "", "incomplete"


def _evidence_ids(state: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    evidence = state.get("evidence")
    if not isinstance(evidence, list):
        return found
    for item in evidence:
        if not isinstance(item, dict):
            continue
        for key in ("chunk_id", "paper_id"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                found.add(value)
    return found


def _parse_request(request: dict[str, Any]) -> dict[str, Any]:
    specification_id = request.get("specification_id")
    hypothesis_id = request.get("hypothesis_id")
    template_id = request.get("template_id")
    if not isinstance(specification_id, str) or _SPEC_ID.fullmatch(specification_id) is None:
        raise ValueError("malformed")
    if not isinstance(hypothesis_id, str) or _HYPOTHESIS_ID.fullmatch(hypothesis_id) is None:
        raise ValueError("malformed")
    if not isinstance(template_id, str) or not template_id.strip():
        raise ValueError("unknown_template")
    task_id = request.get("task_id")
    if task_id is not None and (not isinstance(task_id, str) or _TASK_ID.fullmatch(task_id) is None):
        raise ValueError("malformed")
    template_version = request.get("template_version", "1")
    if not isinstance(template_version, str):
        raise ValueError("unknown_template")
    schema_version = request.get("schema_version", SPEC_SCHEMA_VERSION)
    if isinstance(schema_version, bool) or schema_version != SPEC_SCHEMA_VERSION:
        raise ValueError("malformed")
    trials = request.get("trials", 1)
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("limit_exceeded")
    absolute = _tolerance(request.get("absolute_tolerance", 1e-8))
    relative = _tolerance(request.get("relative_tolerance", 1e-8))
    settings = request.get("planned_settings")
    if not isinstance(settings, list) or not settings:
        raise ValueError("invalid_range")
    operation = request.get("operation")
    if operation is not None and not isinstance(operation, str):
        raise ValueError("unknown_operation")
    return {
        "specification_id": specification_id,
        "hypothesis_id": hypothesis_id,
        "task_id": task_id,
        "template_id": template_id,
        "template_version": template_version,
        "operation": operation,
        "planned_settings": settings,
        "trials": trials,
        "absolute_tolerance": absolute,
        "relative_tolerance": relative,
    }


def _tolerance(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("malformed")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("malformed")
    return number


def _unit_ok(unit: str, dimension: str) -> bool:
    try:
        return unit_matches(unit, parse_dimension(dimension))
    except Exception:
        return False


def _operation_registered(name: str) -> bool:
    from science.registry import COMPUTATION_OPERATIONS

    return name in COMPUTATION_OPERATIONS


def _from_spec(
    spec: ExperimentSpecification,
    *,
    errors: list[dict[str, str]],
    warnings: list[str],
    checks: list[str],
    lifecycle: Literal["proposed", "validated", "incomplete", "rejected", "awaiting_approval"],
    execution_status: Literal["not_executed", "execution_unavailable"] | None = None,
) -> SpecificationResult:
    status = execution_status or spec.execution_status
    stored = spec if spec.lifecycle == lifecycle and spec.execution_status == status else spec.model_copy(
        update={"lifecycle": lifecycle, "execution_status": status}
    )
    return SpecificationResult(
        result_id=_result_id(spec.specification_id),
        request_id=spec.specification_id,
        generated=True,
        executed=False,
        execution_status=status,
        lifecycle=lifecycle,
        specification=stored,
        errors=errors,
        warnings=warnings,
        checks=checks,
        missing_information=list(spec.missing_information),
    )


def _incomplete(spec_id: str, request: dict[str, Any], missing: list[str]) -> SpecificationResult:
    return SpecificationResult(
        result_id=_result_id(spec_id),
        request_id=spec_id,
        generated=False,
        executed=False,
        execution_status="not_executed",
        lifecycle="incomplete",
        errors=[{"code": "incomplete", "message": _MESSAGES["incomplete"]}],
        warnings=[],
        checks=["schema", "hypothesis"],
        missing_information=missing,
    )


def _empty(
    spec_id: str,
    code: str,
    lifecycle: Literal["rejected", "incomplete"],
) -> SpecificationResult:
    return SpecificationResult(
        result_id=_result_id(spec_id),
        request_id=spec_id,
        generated=False,
        executed=False,
        execution_status="not_executed",
        lifecycle=lifecycle,
        errors=[{"code": code, "message": _MESSAGES.get(code, _MESSAGES["malformed"])}],
        checks=["schema"],
    )


def _error(code: str) -> dict[str, str]:
    return {"code": code, "message": _MESSAGES[code]}


def _dedupe(items: list[str] | tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _sorted_dump(items: list[BaseModel]) -> list[dict[str, Any]]:
    dumped = [item.model_dump(mode="json") for item in items]
    return sorted(dumped, key=lambda item: str(item.get("name", "")))


def _safe_spec_id(raw: object) -> str:
    if isinstance(raw, dict):
        value = raw.get("specification_id")
        if isinstance(value, str) and _SPEC_ID.fullmatch(value) and not _contains_secret(value):
            return value
    return "spec-rejected"


def _result_id(spec_id: str) -> str:
    suffix = spec_id.removeprefix("spec-")
    if _SPEC_ID.fullmatch(spec_id) is None:
        suffix = "rejected"
    return f"specres-{suffix}"


def _action_id(spec_id: str) -> str:
    return "act-" + spec_id


def _code_from(text: str) -> str:
    for code in _MESSAGES:
        if code in text:
            return code
    return "malformed"


def _contains_secret(payload: object) -> bool:
    if isinstance(payload, dict):
        return any(_contains_secret(key) or _contains_secret(value) for key, value in payload.items())
    if isinstance(payload, list):
        return any(_contains_secret(item) for item in payload)
    if isinstance(payload, str):
        lowered = payload.lower()
        return any(marker in lowered for marker in _SECRET_MARKERS)
    return False
