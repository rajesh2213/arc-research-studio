"""Conformance checks for registered simulation operations.

``check_conformance`` compares every ``OperationContract`` with the wiring that
actually exists: the registry, templates, specification envelopes, evaluator
paths, independent audits, sweep profiles, persistence allow-lists, and the
manifest. ``check_behavior`` then runs one operation on its template baseline
and follows the record through its audit, the evaluator run path, and
persistence validation. Both are offline and read-only.

Each problem is either ``missing`` (a required integration point is absent) or
``incorrect`` (present but disagreeing with the contract). A capability that a
contract declares unsupported is not a problem unless the wiring enables it.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

from science.operation_contract import OPERATION_CONTRACTS, OperationContract

_RESERVED_PREFIXES = frozenset({"calcres", "evalres"})
_NON_SIMULATION_OPERATIONS = frozenset({"verify_mathematics", "generate_experiment_specification", "evaluate_experiment"})
_PREFIX = re.compile(r"^[a-z]+res$")


@dataclass(frozen=True)
class Problem:
    operation: str
    kind: Literal["missing", "incorrect"]
    code: str


@dataclass
class Wiring:
    """Copies of the integration tables, so a test can change one without touching production."""

    registry: dict[str, Callable[..., Any]]
    templates: dict[str, dict[str, Any]]
    envelope_checks: dict[str, Callable[..., Any]]
    evaluation_paths: dict[str, dict[str, Any]]
    evaluation_units: dict[str, str]
    provenance: Callable[[dict[str, Any]], dict[str, Any]]
    audits: dict[str, Callable[..., Any]]
    run_audits: dict[str, tuple[dict[str, str], Callable[..., Any]]]
    per_sample_engines: frozenset[str]
    sweep_profiles: dict[str, dict[str, Any]]
    engine_by_operation: dict[str, str]
    repository_result_id: re.Pattern[str]
    repository_operations: frozenset[str]
    manifest_settings: dict[str, str]
    manifest_registered: tuple[dict[str, Any], ...]
    infer_operation: Callable[[dict[str, Any]], dict[str, Any]]
    contracts: tuple[OperationContract, ...] = field(default_factory=lambda: OPERATION_CONTRACTS)


def live_wiring() -> Wiring:
    """Snapshot the current production tables. Containers are copied; functions are shared."""
    import persistence.manifest as manifest
    import persistence.repository as repository
    import persistence.service as service
    import science.evaluation as evaluation
    import science.experiment_specification as specification
    import science.experiment_templates as templates
    import science.independent_validation as audit
    import science.registry as registry

    audits = {
        name: getattr(audit, name)
        for contract in OPERATION_CONTRACTS
        for name in (contract.record_audit, contract.run_audit)
        if callable(getattr(audit, name, None))
    }
    return Wiring(
        registry=dict(registry.COMPUTATION_OPERATIONS),
        templates=copy.deepcopy(templates.TEMPLATES),
        envelope_checks=dict(specification.MODEL_ENVELOPE_CHECKS),
        evaluation_paths={name: dict(path) for name, path in evaluation._PATHS.items()},
        evaluation_units=dict(evaluation._UNITS),
        provenance=evaluation._provenance,
        audits=audits,
        run_audits=dict(audit._RUN_AUDITS),
        per_sample_engines=audit._PER_SAMPLE_LIMIT_ENGINES,
        sweep_profiles={name: dict(profile) for name, profile in audit._SWEEP_PROFILES.items()},
        engine_by_operation=dict(audit._ENGINE_BY_OPERATION),
        repository_result_id=repository._RESULT_ID,
        repository_operations=repository._COMPUTATION_OPERATIONS,
        manifest_settings=dict(manifest._SIMULATION_SETTINGS),
        manifest_registered=tuple(dict(item) for item in manifest._REGISTERED),
        infer_operation=service._with_operation,
    )


def with_contract(wiring: Wiring, target: str, /, **changes: Any) -> Wiring:
    """Return a copy of ``wiring`` whose contract for operation ``target`` has ``changes`` applied."""
    contracts = tuple(replace(item, **changes) if item.operation == target else item for item in wiring.contracts)
    return replace(wiring, contracts=contracts)


def check_conformance(wiring: Wiring | None = None) -> list[Problem]:
    """Every disagreement between the contracts and the wiring, in a stable order."""
    wiring = wiring or live_wiring()
    problems: list[Problem] = []
    problems += _check_uniqueness(wiring)
    problems += _check_global_tables(wiring)
    for contract in wiring.contracts:
        problems += _check_contract(contract, wiring)
    return problems


def _check_uniqueness(wiring: Wiring) -> list[Problem]:
    problems = []
    for code, key in (
        ("duplicate_operation", lambda c: c.operation),
        ("duplicate_result_prefix", lambda c: c.result_prefix),
        ("duplicate_record_engine", lambda c: c.record_engine),
        ("duplicate_evaluation_engine", lambda c: c.evaluation_engine),
        ("duplicate_template", lambda c: c.template_id),
        ("duplicate_result_marker", lambda c: c.result_marker),
    ):
        seen: set[Any] = set()
        for contract in wiring.contracts:
            value = key(contract)
            if value in seen:
                problems.append(Problem(contract.operation, "incorrect", code))
            seen.add(value)
    return problems


def _check_global_tables(wiring: Wiring) -> list[Problem]:
    problems = []
    known = {contract.operation for contract in wiring.contracts}
    for name in wiring.registry:
        if name not in known and name not in _NON_SIMULATION_OPERATIONS:
            problems.append(Problem(name, "missing", "contract_for_registered_operation"))
    for template in wiring.templates.values():
        if template.get("operation") not in known:
            problems.append(Problem(str(template.get("operation")), "incorrect", "template_unknown_operation"))
    for name in wiring.evaluation_paths:
        if name not in known:
            problems.append(Problem(name, "missing", "contract_for_evaluator_path"))
    accepted = _repository_prefixes(wiring.repository_result_id)
    for prefix in sorted(accepted - _RESERVED_PREFIXES - {c.result_prefix for c in wiring.contracts}):
        problems.append(Problem(prefix, "incorrect", "repository_prefix_without_contract"))
    for name in sorted(wiring.repository_operations - known - {"verify_mathematics"}):
        problems.append(Problem(name, "incorrect", "repository_operation_without_contract"))
    return problems


def _repository_prefixes(pattern: re.Pattern[str]) -> frozenset[str]:
    match = re.match(r"^\^\(([a-z|]+)\)-", pattern.pattern)
    return frozenset(match.group(1).split("|")) if match else frozenset()


def _check_contract(contract: OperationContract, wiring: Wiring) -> list[Problem]:
    problems: list[Problem] = []

    def flag(kind: Literal["missing", "incorrect"], code: str) -> None:
        problems.append(Problem(contract.operation, kind, code))

    if not callable(wiring.registry.get(contract.operation)):
        flag("missing", "registry_entry")
    _check_models(contract, flag)
    if not _PREFIX.fullmatch(contract.result_prefix) or contract.result_prefix in _RESERVED_PREFIXES:
        flag("incorrect", "result_prefix_format")
    if not wiring.repository_result_id.fullmatch(f"{contract.result_prefix}-conformance1"):
        flag("missing", "repository_result_prefix")
    if contract.operation not in wiring.repository_operations:
        flag("missing", "repository_operation")
    if wiring.manifest_settings.get(contract.operation) is None:
        flag("missing", "manifest_settings")
    elif wiring.manifest_settings[contract.operation] != contract.manifest_settings:
        flag("incorrect", "manifest_settings")
    if contract.manifest_settings not in contract.result_model.model_fields:
        flag("incorrect", "manifest_settings_field")
    registered = [item for item in wiring.manifest_registered if item.get("name") == contract.operation]
    if not registered:
        flag("missing", "manifest_registration")
    elif registered != [{"name": contract.operation, "version": contract.simulator_version}]:
        flag("incorrect", "manifest_registration")
    field_name, value = contract.result_marker
    if wiring.infer_operation({field_name: value}).get("operation") != contract.operation:
        flag("incorrect", "stored_result_operation_inference")

    template = _template(contract, wiring)
    if template is None:
        flag("missing", "template")
        return problems
    parameters = {item["name"]: item["unit"] for item in template["parameters"]}
    if template.get("operation_version") != contract.simulator_version:
        flag("incorrect", "template_version")
    if template.get("model_envelope") != contract.model_envelope:
        flag("incorrect", "template_envelope")
    if contract.model_envelope is not None and contract.model_envelope not in wiring.envelope_checks:
        flag("missing", "specification_envelope_check")
    if any(wiring.evaluation_units.get(name) != unit for name, unit in parameters.items()):
        flag("incorrect", "evaluation_units")
    _check_units(parameters, template, flag)

    _check_evaluator(contract, wiring, parameters, flag)
    _check_audit(contract, wiring, parameters, flag)
    return problems


def _template(contract: OperationContract, wiring: Wiring) -> dict[str, Any] | None:
    matches = [item for item in wiring.templates.values() if item.get("operation") == contract.operation]
    if len(matches) != 1 or matches[0].get("template_id") != contract.template_id:
        return None
    return matches[0]


def _check_models(contract: OperationContract, flag: Callable[[str, str], None]) -> None:
    request_fields = contract.request_model.model_fields
    if request_fields.get("simulator") is None or request_fields["simulator"].default != contract.simulator:
        flag("incorrect", "request_simulator")
    if request_fields.get("simulator_version") is None or request_fields["simulator_version"].default != contract.simulator_version:
        flag("incorrect", "request_simulator_version")
    result_fields = contract.result_model.model_fields
    field_name, value = contract.result_marker
    if result_fields.get(field_name) is None or result_fields[field_name].default != value:
        flag("incorrect", "result_marker")
    try:
        provenance = result_fields["provenance"].annotation()
    except (KeyError, TypeError, ValueError):
        flag("missing", "result_provenance")
        return
    identity = (provenance.engine, provenance.simulator, provenance.simulator_version)
    if identity != (contract.record_engine, contract.simulator, contract.simulator_version):
        flag("incorrect", "provenance_identity")


def _check_units(parameters: dict[str, str], template: dict[str, Any], flag: Callable[[str, str], None]) -> None:
    from science.dimensions import parse_dimension, unit_matches

    for item in template["parameters"]:
        try:
            ok = unit_matches(item["unit"], parse_dimension(item["dimension"]))
        except Exception:
            ok = False
        if not ok:
            flag("incorrect", "template_unit_dimension")
            return


def _check_evaluator(
    contract: OperationContract,
    wiring: Wiring,
    parameters: dict[str, str],
    flag: Callable[[str, str], None],
) -> None:
    path = wiring.evaluation_paths.get(contract.operation)
    if path is None:
        flag("missing", "evaluator_path")
        return
    if not callable(path.get("run")):
        flag("missing", "evaluator_run")
    if path.get("metrics") != contract.metrics:
        flag("incorrect", "evaluator_metrics")
    if path.get("varied") != contract.varied_parameters or not contract.varied_parameters <= set(parameters):
        flag("incorrect", "evaluator_varied_parameters")
    if (path.get("envelope") is None) != (contract.model_envelope is None):
        flag("incorrect", "evaluator_envelope")
    allowed = path.get("sweep_parameters")
    allowed = frozenset(parameters) if allowed is None else allowed
    if not contract.sweep_parameters:
        if not contract.sweep_unsupported_reason:
            flag("missing", "sweep_unsupported_reason")
        if allowed:
            flag("incorrect", "sweeps_declared_unsupported_but_enabled")
    else:
        if contract.sweep_unsupported_reason:
            flag("incorrect", "sweep_unsupported_reason_with_support")
        if not contract.sweep_parameters <= set(parameters):
            flag("incorrect", "sweep_parameter_not_in_template")
        if allowed != contract.sweep_parameters:
            flag("incorrect", "evaluator_sweep_parameters")
        if not callable(path.get("sensitivity")) or not callable(path.get("uncertainty")):
            flag("missing", "evaluator_sweep_strategy")
    provenance = wiring.provenance({"operation": contract.operation, "template_id": contract.template_id})
    if provenance.get("engine") != contract.evaluation_engine:
        flag("incorrect", "evaluation_engine")
    if ("physical_validity" in provenance) != contract.evaluation_reports_physical_validity:
        flag("incorrect", "evaluation_physical_validity")


def _check_audit(
    contract: OperationContract,
    wiring: Wiring,
    parameters: dict[str, str],
    flag: Callable[[str, str], None],
) -> None:
    if not callable(wiring.audits.get(contract.record_audit)):
        flag("missing", "record_audit")
    run_audit = wiring.audits.get(contract.run_audit)
    if not callable(run_audit):
        flag("missing", "run_audit")
    if wiring.engine_by_operation.get(contract.operation) != contract.evaluation_engine:
        flag("incorrect", "audit_engine_by_operation")
    entry = wiring.run_audits.get(contract.evaluation_engine)
    if entry is None:
        flag("missing", "audit_run_dispatch")
    else:
        units, auditor = entry
        if run_audit is not None and auditor is not run_audit:
            flag("incorrect", "audit_run_dispatch")
        if set(units) != contract.metrics:
            flag("incorrect", "audit_metric_units")
    if (contract.evaluation_engine in wiring.per_sample_engines) != (contract.hand_error_rule == "per_sample"):
        flag("incorrect", "audit_hand_error_rule")
    profile = wiring.sweep_profiles.get(contract.evaluation_engine)
    if not contract.sweep_parameters:
        if profile is not None and profile.get("parameters"):
            flag("incorrect", "sweep_profile_for_unsupported_sweeps")
        return
    if profile is None:
        flag("missing", "sweep_profile")
        return
    if profile.get("parameters") != contract.sweep_parameters:
        flag("incorrect", "sweep_profile_parameters")
    if profile.get("inputs") != parameters:
        flag("incorrect", "sweep_profile_inputs")
    if not set(profile.get("outputs") or {}) <= contract.metrics:
        flag("incorrect", "sweep_profile_outputs")


def check_behavior(contract: OperationContract, wiring: Wiring | None = None) -> list[Problem]:
    """Run the operation once on its template baseline and follow the record through every consumer.

    Only the registered operation runs; nothing is persisted and no experiment executes.
    """
    from persistence.errors import PayloadInvalid
    from persistence.manifest import request_fingerprint
    from persistence.repository import _validate_computation
    from science.evaluation import _public_run

    wiring = wiring or live_wiring()
    problems: list[Problem] = []

    def flag(kind: Literal["missing", "incorrect"], code: str) -> None:
        problems.append(Problem(contract.operation, kind, code))

    template = _template(contract, wiring)
    operation = wiring.registry.get(contract.operation)
    if template is None or not callable(operation):
        flag("missing", "behavior_prerequisites")
        return problems
    baseline = {item["name"]: item["value"] for item in template["baseline"]}
    result = operation({"request_id": "sim-conform0001", **baseline})
    if not isinstance(result, contract.result_model) or result.status != "completed":
        flag("incorrect", "baseline_result")
        return problems
    record = result.model_dump(mode="json")
    if not record["result_id"].startswith(f"{contract.result_prefix}-"):
        flag("incorrect", "result_prefix")
    provenance = record.get("provenance") or {}
    if (provenance.get("engine"), provenance.get("simulator"), provenance.get("simulator_version")) != (
        contract.record_engine,
        contract.simulator,
        contract.simulator_version,
    ):
        flag("incorrect", "provenance_identity")
    if record.get("physical_validity", "not_assessed") != "not_assessed" or record.get("experiment_execution_budget", 0) != 0:
        flag("incorrect", "non_claims")
    audit = wiring.audits.get(contract.record_audit)
    if not callable(audit) or audit(copy.deepcopy(record))["status"] != "matched":
        flag("incorrect", "record_audit_result")
    stored = wiring.infer_operation(record)
    if stored.get("operation") != contract.operation:
        flag("incorrect", "stored_result_operation_inference")
    try:
        _validate_computation("run-conform0001", stored, None)
    except PayloadInvalid:
        flag("incorrect", "repository_validation")
    if request_fingerprint(stored) is None:
        flag("incorrect", "manifest_request_fingerprint")
    path = wiring.evaluation_paths.get(contract.operation)
    run_audit = wiring.audits.get(contract.run_audit)
    if path is None or not callable(path.get("run")) or not callable(run_audit):
        return problems
    config = {name: float(value) for name, value in baseline.items()}
    try:
        run = path["run"]("baseline", config, "c4base000001", {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-8})
    except (KeyError, TypeError, ValueError):
        flag("incorrect", "evaluator_run")
        return problems
    if run.get("error") is not None:
        flag("incorrect", "evaluator_run")
        return problems
    if ("operation" in run) != contract.run_labels_operation or run.get("operation", contract.operation) != contract.operation:
        flag("incorrect", "evaluator_run_operation_label")
    if any(run.get(metric) is None for metric in contract.metrics):
        flag("incorrect", "evaluator_run_metrics")
    if run_audit(_public_run(run))["status"] != "matched":
        flag("incorrect", "run_audit_result")
    return problems
