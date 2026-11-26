"""Integration contract for the registered bounded computation operations.

``domain`` names the research discipline an operation serves. The physics
operations are analytical simulations; ``count_sorting_comparisons`` counts
element comparisons of two fixed sorting implementations and
``count_heap_sort_comparisons`` those of a fixed heap sort on the same inputs.

Each ``OperationContract`` names, in one place, the identifiers that the
registry, templates, specification envelope, evaluator, independent audit,
persistence, and manifest must agree on. It holds data only. The equations,
refusal rules, and independent audits stay in their own modules and are not
generated from this table.

Some modules read their identifiers from here: approved template operations,
evaluator engine names, the audit's operation-to-engine map, the manifest's
settings and registered versions, the repository's result-id and operation
allow-lists, and the identity check and operation inference for stored results. The remaining wiring (registry functions, evaluator paths, run
auditors, sweep profiles, envelope checks, and the repository allow-lists) stays
where it is, and ``science.operation_conformance`` checks it against this table.

This module imports only the operation modules, so any module may import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from science.constant_acceleration import (
    SIMULATOR_NAME,
    SIMULATOR_VERSION,
    ConstantAccelerationRequest,
    SimulationResult,
)
from science.constant_jerk import JERK_SIMULATOR_NAME, JERK_SIMULATOR_VERSION, ConstantJerkRequest, ConstantJerkResult
from science.projectile_motion import (
    PROJECTILE_SIMULATOR_NAME,
    PROJECTILE_SIMULATOR_VERSION,
    ProjectileRequest,
    ProjectileResult,
)
from science.heap_sort_comparisons import HEAP_SIMULATOR_NAME, HEAP_SIMULATOR_VERSION, HeapSortRequest, HeapSortResult
from science.simple_harmonic_motion import SHM_SIMULATOR_NAME, SHM_SIMULATOR_VERSION, HarmonicRequest, HarmonicResult
from science.sorting_comparisons import SORTING_SIMULATOR_NAME, SORTING_SIMULATOR_VERSION, SortingRequest, SortingResult


@dataclass(frozen=True)
class OperationContract:
    """What one registered simulation must provide to every integration point.

    ``sweep_parameters`` lists the parameters the evaluator may sweep. An empty set
    means sweeps are deliberately unsupported, and ``sweep_unsupported_reason`` must
    then say why. ``result_marker`` is the (field, value) pair that identifies a
    stored result of this operation when its ``operation`` label is absent.
    """

    operation: str
    simulator: str
    simulator_version: str
    record_engine: str
    request_model: type
    result_model: type
    result_prefix: str
    result_marker: tuple[str, str]
    template_id: str
    model_envelope: str | None
    evaluation_engine: str
    metrics: frozenset[str]
    varied_parameters: frozenset[str]
    sweep_parameters: frozenset[str]
    record_audit: str
    run_audit: str
    hand_error_rule: Literal["flat", "per_sample"]
    run_labels_operation: bool
    manifest_settings: Literal["comparison", "consistency"]
    evaluation_reports_physical_validity: bool
    sweep_unsupported_reason: str | None = None
    domain: Literal["physics", "computer_science"] = "physics"


_ONE_DIMENSIONAL_METRICS = frozenset({"final_position", "final_velocity", "final_acceleration"})

# Order matters: the manifest lists registered operations in this order.
OPERATION_CONTRACTS: tuple[OperationContract, ...] = (
    OperationContract(
        operation="simulate_constant_acceleration",
        simulator=SIMULATOR_NAME,
        simulator_version=SIMULATOR_VERSION,
        record_engine="c2/constant-acceleration",
        request_model=ConstantAccelerationRequest,
        result_model=SimulationResult,
        result_prefix="simres",
        result_marker=("evaluation", "exact_constant_acceleration"),
        template_id="constant_acceleration",
        # The operation itself refuses peak speeds at or above 0.01c; the template has no envelope check.
        model_envelope=None,
        evaluation_engine="c4/constant-acceleration",
        metrics=frozenset({"final_position", "final_velocity"}),
        varied_parameters=frozenset({"acceleration"}),
        sweep_parameters=frozenset({"x0", "v0", "acceleration", "duration", "sample_count"}),
        record_audit="audit_simulation_record",
        run_audit="_audit_run",
        hand_error_rule="flat",
        # C4 runs of this operation predate the per-run operation label.
        run_labels_operation=False,
        manifest_settings="comparison",
        evaluation_reports_physical_validity=False,
    ),
    OperationContract(
        operation="simulate_constant_jerk",
        simulator=JERK_SIMULATOR_NAME,
        simulator_version=JERK_SIMULATOR_VERSION,
        record_engine="d1.2/constant-jerk",
        request_model=ConstantJerkRequest,
        result_model=ConstantJerkResult,
        result_prefix="jerkres",
        result_marker=("model", "constant_jerk"),
        template_id="constant_jerk",
        model_envelope="constant_jerk_peak_speed",
        evaluation_engine="c4/constant-jerk",
        metrics=_ONE_DIMENSIONAL_METRICS,
        varied_parameters=frozenset({"jerk"}),
        sweep_parameters=frozenset({"x0", "v0", "a0", "jerk", "duration", "sample_count"}),
        record_audit="audit_constant_jerk_record",
        run_audit="_audit_jerk_run",
        hand_error_rule="per_sample",
        run_labels_operation=True,
        manifest_settings="consistency",
        evaluation_reports_physical_validity=False,
    ),
    OperationContract(
        operation="simulate_projectile_motion",
        simulator=PROJECTILE_SIMULATOR_NAME,
        simulator_version=PROJECTILE_SIMULATOR_VERSION,
        record_engine="d1.3/projectile-motion",
        request_model=ProjectileRequest,
        result_model=ProjectileResult,
        result_prefix="projres",
        result_marker=("model", "projectile_motion"),
        template_id="projectile_motion",
        model_envelope="projectile_peak_speed",
        evaluation_engine="c4/projectile-motion",
        metrics=frozenset({"final_x_position", "final_y_position", "final_x_velocity", "final_y_velocity"}),
        varied_parameters=frozenset({"vx0", "vy0"}),
        sweep_parameters=frozenset({"vx0", "vy0"}),
        record_audit="audit_projectile_record",
        run_audit="_audit_projectile_run",
        hand_error_rule="per_sample",
        run_labels_operation=True,
        manifest_settings="consistency",
        evaluation_reports_physical_validity=True,
    ),
    OperationContract(
        operation="simulate_simple_harmonic_motion",
        simulator=SHM_SIMULATOR_NAME,
        simulator_version=SHM_SIMULATOR_VERSION,
        record_engine="d1.4/simple-harmonic-motion",
        request_model=HarmonicRequest,
        result_model=HarmonicResult,
        result_prefix="shmres",
        result_marker=("model", "simple_harmonic_motion"),
        template_id="simple_harmonic_motion",
        model_envelope="harmonic_envelope",
        evaluation_engine="c4/simple-harmonic-motion",
        metrics=_ONE_DIMENSIONAL_METRICS,
        varied_parameters=frozenset({"x0", "v0", "omega"}),
        sweep_parameters=frozenset({"x0", "v0", "omega"}),
        record_audit="audit_shm_record",
        run_audit="_audit_shm_run",
        hand_error_rule="per_sample",
        run_labels_operation=True,
        manifest_settings="consistency",
        evaluation_reports_physical_validity=True,
    ),
    OperationContract(
        operation="count_sorting_comparisons",
        simulator=SORTING_SIMULATOR_NAME,
        simulator_version=SORTING_SIMULATOR_VERSION,
        record_engine="d2.1/sorting-comparisons",
        request_model=SortingRequest,
        result_model=SortingResult,
        result_prefix="sortres",
        result_marker=("model", "sorting_comparisons"),
        template_id="sorting_comparisons",
        model_envelope="reversed_prefix_within_size",
        evaluation_engine="c4/sorting-comparisons",
        metrics=frozenset({"insertion_sort_comparisons", "merge_sort_comparisons"}),
        varied_parameters=frozenset({"reversed_prefix", "run_length", "key_repeat"}),
        sweep_parameters=frozenset({"input_size", "reversed_prefix", "run_length", "key_repeat"}),
        record_audit="audit_sorting_record",
        run_audit="_audit_sorting_run",
        hand_error_rule="flat",
        run_labels_operation=True,
        manifest_settings="consistency",
        evaluation_reports_physical_validity=False,
        domain="computer_science",
    ),
    OperationContract(
        operation="count_heap_sort_comparisons",
        simulator=HEAP_SIMULATOR_NAME,
        simulator_version=HEAP_SIMULATOR_VERSION,
        record_engine="d2.4/heap-sort-comparisons",
        request_model=HeapSortRequest,
        result_model=HeapSortResult,
        result_prefix="heapres",
        result_marker=("model", "heap_sort_comparisons"),
        template_id="heap_sort_comparisons",
        model_envelope="reversed_prefix_within_size",
        evaluation_engine="c4/heap-sort-comparisons",
        metrics=frozenset({"heap_sort_comparisons"}),
        varied_parameters=frozenset({"reversed_prefix", "run_length", "key_repeat"}),
        sweep_parameters=frozenset({"input_size", "reversed_prefix", "run_length", "key_repeat"}),
        record_audit="audit_heap_sort_record",
        run_audit="_audit_heap_sort_run",
        hand_error_rule="flat",
        run_labels_operation=True,
        manifest_settings="consistency",
        evaluation_reports_physical_validity=False,
        domain="computer_science",
    ),
)

CONTRACTS_BY_OPERATION = {contract.operation: contract for contract in OPERATION_CONTRACTS}
SIMULATION_OPERATIONS = frozenset(CONTRACTS_BY_OPERATION)

# The one operation -> result-id prefix table. Persistence builds its allow-lists from it.
RESULT_PREFIX_BY_OPERATION = {
    "verify_mathematics": "calcres",
    **{contract.operation: contract.result_prefix for contract in OPERATION_CONTRACTS},
}
EVALUATION_RESULT_PREFIX = "evalres"
_OPERATION_BY_PREFIX = {prefix: operation for operation, prefix in RESULT_PREFIX_BY_OPERATION.items()}


def result_prefix(result_id: object) -> str | None:
    """The part of a result id before the first hyphen, or None when there is none."""
    if not isinstance(result_id, str) or "-" not in result_id:
        return None
    return result_id.split("-", 1)[0]


def _marked_operations(result: dict[str, Any]) -> set[str]:
    """Operations whose identity markers appear on the result."""
    marked = set()
    engine = result.get("engine")
    if isinstance(engine, str) and engine.startswith("c1/"):
        marked.add("verify_mathematics")
    for contract in OPERATION_CONTRACTS:
        field, value = contract.result_marker
        if result.get(field) == value:
            marked.add(contract.operation)
    return marked


def computation_identity_problem(result: dict[str, Any], *, require_result_id: bool = True) -> str | None:
    """Why the result's operation, result-id prefix, markers, and provenance disagree, or None.

    Only fields that are present are compared, except the result id when
    ``require_result_id`` is set. The simulator version is not compared, so a
    record from an earlier version of the same simulator keeps its identity.
    """
    operation = result.get("operation")
    if operation not in RESULT_PREFIX_BY_OPERATION:
        return "unknown_operation"
    result_id = result.get("result_id")
    if result_id is not None or require_result_id:
        prefix = result_prefix(result_id)
        if prefix not in _OPERATION_BY_PREFIX:
            return "unknown_result_prefix"
        if prefix != RESULT_PREFIX_BY_OPERATION[operation]:
            return "result_prefix_mismatch"
    if _marked_operations(result) - {operation}:
        return "identity_mismatch"
    contract = CONTRACTS_BY_OPERATION.get(operation)
    if contract is None:
        if "engine" in result and not str(result.get("engine") or "").startswith("c1"):
            return "identity_mismatch"
        if isinstance(result.get("provenance"), dict):
            return "identity_mismatch"
        return None
    field, value = contract.result_marker
    if field in result and result[field] != value:
        return "identity_mismatch"
    provenance = result.get("provenance")
    if provenance is not None:
        if not isinstance(provenance, dict):
            return "provenance_mismatch"
        if "simulator" in provenance and provenance["simulator"] != contract.simulator:
            return "provenance_mismatch"
        engine = provenance.get("engine")
        if "engine" in provenance and (not isinstance(engine, str) or _engine_family(engine) != _engine_family(contract.record_engine)):
            return "provenance_mismatch"
    return None


def infer_operation(result: dict[str, Any]) -> str | None:
    """The operation a result's markers identify, or None when they are absent, ambiguous, or contradicted."""
    marked = _marked_operations(result)
    if len(marked) != 1:
        return None
    [operation] = marked
    if computation_identity_problem({**result, "operation": operation}, require_result_id=False) is not None:
        return None
    return operation


def _engine_family(engine: str) -> str:
    return engine.split("/", 1)[1] if "/" in engine else engine
