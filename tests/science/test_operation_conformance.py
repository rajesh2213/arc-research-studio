"""D1.5: every registered simulation conforms to its integration contract.

The mutation tests change copies of the wiring (``live_wiring`` copies every
table), or patch production tables with ``monkeypatch`` for one test only, and
check that conformance reports the expected problem. Problems are ``missing``
(integration absent) or ``incorrect`` (integration disagrees with the contract).
"""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

import science.evaluation as evaluation
import science.registry as registry
from science.operation_conformance import Problem, check_behavior, check_conformance, live_wiring, with_contract
from science.operation_contract import CONTRACTS_BY_OPERATION, OPERATION_CONTRACTS, SIMULATION_OPERATIONS

_SHM = "simulate_simple_harmonic_motion"
_PROJ = "simulate_projectile_motion"
_CA = "simulate_constant_acceleration"
_JERK = "simulate_constant_jerk"
_SORT = "count_sorting_comparisons"
_HEAP = "count_heap_sort_comparisons"


def _codes(problems: list[Problem], operation: str | None = None) -> set[tuple[str, str]]:
    return {(item.kind, item.code) for item in problems if operation is None or item.operation == operation}


def test_inventory_names_six_operations_with_distinct_identities() -> None:
    assert [c.operation for c in OPERATION_CONTRACTS] == [_CA, _JERK, _PROJ, _SHM, _SORT, _HEAP]
    assert [c.result_prefix for c in OPERATION_CONTRACTS] == ["simres", "jerkres", "projres", "shmres", "sortres", "heapres"]
    assert [c.simulator_version for c in OPERATION_CONTRACTS] == ["c2.1", "d1.2", "d1.3", "d1.4", "d2.1", "d2.4"]
    assert {c.evaluation_engine for c in OPERATION_CONTRACTS} == {
        "c4/constant-acceleration",
        "c4/constant-jerk",
        "c4/projectile-motion",
        "c4/simple-harmonic-motion",
        "c4/sorting-comparisons",
        "c4/heap-sort-comparisons",
    }
    assert [c.domain for c in OPERATION_CONTRACTS] == ["physics"] * 4 + ["computer_science"] * 2
    assert SIMULATION_OPERATIONS == {
        name for name in registry.COMPUTATION_OPERATIONS if name.startswith("simulate_")
    } | {_SORT, _HEAP}


def test_live_wiring_conforms() -> None:
    assert check_conformance() == []


@pytest.mark.parametrize("operation", sorted(CONTRACTS_BY_OPERATION))
def test_each_operation_behaves_as_declared_end_to_end(operation: str) -> None:
    assert check_behavior(CONTRACTS_BY_OPERATION[operation]) == []


def test_centralized_tables_are_derived_from_the_contract() -> None:
    import persistence.manifest as manifest
    import science.experiment_templates as templates
    import science.independent_validation as audit

    assert templates.APPROVED_OPERATIONS == SIMULATION_OPERATIONS
    assert audit._ENGINE_BY_OPERATION == {c.operation: c.evaluation_engine for c in OPERATION_CONTRACTS}
    assert manifest._SIMULATION_SETTINGS == {c.operation: c.manifest_settings for c in OPERATION_CONTRACTS}
    assert [item["name"] for item in manifest._REGISTERED] == [
        "verify_mathematics", _CA, _JERK, _PROJ, _SHM, _SORT, _HEAP, "generate_experiment_specification", "evaluate_experiment"
    ]


                               


@pytest.mark.parametrize(
    ("break_wiring", "operation", "expected"),
    [
        (lambda w: w.registry.pop(_SHM), _SHM, ("missing", "registry_entry")),
        (lambda w: w.audits.pop("audit_projectile_record"), _PROJ, ("missing", "record_audit")),
        (lambda w: w.audits.pop("_audit_jerk_run"), _JERK, ("missing", "run_audit")),
        (lambda w: w.run_audits.pop("c4/simple-harmonic-motion"), _SHM, ("missing", "audit_run_dispatch")),
        (lambda w: w.evaluation_paths.pop(_SHM), _SHM, ("missing", "evaluator_path")),
        (lambda w: w.sweep_profiles.pop("c4/projectile-motion"), _PROJ, ("missing", "sweep_profile")),
        (lambda w: w.templates.pop("simple_harmonic_motion"), _SHM, ("missing", "template")),
        (lambda w: w.envelope_checks.pop("harmonic_envelope"), _SHM, ("missing", "specification_envelope_check")),
        (lambda w: w.manifest_settings.pop(_JERK), _JERK, ("missing", "manifest_settings")),
        (
            lambda w: setattr(w, "manifest_registered", tuple(i for i in w.manifest_registered if i["name"] != _SHM)),
            _SHM,
            ("missing", "manifest_registration"),
        ),
        (
            lambda w: setattr(w, "repository_operations", w.repository_operations - {_SHM}),
            _SHM,
            ("missing", "repository_operation"),
        ),
        (
            lambda w: setattr(w, "repository_result_id", re.compile(r"^(calcres|simres|jerkres|projres|evalres)-[a-z0-9-]{4,40}$")),
            _SHM,
            ("missing", "repository_result_prefix"),
        ),
    ],
)
def test_missing_integration_is_reported(break_wiring, operation: str, expected: tuple[str, str]) -> None:
    wiring = live_wiring()
    break_wiring(wiring)
    assert expected in _codes(check_conformance(wiring), operation)


def test_registered_simulation_without_a_contract_is_reported() -> None:
    wiring = live_wiring()
    wiring.registry["simulate_damped_oscillator"] = registry.COMPUTATION_OPERATIONS[_SHM]
    wiring.evaluation_paths["simulate_damped_oscillator"] = wiring.evaluation_paths[_SHM]
    codes = _codes(check_conformance(wiring), "simulate_damped_oscillator")
    assert codes == {("missing", "contract_for_registered_operation"), ("missing", "contract_for_evaluator_path")}


def test_a_new_contract_without_wiring_is_caught_before_any_workflow_runs() -> None:
    wiring = live_wiring()
    future = replace(
        CONTRACTS_BY_OPERATION[_SHM],
        operation="simulate_future_model",
        result_prefix="futres",
        record_engine="d9/future-model",
        evaluation_engine="c4/future-model",
        template_id="future_model",
        result_marker=("model", "future_model"),
    )
    wiring.contracts = (*wiring.contracts, future)
    codes = _codes(check_conformance(wiring), "simulate_future_model")
    assert {
        ("missing", "registry_entry"),
        ("missing", "repository_result_prefix"),
        ("missing", "repository_operation"),
        ("missing", "manifest_settings"),
        ("missing", "manifest_registration"),
        ("missing", "template"),
        ("incorrect", "stored_result_operation_inference"),
        ("incorrect", "provenance_identity"),
        ("incorrect", "result_marker"),
    } <= codes
    assert _codes(check_behavior(future, wiring)) == {("missing", "behavior_prerequisites")}


                                   


@pytest.mark.parametrize(
    ("break_wiring", "operation", "expected"),
    [
        (lambda w: w.templates["projectile_motion"].update(operation="simulate_unknown"), "simulate_unknown",
         ("incorrect", "template_unknown_operation")),
        (lambda w: w.templates["constant_jerk"].update(operation_version="d1.1"), _JERK, ("incorrect", "template_version")),
        (lambda w: w.templates["constant_jerk"].update(model_envelope="harmonic_envelope"), _JERK,
         ("incorrect", "template_envelope")),
        (lambda w: w.evaluation_units.update(omega="Hz"), _SHM, ("incorrect", "evaluation_units")),
        (lambda w: w.evaluation_paths[_SHM].update(metrics=frozenset({"final_x_position"})), _SHM,
         ("incorrect", "evaluator_metrics")),
        (lambda w: w.evaluation_paths[_PROJ].update(varied=frozenset({"g"})), _PROJ,
         ("incorrect", "evaluator_varied_parameters")),
        (lambda w: w.evaluation_paths[_JERK].update(envelope=None), _JERK, ("incorrect", "evaluator_envelope")),
        (lambda w: w.evaluation_paths[_PROJ].update(sweep_parameters=None), _PROJ,
         ("incorrect", "evaluator_sweep_parameters")),
        (lambda w: w.sweep_profiles["c4/simple-harmonic-motion"].update(parameters=frozenset({"x0"})), _SHM,
         ("incorrect", "sweep_profile_parameters")),
        (lambda w: w.sweep_profiles["c4/simple-harmonic-motion"].update(inputs={"x0": "m"}), _SHM,
         ("incorrect", "sweep_profile_inputs")),
        (lambda w: w.run_audits.update({"c4/simple-harmonic-motion": w.run_audits["c4/projectile-motion"]}), _SHM,
         ("incorrect", "audit_run_dispatch")),
        (lambda w: w.engine_by_operation.update({_SHM: "c4/constant-jerk"}), _SHM,
         ("incorrect", "audit_engine_by_operation")),
        (lambda w: setattr(w, "per_sample_engines", w.per_sample_engines - {"c4/projectile-motion"}), _PROJ,
         ("incorrect", "audit_hand_error_rule")),
        (lambda w: w.manifest_settings.update({_SHM: "comparison"}), _SHM, ("incorrect", "manifest_settings")),
        (lambda w: setattr(w, "manifest_registered", tuple(
            {**i, "version": "d1.3"} if i["name"] == _SHM else i for i in w.manifest_registered)), _SHM,
         ("incorrect", "manifest_registration")),
        (lambda w: setattr(w, "infer_operation", lambda result: dict(result)), _SHM,
         ("incorrect", "stored_result_operation_inference")),
        (lambda w: setattr(w, "provenance", lambda template: {"engine": "c4/constant-acceleration"}), _SHM,
         ("incorrect", "evaluation_engine")),
        (lambda w: setattr(w, "repository_operations", w.repository_operations | {"simulate_orbit"}), "simulate_orbit",
         ("incorrect", "repository_operation_without_contract")),
    ],
)
def test_incorrect_wiring_is_reported(break_wiring, operation: str, expected: tuple[str, str]) -> None:
    wiring = live_wiring()
    break_wiring(wiring)
    assert expected in _codes(check_conformance(wiring), operation)


def test_template_routed_to_another_simulator_is_reported() -> None:
    wiring = live_wiring()
    wiring.templates["projectile_motion"]["operation"] = _SHM
    problems = _codes(check_conformance(wiring))
    assert ("missing", "template") in problems


@pytest.mark.parametrize(
    ("operation", "changes", "expected"),
    [
        (_JERK, {"result_prefix": "simres"}, ("incorrect", "duplicate_result_prefix")),
        (_JERK, {"operation": _CA}, ("incorrect", "duplicate_operation")),
        (_SHM, {"result_prefix": "SHM"}, ("incorrect", "result_prefix_format")),
        (_SHM, {"result_prefix": "evalres"}, ("incorrect", "result_prefix_format")),
        (_SHM, {"record_engine": "d1.3/projectile-motion"}, ("incorrect", "provenance_identity")),
        (_SHM, {"simulator": "projectile_motion"}, ("incorrect", "request_simulator")),
        (_SHM, {"simulator_version": "d1.3"}, ("incorrect", "request_simulator_version")),
        (_SHM, {"evaluation_engine": "c4/projectile-motion"}, ("incorrect", "duplicate_evaluation_engine")),
        (_SHM, {"evaluation_engine": "c4/projectile-motion"}, ("incorrect", "evaluation_engine")),
        (_SHM, {"result_marker": ("model", "projectile_motion")}, ("incorrect", "result_marker")),
        (_PROJ, {"manifest_settings": "comparison"}, ("incorrect", "manifest_settings_field")),
        (_PROJ, {"evaluation_reports_physical_validity": False}, ("incorrect", "evaluation_physical_validity")),
    ],
)
def test_inconsistent_contract_identity_is_reported(operation: str, changes: dict, expected: tuple[str, str]) -> None:
    assert expected in _codes(check_conformance(with_contract(live_wiring(), operation, **changes)))


                                  


@pytest.mark.parametrize(
    ("operation", "changes", "expected"),
    [
        (_SHM, {"metrics": frozenset({"final_position", "final_velocity", "final_acceleration", "final_x_position"})},
         {("incorrect", "evaluator_metrics"), ("incorrect", "audit_metric_units")}),
        (_PROJ, {"sweep_parameters": frozenset({"vx0", "vy0", "g"})},
         {("incorrect", "evaluator_sweep_parameters"), ("incorrect", "sweep_profile_parameters")}),
        (_SHM, {"sweep_parameters": frozenset({"x0", "v0", "omega", "mass"})},
         {("incorrect", "sweep_parameter_not_in_template")}),
        (_PROJ, {"varied_parameters": frozenset({"vx0", "vy0", "g"})}, {("incorrect", "evaluator_varied_parameters")}),
        (_JERK, {"model_envelope": None}, {("incorrect", "template_envelope"), ("incorrect", "evaluator_envelope")}),
        (_SHM, {"sweep_unsupported_reason": "Not needed."}, {("incorrect", "sweep_unsupported_reason_with_support")}),
    ],
)
def test_claimed_but_unsupported_capabilities_are_reported(operation: str, changes: dict, expected: set) -> None:
    assert expected <= _codes(check_conformance(with_contract(live_wiring(), operation, **changes)), operation)


                                      


def test_declaring_sweeps_unsupported_without_disabling_them_is_reported() -> None:
    wiring = with_contract(live_wiring(), _PROJ, sweep_parameters=frozenset())
    assert _codes(check_conformance(wiring), _PROJ) == {
        ("missing", "sweep_unsupported_reason"),
        ("incorrect", "sweeps_declared_unsupported_but_enabled"),
        ("incorrect", "sweep_profile_for_unsupported_sweeps"),
    }


def test_deliberately_unsupported_sweeps_conform_when_declared_and_disabled() -> None:
    wiring = with_contract(
        live_wiring(), _PROJ, sweep_parameters=frozenset(), sweep_unsupported_reason="Sweeps are not offered."
    )
    wiring.evaluation_paths[_PROJ]["sweep_parameters"] = frozenset()
    wiring.sweep_profiles.pop("c4/projectile-motion")
    assert check_conformance(wiring) == []


def test_an_empty_sweep_allow_list_makes_the_evaluator_refuse_sweeps(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_projectile_integration import _evaluate as projectile_evaluate

    sweep = {"parameter": "vx0", "lower": 1.0, "upper": 2.0, "samples": 2, "unit": "m/s"}
    assert projectile_evaluate(sensitivity=sweep).status == "completed"
    monkeypatch.setitem(evaluation._PATHS[_PROJ], "sweep_parameters", frozenset())
    refused = projectile_evaluate(sensitivity=sweep)
    assert refused.status == "rejected" and refused.errors[0]["code"] == "unsupported" and refused.runs == []


                                       


def test_operation_specific_differences_are_declared_not_errors() -> None:
    ca = CONTRACTS_BY_OPERATION[_CA]
    assert (ca.run_labels_operation, ca.hand_error_rule, ca.manifest_settings, ca.model_envelope) == (
        False, "flat", "comparison", None
    )
    assert CONTRACTS_BY_OPERATION[_PROJ].metrics.isdisjoint(CONTRACTS_BY_OPERATION[_SHM].metrics)
    assert CONTRACTS_BY_OPERATION[_PROJ].sweep_parameters != CONTRACTS_BY_OPERATION[_JERK].sweep_parameters
    assert check_conformance() == []


@pytest.mark.parametrize(
    ("operation", "changes", "expected"),
    [
        (_CA, {"run_labels_operation": True}, ("incorrect", "evaluator_run_operation_label")),
        (_SHM, {"run_labels_operation": False}, ("incorrect", "evaluator_run_operation_label")),
        (_SHM, {"result_prefix": "projres"}, ("incorrect", "result_prefix")),
        (_JERK, {"record_engine": "d1.3/projectile-motion"}, ("incorrect", "provenance_identity")),
    ],
)
def test_behavior_check_catches_mismatched_declarations(operation: str, changes: dict, expected: tuple[str, str]) -> None:
    wiring = with_contract(live_wiring(), operation, **changes)
    contract = next(c for c in wiring.contracts if c.operation == operation)
    assert expected in _codes(check_behavior(contract, wiring))


def test_behavior_check_catches_an_evaluator_path_bound_to_another_simulator() -> None:
    wiring = live_wiring()
    wiring.evaluation_paths[_SHM]["run"] = wiring.evaluation_paths[_JERK]["run"]
    assert ("incorrect", "evaluator_run") in _codes(check_behavior(CONTRACTS_BY_OPERATION[_SHM], wiring))


def test_behavior_check_catches_a_record_audit_bound_to_another_model() -> None:
    wiring = live_wiring()
    wiring.audits["audit_shm_record"] = wiring.audits["audit_projectile_record"]
    assert ("incorrect", "record_audit_result") in _codes(check_behavior(CONTRACTS_BY_OPERATION[_SHM], wiring))


                                 


@pytest.mark.parametrize("operation", sorted(CONTRACTS_BY_OPERATION))
def test_evaluator_runs_dispatch_only_to_their_own_operation(operation: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name) or original(name, req))
    assert check_behavior(CONTRACTS_BY_OPERATION[operation]) == []
    assert calls == [operation]


@pytest.mark.parametrize(
    ("source", "target"),
    [(s, t) for s in sorted(CONTRACTS_BY_OPERATION) for t in sorted(CONTRACTS_BY_OPERATION) if s != t],
)
def test_one_operations_inputs_are_refused_by_every_other_simulator(source: str, target: str) -> None:
    from science.experiment_templates import TEMPLATES

    template = TEMPLATES[CONTRACTS_BY_OPERATION[source].template_id]
    payload = {"request_id": "sim-route0001", **{item["name"]: item["value"] for item in template["baseline"]}}
    if {source, target} == {_SORT, _HEAP}:
                                                                                                           
        payload["simulator"] = CONTRACTS_BY_OPERATION[source].simulator
        assert registry.run_registered_computation(source, payload).status == "completed"
    result = registry.run_registered_computation(target, payload)
    assert result.status == "failed" and result.executed is False


@pytest.mark.parametrize("operation", sorted(CONTRACTS_BY_OPERATION))
def test_record_audits_recompute_without_calling_the_operation(operation: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    import science.independent_validation as audit
    from science.experiment_templates import TEMPLATES

    contract = CONTRACTS_BY_OPERATION[operation]
    template = TEMPLATES[contract.template_id]
    payload = {"request_id": "sim-indep0001", **{item["name"]: item["value"] for item in template["baseline"]}}
    record = registry.COMPUTATION_OPERATIONS[operation](payload).model_dump(mode="json")

    def forbidden(*args, **kwargs):
        raise AssertionError("audit invoked the operation")

    module = importlib.import_module(contract.result_model.__module__)
    monkeypatch.setattr(module, operation, forbidden)
    monkeypatch.setitem(registry.COMPUTATION_OPERATIONS, operation, forbidden)
    monkeypatch.setattr(registry, "run_registered_computation", forbidden)
    monkeypatch.setattr(audit, "run_registered_computation", forbidden)
    assert getattr(audit, contract.record_audit)(record)["status"] == "matched"
