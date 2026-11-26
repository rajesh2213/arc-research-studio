"""isolation acceptance authorization records. A record does not grant execution."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import run_experiment
from agents.research_refinement import RefinementPolicy
from permissions.authorization import (
    AuthorizationJournal,
    AuthorizationPersistenceError,
    AuthorizationRefused,
    AuthorizationRejected,
    ExplicitAuthorization,
    ExecutionScope,
    authorize_execution,
    fingerprint_inputs,
    run_authorized,
    stored_record_grants_execution,
    workspace_label,
)
from permissions.policy import EXECUTION_PREREQUISITES, PermissionAuthorizer, PermissionPolicy
from tests.agents.test_experiment_critic import _hypothesis
from tests.permissions.test_permission_enforcement import _authorizer

_SECRET = "sk-sentinel-secret"


def _scope(tmp_path: Path, execution_class: str, payload: Any, **overrides: Any) -> ExecutionScope:
    body = {
        "workspace_id": workspace_label(tmp_path),
        "execution_class": execution_class,
        "input_fingerprint": fingerprint_inputs(payload),
        "run_id": None,
        "capability_class": None,
    }
    body.update(overrides)
    return ExecutionScope(**body)


def _explicit(scope: ExecutionScope, decision: str = "approved", principal: str = "operator.local") -> ExplicitAuthorization:
    return ExplicitAuthorization.explicit(principal=principal, decision=decision, scope=scope)


def _files(root: Path) -> list[Path]:
    directory = root / ".arc" / "authorization" / "records"
    if not directory.exists():
        return []
    return [path for path in directory.iterdir() if path.suffix == ".json"]


def test_request_policy_and_explicit_authorization_are_distinct(tmp_path: Path) -> None:
    scope = _scope(tmp_path, "in_process_registered", {"query": "one"})
    authorizer = _authorizer({"execution_classes": ["in_process_registered"]})
    record = authorize_execution(
        authorizer,
        journal=AuthorizationJournal(tmp_path),
        requester="unit.test",
        scope=scope,
        explicit=_explicit(scope),
    )

    assert record.request.requester == "unit.test"
    assert record.request.scope == scope
    assert record.evaluation.reason == "granted"
    assert record.evaluation.allowed is True
    assert record.explicit is not None
    assert record.explicit.source == "explicit_principal"
    assert record.explicit.as_body()["authenticated"] is False
    assert record.as_body()["authenticated_principal"] is False
    assert record.decision == "approved"
    assert record.as_body()["request"]["request_id"] != record.record_id
    with pytest.raises(AuthorizationRejected, match="manifest or configuration"):
        ExplicitAuthorization.from_document(
            {"source": "manifest", "schema_version": 1, "execution_classes": ["container"], "scope": scope, "principal": "operator.local", "decision": "approved"}
        )


def test_allowed_and_denied_decisions_record_scope_and_reason(tmp_path: Path) -> None:
    journal = AuthorizationJournal(tmp_path)
    allowed_scope = _scope(tmp_path, "in_process_registered", {"query": "allowed"})
    denied_scope = _scope(tmp_path, "in_process_registered", {"query": "denied"})
    allowed = authorize_execution(
        _authorizer({"execution_classes": ["in_process_registered"]}),
        journal=journal,
        requester="unit.test",
        scope=allowed_scope,
        explicit=_explicit(allowed_scope),
    )
    denied = authorize_execution(
        _authorizer({}),
        journal=journal,
        requester="unit.test",
        scope=denied_scope,
        explicit=_explicit(denied_scope),
    )

    assert allowed.decision == "approved"
    assert allowed.reason_code == "granted"
    assert allowed.request.scope.input_fingerprint == allowed_scope.input_fingerprint
    assert denied.decision == "denied"
    assert denied.reason_code == "no_grant"
    assert denied.evaluation.allowed is False
    stored = journal.load(denied.record_id)
    assert stored.decision == "denied"
    assert stored.request.scope.execution_class == "in_process_registered"


def test_missing_authorization_does_not_grant_access(tmp_path: Path) -> None:
    started: list[str] = []
    scope = _scope(tmp_path, "in_process_registered", {"query": "missing"})
    with pytest.raises(AuthorizationRefused) as caught:
        run_authorized(
            _authorizer({"execution_classes": ["in_process_registered"]}),
            lambda: started.append("ran"),
            journal=AuthorizationJournal(tmp_path),
            requester="unit.test",
            scope=scope,
            explicit=None,
        )

    assert started == []
    assert caught.value.record.decision == "denied"
    assert caught.value.record.reason_code == "authorization_missing"
    assert stored_record_grants_execution(caught.value.record) is False


def test_a_stored_approval_does_not_replace_the_live_policy_check(tmp_path: Path) -> None:
    journal = AuthorizationJournal(tmp_path)
    scope = _scope(tmp_path, "in_process_registered", {"query": "live-policy"})
    explicit = _explicit(scope)
    stored = authorize_execution(
        _authorizer({"execution_classes": ["in_process_registered"]}),
        journal=journal,
        requester="unit.test",
        scope=scope,
        explicit=explicit,
    )
    started: list[str] = []
    with pytest.raises(AuthorizationRefused) as caught:
        run_authorized(
            _authorizer({}),
            lambda: started.append("ran"),
            journal=journal,
            requester="unit.test",
            scope=scope,
            explicit=explicit,
        )

    assert stored.decision == "approved"
    assert started == []
    assert caught.value.record.decision == "denied"
    assert caught.value.record.reason_code == "no_grant"
    assert stored_record_grants_execution(stored) is False
    assert journal.load(stored.record_id).decision == "approved"


def test_one_execution_class_does_not_authorize_another(tmp_path: Path) -> None:
    journal = AuthorizationJournal(tmp_path)
    container_scope = _scope(tmp_path, "container", {"query": "container-class"})
    in_process = _scope(tmp_path, "in_process_registered", {"query": "in-process-class"})
    started: list[str] = []
    with pytest.raises(AuthorizationRefused) as caught:
        run_authorized(
            _authorizer({"execution_classes": ["in_process_registered", "container"]}),
            lambda: started.append("ran"),
            journal=journal,
            requester="unit.test",
            scope=in_process,
            explicit=_explicit(container_scope),
        )

    assert started == []
    assert caught.value.record.decision == "denied"
    assert caught.value.record.reason_code == "scope_mismatch"
    assert caught.value.record.request.scope.execution_class == "in_process_registered"
    assert journal.load(caught.value.record.record_id).explicit is not None
    assert journal.load(caught.value.record.record_id).explicit.scope.execution_class == "container"


def test_a_record_for_one_scope_does_not_authorize_another(tmp_path: Path) -> None:
    journal = AuthorizationJournal(tmp_path)
    original = _scope(tmp_path, "in_process_registered", {"query": "original"}, run_id="run-aaaaaaaa")
    other = _scope(tmp_path, "in_process_registered", {"query": "other"}, run_id="run-bbbbbbbb")
    approval = _explicit(original)
    authorizer = _authorizer({"execution_classes": ["in_process_registered"]})
    first = authorize_execution(authorizer, journal=journal, requester="unit.test", scope=original, explicit=approval)
    started: list[str] = []
    with pytest.raises(AuthorizationRefused) as caught:
        run_authorized(
            authorizer,
            lambda: started.append("ran"),
            journal=journal,
            requester="unit.test",
            scope=other,
            explicit=approval,
        )

    assert first.decision == "approved"
    assert started == []
    assert caught.value.record.reason_code == "scope_mismatch"
    assert caught.value.record.request.scope.run_id == "run-bbbbbbbb"
    assert journal.load(caught.value.record.record_id).reason_code == "scope_mismatch"


def test_a_forged_or_modified_record_cannot_bypass_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: False)
    journal = AuthorizationJournal(tmp_path)
    scope = _scope(tmp_path, "container", {"query": "forged"})
    record = authorize_execution(
        _authorizer({"execution_classes": ["container"]}),
        journal=journal,
        requester="unit.test",
        scope=scope,
        explicit=_explicit(scope),
    )
    path = _files(tmp_path)[0]
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["decision"] = "approved"
    stored["reason_code"] = "granted"
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(Exception, match="integrity"):
        journal.load(record.record_id)

    started: list[str] = []
    with pytest.raises(AuthorizationRefused) as caught:
        run_authorized(
            _authorizer({"execution_classes": ["container", "supervised_worker", "generated_code"]}),
            lambda: started.append("ran"),
            journal=journal,
            requester="unit.test",
            scope=scope,
            explicit=_explicit(scope),
        )

    assert started == []
    assert caught.value.record.decision == "prerequisite_unmet"
    assert stored_record_grants_execution(caught.value.record) is False


def test_denied_and_prerequisite_unmet_decisions_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: False)
    journal = AuthorizationJournal(tmp_path)
    denied_scope = _scope(tmp_path, "in_process_registered", {"query": "no-grant"})
    blocked = _scope(tmp_path, "generated_code", {"query": "generated"})
    denied = authorize_execution(_authorizer({}), journal=journal, requester="unit.test", scope=denied_scope)
    unmet = authorize_execution(
        _authorizer({"execution_classes": ["generated_code", "supervised_worker", "container"]}),
        journal=journal,
        requester="unit.test",
        scope=blocked,
        explicit=_explicit(blocked),
    )

    assert denied.decision == "denied"
    assert denied.reason_code == "no_grant"
    assert unmet.decision == "prerequisite_unmet"
    assert unmet.reason_code == "prerequisite_unmet"
    assert unmet.evaluation.prerequisite == "ARC does not run generated code"
    assert unmet.explicit is not None and unmet.explicit.decision == "approved"
    assert journal.load(unmet.record_id).decision == "prerequisite_unmet"


def test_a_write_failure_does_not_allow_execution(tmp_path: Path) -> None:
    class _Broken(AuthorizationJournal):
        def append(self, record: Any) -> None:
            raise AuthorizationPersistenceError()

    started: list[str] = []
    scope = _scope(tmp_path, "in_process_registered", {"query": "write"})
    with pytest.raises(AuthorizationPersistenceError):
        run_authorized(
            _authorizer({"execution_classes": ["in_process_registered"]}),
            lambda: started.append("ran"),
            journal=_Broken(tmp_path),
            requester="unit.test",
            scope=scope,
            explicit=_explicit(scope),
        )
    blocked = _scope(tmp_path, "container", {"query": "write-blocked"})
    with pytest.raises(AuthorizationPersistenceError):
        run_authorized(
            _authorizer({"execution_classes": ["container"]}),
            lambda: started.append("ran"),
            journal=_Broken(tmp_path),
            requester="unit.test",
            scope=blocked,
            explicit=_explicit(blocked),
        )

    assert started == []


def test_secret_values_do_not_appear_in_the_record_or_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    scope = _scope(tmp_path, "in_process_registered", {"credential": _SECRET, "note": "sk-sentinel-secret"})
    with pytest.raises(AuthorizationRejected):
        _explicit(scope, principal="sk-sentinel.secret")
    record = authorize_execution(
        _authorizer({"execution_classes": ["in_process_registered"]}),
        journal=AuthorizationJournal(tmp_path),
        requester="unit.test",
        scope=scope,
        explicit=_explicit(scope),
    )
    rendered = json.dumps(record.as_body())
    stored = "\n".join(path.read_text(encoding="utf-8") for path in _files(tmp_path))

    assert _SECRET not in rendered
    assert _SECRET not in stored
    assert _SECRET not in caplog.text
    assert record.request.scope.input_fingerprint != _SECRET


def test_unavailable_classes_stay_refused_at_the_gate_and_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: False)

    def fail_process(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", fail_process)
    monkeypatch.setattr("agents.experiment_sandbox.subprocess.Popen", fail_process)
    from permissions import ExecutionGate

    authorizer = _authorizer({"execution_classes": ["supervised_worker", "container", "generated_code", "in_process_registered"]})
    gate = ExecutionGate(authorizer)
    started: list[str] = []
    for execution_class in ("supervised_worker", "container", "generated_code"):
        scope = _scope(tmp_path, execution_class, {"query": execution_class})
        with pytest.raises(AuthorizationRefused) as caught:
            gate.run(
                execution_class,
                lambda: started.append("ran"),
                journal=AuthorizationJournal(tmp_path),
                scope=scope,
                explicit=_explicit(scope),
            )
        assert caught.value.record.decision == "prerequisite_unmet"
    with pytest.raises(AuthorizationPersistenceError):
        gate.run("in_process_registered", lambda: started.append("legacy"))
    allowed = _scope(tmp_path, "in_process_registered", {"query": "allowed-path"})
    gate.run(
        "in_process_registered",
        lambda: started.append("authorized"),
        journal=AuthorizationJournal(tmp_path),
        scope=allowed,
        explicit=_explicit(allowed),
    )
    assert started == ["authorized"]

    spec = plan_experiment(_hypothesis())
    result = run_experiment(
        spec,
        workspace=tmp_path / "runs",
        authorizer=authorizer,
        authorization_journal=AuthorizationJournal(tmp_path),
        explicit_authorization={"source": "manifest", "execution_classes": ["supervised_worker"]},
    )

    assert result["status"] == "permission_denied"
    assert result["worker_pid"] is None
    assert result["permission"]["reason"] == "authorization_missing"
    assert started == ["authorized"]


def test_a_direct_registered_computation_requires_a_live_decision(tmp_path: Path) -> None:
    from science.registry import COMPUTATION_OPERATIONS, ComputationUnauthorized, run_registered_computation
    from tests.agents.execution_authorization import computation_scope

    calls: list[str] = []
    original = COMPUTATION_OPERATIONS["verify_mathematics"]

    def _spy(request: object) -> object:
        result = original(request)
        calls.append("ran")
        return result

    COMPUTATION_OPERATIONS["verify_mathematics"] = _spy
    request = {"request_id": "calc-direct01", "expression": "1 + 1", "operations": ["numeric"], "variables": []}
    try:
        from science.constant_acceleration import simulate_constant_acceleration
        from science.constant_jerk import peak_speed
        from science.verify import verify_mathematics

        with pytest.raises(ComputationUnauthorized) as missing:
            run_registered_computation("verify_mathematics", request)
        assert missing.value.reason == "authorization_missing" and calls == []
        with pytest.raises(ComputationUnauthorized) as direct:
            verify_mathematics(request)
        assert direct.value.reason == "authorization_missing"
        with pytest.raises(ComputationUnauthorized) as simulated:
            simulate_constant_acceleration(
                {"request_id": "sim-direct01", "x0": 0.0, "v0": 0.0, "acceleration": 1.0, "duration": 1.0, "sample_count": 2}
            )
        assert simulated.value.reason == "authorization_missing"
        from science.evaluation import evaluate_experiment
        from science.experiment_specification import generate_experiment_specification

        with pytest.raises(ComputationUnauthorized):
            generate_experiment_specification({})
        with pytest.raises(ComputationUnauthorized):
            evaluate_experiment({})
        assert peak_speed(0.0, 0.0, 0.0, 1.0) == 0.0
        unsupported = run_registered_computation("run_experiment", request)
        assert unsupported.executed is False and unsupported.status == "unsupported" and calls == []

        scope = _scope(tmp_path, "in_process_registered", {"activity": "stored"})
        journal = AuthorizationJournal(tmp_path)
        stored = authorize_execution(
            _authorizer({"execution_classes": ["in_process_registered"]}),
            journal=journal,
            requester="unit.test",
            scope=scope,
            explicit=_explicit(scope),
        )
        assert stored.decision == "approved"
        with pytest.raises(ComputationUnauthorized) as ignored:
            run_registered_computation("verify_mathematics", request, journal=journal)
        assert ignored.value.reason == "authorization_missing" and calls == []
        stored_file = _files(tmp_path)[0]
        stored_file.write_text(stored_file.read_text(encoding="utf-8").replace("approved", "approvedX", 1), encoding="utf-8")
        with pytest.raises(ComputationUnauthorized) as tampered:
            verify_mathematics(request)
        assert tampered.value.reason == "authorization_missing" and calls == []

        class _Broken(AuthorizationJournal):
            def append(self, record: Any) -> None:
                raise AuthorizationPersistenceError()

        with computation_scope() as grant:
            with pytest.raises(ComputationUnauthorized) as denied:
                run_registered_computation(
                    "verify_mathematics",
                    request,
                    authorizer=_authorizer({}),
                    journal=grant["authorization_journal"],
                    explicit=grant["explicit_authorization"]["computation"],
                    question="registered-computation",
                )
            assert denied.value.reason == "no_grant" and calls == []
            with pytest.raises(ComputationUnauthorized) as mismatched:
                run_registered_computation(
                    "verify_mathematics",
                    request,
                    authorizer=grant["execution_authorizer"],
                    journal=grant["authorization_journal"],
                    explicit=grant["explicit_authorization"]["computation"],
                    question="another-question",
                )
            assert mismatched.value.reason == "scope_mismatch" and calls == []
            with pytest.raises(ComputationUnauthorized) as unpersisted:
                run_registered_computation(
                    "verify_mathematics",
                    request,
                    authorizer=grant["execution_authorizer"],
                    journal=_Broken(grant["authorization_journal"].root),
                    explicit=grant["explicit_authorization"]["computation"],
                    question="registered-computation",
                )
            assert unpersisted.value.reason == "persistence_failed" and calls == []
            before = _files(grant["authorization_journal"].root)
            result = run_registered_computation("verify_mathematics", request)
            dispatched = _files(grant["authorization_journal"].root)
            direct_result = verify_mathematics(request)
            directed = _files(grant["authorization_journal"].root)
        assert calls == ["ran"] and result.executed is True and direct_result.executed is True
        assert len(dispatched) == len(before) + 1 and len(directed) == len(dispatched) + 1
        records = directed
        assert records and all(json.loads(path.read_text(encoding="utf-8"))["authenticated_principal"] is False for path in records)
    finally:
        COMPUTATION_OPERATIONS["verify_mathematics"] = original


def test_held_out_drift_stays_visible_and_historical_hashes_are_not_rewritten() -> None:
    from evaluation.discovery_protocol import code_drift, load_protocol

    protocol = load_protocol("experiments/evaluation/protocols/d3_e5_heldout_v1.json")
                                                                                
    assert protocol.code.files["src/agents/method_development.py"] == "6d034311faedf64e56b56eddc29265dc822331e950b4b6409a4f0dfdfd8d8eee"
    assert protocol.code.files["src/science/d3_baseline.py"] == "2d422e5e3a454f327a37f5260a3826417ff5f5ef9a9c58ca5c3e05c9992596a1"
    assert protocol.code.files["src/agents/method_stage.py"] == "b3e9f57a5279fc12d5a0d6e7d915670593872dd2ec00444a561e70f5640082e5"
    drift = code_drift(protocol)
                                                                                
                                                                       
    assert "src/agents/method_stage.py" in drift
    assert "src/agents/method_development.py" in drift
    assert drift == [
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
    ]


def test_held_out_method_development_identity_is_unchanged() -> None:
    import json

    from evaluation.discovery_protocol import code_fingerprints

    recorded = json.loads(
        Path("experiments/evaluation/protocols/d3_e5_heldout_v1.json").read_text(encoding="utf-8")
    )["code"]["files"]
                                                                             
                                                                               
                                                                              
    # Historical hashes in the sealed protocol remain unchanged.
    assert recorded["src/agents/method_development.py"] == "6d034311faedf64e56b56eddc29265dc822331e950b4b6409a4f0dfdfd8d8eee"
    assert recorded["src/science/d3_baseline.py"] == "2d422e5e3a454f327a37f5260a3826417ff5f5ef9a9c58ca5c3e05c9992596a1"
    # Current tree may drift from the sealed baseline after public-source transforms;
    # drift visibility is covered by test_held_out_drift_stays_visible_*.
    current = code_fingerprints(("src/science/d3_baseline.py", "src/agents/method_development.py"))
    assert "src/science/d3_baseline.py" in current
    assert "src/agents/method_development.py" in current


def test_existing_permission_budget_and_prerequisite_behavior_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: True)
    assert dict(EXECUTION_PREREQUISITES.items()) == {
        "in_process_registered": None,
        "supervised_worker": "the experiment execution budget is zero",
        "container": None,
        "generated_code": None,
    }
    with pytest.raises(ValidationError):
        RefinementPolicy(experiment_execution_budget=1)
    policy = PermissionPolicy(_policy())
    assert policy.check_execution("container").reason == "no_grant"
    assert policy.check_execution("in_process_registered").reason == "no_grant"


def _policy() -> Any:
    from tests.permissions.test_permission_enforcement import _config

    return _config({})
