"""Phase 0 invent-and-run contracts: vocabulary and refusal, no execution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS, validate_universal_engine_flags
from contracts.lab_plan import LabPlanError, validate_lab_plan
from contracts.live_frame import make_heartbeat_frame, make_live_frame
from contracts.sandbox_job import (
    SANDBOX_JOB_STATUSES,
    SandboxJobError,
    SandboxJobSpec,
    validate_invented_artifact,
    validate_sandbox_job_spec,
    validate_sandbox_job_status,
)
from runtime.execution_grant import (
    ExecutionGrantError,
    assert_invented_sandbox_admitted,
    create_execution_grant,
    load_execution_grant,
    save_execution_grant,
)

_FINGERPRINT = "ab" * 32


def _catalog_step() -> dict[str, object]:
    return {
        "step_id": "step-physics",
        "kind": "registered_op",
        "domain": "physics",
        "operation": "simulate_constant_acceleration",
        "inputs": {"operation": "simulate_constant_acceleration"},
    }


def _plan(steps: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "plan_id": "plan-baseline",
        "hypothesis": "catalog stays the default path",
        "steps": steps,
    }


def _artifact() -> dict[str, object]:
    return {
        "artifact_id": "art-baseline",
        "language": "python",
        "entrypoint": "main.py",
        "files_fingerprint": _FINGERPRINT,
    }


def _invented_grant_kwargs() -> dict[str, object]:
    return {
        "run_id": "run-invent0001",
        "approved_by": "operator.local",
        "domains": ["physics"],
        "execution_classes": ["in_process_registered", "generated_code"],
        "allow_invented_code": True,
        "require_step_approval_for_generated": True,
        "max_wall_s": 60,
        "max_cpus": 1,
        "max_memory_mb": 512,
        "max_egress": "none",
        "max_spend_usd": 1.0,
    }


def test_catalog_steps_keep_invent_defaults() -> None:
    plan = validate_lab_plan(_plan([_catalog_step()]))
    step = plan.steps[0]
    assert step.source == "catalog"
    assert step.risk_tier == "catalog"
    assert step.code_ref is None
    assert step.protocol_ref is None
    assert step.job_hint is None


def test_unknown_kind_still_refuses() -> None:
    step = _catalog_step()
    step["kind"] = "arbitrary_code"
    with pytest.raises(LabPlanError):
        validate_lab_plan(_plan([step]))


def test_invented_step_metadata_validates_without_exec() -> None:
    step = {
        "step_id": "step-invent",
        "kind": "l3_program",
        "domain": "physics",
        "inputs": {"program_hash": "abc123", "source_ref": "art-baseline"},
        "source": "llm_invented",
        "risk_tier": "generated_sandbox",
        "code_ref": "art-baseline",
        "protocol_ref": "protocol-1",
        "job_hint": "sandbox-only",
    }
    plan = validate_lab_plan(_plan([step]))
    assert plan.steps[0].source == "llm_invented"
    assert plan.steps[0].risk_tier == "generated_sandbox"
    assert plan.discovery_claim is False


def test_inconsistent_invent_metadata_refuses() -> None:
    mismatched = _catalog_step()
    mismatched["source"] = "llm_invented"
    mismatched["risk_tier"] = "catalog"
    mismatched["code_ref"] = "art-baseline"
    with pytest.raises(LabPlanError):
        validate_lab_plan(_plan([mismatched]))

    sandbox_on_catalog = _catalog_step()
    sandbox_on_catalog["risk_tier"] = "generated_sandbox"
    with pytest.raises(LabPlanError):
        validate_lab_plan(_plan([sandbox_on_catalog]))

    traversal = {
        "step_id": "step-invent",
        "kind": "l3_program",
        "domain": "physics",
        "inputs": {"program_hash": "abc"},
        "source": "llm_invented",
        "risk_tier": "generated_sandbox",
        "code_ref": "../secret.py",
    }
    with pytest.raises(LabPlanError):
        validate_lab_plan(_plan([traversal]))


def test_invented_artifact_and_job_contracts() -> None:
    artifact = validate_invented_artifact(_artifact())
    assert artifact.language == "python"
    assert artifact.entrypoint == "main.py"
    assert artifact.files_fingerprint == _FINGERPRINT

    spec = validate_sandbox_job_spec(
        {
            "job_id": "job-baseline",
            "run_id": "run-invent0001",
            "step_id": "step-invent",
            "artifact": artifact.record(),
            "max_wall_s": 60,
            "max_cpus": 1,
            "max_memory_mb": 512,
            "max_egress": "none",
            "max_spend_usd": 1,
        }
    )
    assert isinstance(spec, SandboxJobSpec)
    assert spec.artifact.files_fingerprint == _FINGERPRINT
    assert "exec" not in spec.record()

    with pytest.raises(SandboxJobError):
        validate_invented_artifact({**_artifact(), "entrypoint": "../main.py"})
    with pytest.raises(SandboxJobError):
        validate_sandbox_job_spec(
            {
                "job_id": "job-baseline",
                "run_id": "run-invent0001",
                "step_id": "step-invent",
                "artifact": _artifact(),
                "max_wall_s": 60,
                "max_cpus": 1,
                "max_memory_mb": 512,
                "max_egress": "none",
                "max_spend_usd": 1,
                "exec": "print(1)",
            }
        )


def test_sandbox_job_status_vocabulary() -> None:
    assert SANDBOX_JOB_STATUSES == {"queued", "running", "succeeded", "failed", "killed"}
    for status in SANDBOX_JOB_STATUSES:
        record = validate_sandbox_job_status({"job_id": "job-baseline", "status": status, "progress_pct": 10})
        assert record.status == status
    with pytest.raises(SandboxJobError):
        validate_sandbox_job_status({"job_id": "job-baseline", "status": "executing"})


def test_heartbeat_frame_is_partial_progress() -> None:
    frame = make_heartbeat_frame(
        session_id="sess-baseline",
        step_id="step-invent",
        domain="physics",
        job_id="job-baseline",
        honesty_badge="l3_generated",
        progress_pct=40,
    )
    body = frame.record()
    assert body["partial"] is True
    assert body["event"] == "job_heartbeat"
    assert body["job_id"] == "job-baseline"
    assert body["progress_pct"] == 40.0

    ordinary = make_live_frame(
        session_id="sess-baseline",
        step_id="step-1",
        domain="physics",
        view_kind="status",
        honesty_badge="process",
        partial=True,
    )
    assert ordinary.job_id is None
    assert ordinary.event == "step_progress"

    with pytest.raises(ValidationError):
        make_live_frame(
            session_id="sess-baseline",
            step_id="step-invent",
            domain="physics",
            view_kind="status",
            honesty_badge="l3_generated",
            event="job_heartbeat",
            partial=True,
        )


def test_invent_flag_defaults_off() -> None:
    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.invent_and_run_enabled is False
    legacy = DEFAULT_UNIVERSAL_ENGINE_FLAGS.record()
    legacy.pop("invent_and_run_enabled")
    assert validate_universal_engine_flags(legacy).invent_and_run_enabled is False


def test_catalog_grant_defaults_and_refuses_invented_path() -> None:
    grant = create_execution_grant(
        run_id="run-catalog01",
        approved_by="operator.local",
        domains=["physics"],
    )
    assert grant.allow_invented_code is False
    assert grant.require_step_approval_for_generated is True
    assert grant.max_wall_s is None
    assert grant.max_cpus is None
    assert grant.max_memory_mb is None
    assert grant.max_egress is None
    with pytest.raises(ExecutionGrantError, match="allow_invented_code"):
        assert_invented_sandbox_admitted(grant, invent_and_run_enabled=True)
    with pytest.raises(ExecutionGrantError, match="invent_and_run_enabled"):
        assert_invented_sandbox_admitted(grant, invent_and_run_enabled=False)


def test_invented_grant_refuses_without_caps_or_flag(tmp_path: Path) -> None:
    with pytest.raises(ExecutionGrantError, match="blast-radius"):
        create_execution_grant(
            run_id="run-invent0002",
            approved_by="operator.local",
            domains=["physics"],
            execution_classes=["in_process_registered", "generated_code"],
            allow_invented_code=True,
        )
    with pytest.raises(ExecutionGrantError, match="host exec"):
        create_execution_grant(
            run_id="run-invent0003",
            approved_by="operator.local",
            domains=["physics"],
            allow_invented_code=True,
            max_wall_s=60,
            max_cpus=1,
            max_memory_mb=512,
            max_egress="none",
            max_spend_usd=1,
        )
    with pytest.raises(ExecutionGrantError, match="require_step_approval"):
        create_execution_grant(
            **{**_invented_grant_kwargs(), "require_step_approval_for_generated": False}
        )
    with pytest.raises(ExecutionGrantError, match="out of range"):
        create_execution_grant(**{**_invented_grant_kwargs(), "max_wall_s": 0})
    with pytest.raises(ExecutionGrantError, match="max_egress"):
        create_execution_grant(**{**_invented_grant_kwargs(), "max_egress": "open"})

    grant = create_execution_grant(**_invented_grant_kwargs())
    with pytest.raises(ExecutionGrantError, match="invent_and_run_enabled"):
        assert_invented_sandbox_admitted(
            grant,
            invent_and_run_enabled=DEFAULT_UNIVERSAL_ENGINE_FLAGS.invent_and_run_enabled,
        )
    assert_invented_sandbox_admitted(grant, invent_and_run_enabled=True)

    path = save_execution_grant(tmp_path, grant)
    loaded = load_execution_grant(tmp_path, "run-invent0001")
    assert loaded is not None
    assert loaded.as_dict() == grant.as_dict()
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["allow_invented_code"] is True
    assert_invented_sandbox_admitted(loaded, invent_and_run_enabled=True)


def test_legacy_grant_json_loads_catalog_defaults(tmp_path: Path) -> None:
    directory = tmp_path / ".arc" / "execution_grants"
    directory.mkdir(parents=True)
    body = {
        "schema_version": 1,
        "run_id": "run-legacy0001",
        "approved_by": "operator.local",
        "domains": ["physics"],
        "experiment_budget": 1,
        "execution_classes": ["in_process_registered"],
        "created_at": "2026-11-16T00:00:00+00:00",
        "expires_at": None,
        "max_spend_usd": None,
    }
    (directory / "run-legacy0001.json").write_text(json.dumps(body), encoding="utf-8")
    loaded = load_execution_grant(tmp_path, "run-legacy0001")
    assert loaded is not None
    assert loaded.is_active()
    assert loaded.allow_invented_code is False
    assert loaded.require_step_approval_for_generated is True
    assert loaded.max_wall_s is None
    with pytest.raises(ExecutionGrantError):
        assert_invented_sandbox_admitted(loaded, invent_and_run_enabled=True)
