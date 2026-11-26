"""Held-out protocol identity checks for isolation acceptance. Does not rewrite fingerprints."""

from __future__ import annotations

import inspect
import json
import tempfile
from pathlib import Path

import pytest

from evaluation.discovery_protocol import (
    CODE_FILES,
    EvaluationProtocol,
    ProtocolError,
    assess_readiness,
    code_fingerprints,
    preregister,
)


PROTOCOL_PATH = Path("experiments/evaluation/protocols/d3_e5_heldout_v1.json")
RECORDED_METHOD_STAGE = "b3e9f57a5279fc12d5a0d6e7d915670593872dd2ec00444a561e70f5640082e5"
BASELINE_RESULT_FP = "26bf9a34948aa97791c5212b7e7bb817e83d2cd7f9ba0caa5ed12f7231af21a0"
# Public-tree transforms intentionally drift these sealed paths; historical
# hashes in the protocol JSON must remain unchanged.
KNOWN_PUBLIC_TRANSFORM_DRIFT = frozenset(
    {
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
    }
)


def _protocol() -> EvaluationProtocol:
    return EvaluationProtocol.model_validate(json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))


def test_draft_protocol_status_and_unresolved_owner_decisions() -> None:
    proto = _protocol()
    assert proto.status == "draft"
    assert proto.protocol_version == "1.1.0"
    assert proto.held_out is None
    unresolved = proto.unresolved()
                                                                                                 
    assert "threshold:T-selection" not in unresolved
    assert "threshold:T-optimum" not in unresolved
    assert [t.status for t in proto.thresholds if t.threshold_id == "T-selection"] == ["descriptive"]
    assert [t.status for t in proto.thresholds if t.threshold_id == "T-optimum"] == ["descriptive"]
    assert "decision:D-size" in unresolved
    assert "decision:D-cases" in unresolved
    assert "decision:D-generator" not in unresolved                       
    assert "decision:D-people" in unresolved
    assert proto.development.baseline_result_fingerprint == BASELINE_RESULT_FP


def test_code_file_fingerprints_match_except_known_method_stage_drift() -> None:
    proto = _protocol()
    current = code_fingerprints()
    assert set(CODE_FILES) == set(proto.code.files)
    # Sealed historical hashes remain present and unchanged in the protocol.
    assert proto.code.files["src/agents/method_stage.py"] == RECORDED_METHOD_STAGE
    mismatches = {
        path
        for path, expected in proto.code.files.items()
        if current[path] != expected
    }
    assert mismatches == set(KNOWN_PUBLIC_TRANSFORM_DRIFT)
    # Files outside the known public-transform drift set must still match.
    for path, expected in proto.code.files.items():
        if path in KNOWN_PUBLIC_TRANSFORM_DRIFT:
            continue
        assert current[path] == expected


def test_preregister_and_readiness_refuse_while_draft_and_drifted() -> None:
    proto = _protocol()
    ready = assess_readiness(proto)
    assert ready.status == "not_ready"
    blockers = ready.blockers["not_ready"]
    assert any("draft" in item for item in blockers)
    assert any("method_stage.py" in item for item in blockers)
    assert any("no preregistration" in item for item in blockers)
    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(ProtocolError) as caught:
            preregister(proto, directory, created_at="2026-10-31T00:00:00Z")
        message = str(caught.value)
        assert "not complete" in message or "unresolved" in message
        assert "method_stage.py" in message


def test_no_preregistration_record_exists() -> None:
    folder = Path("experiments/evaluation")
    assert not list(folder.rglob("*.prereg.json"))


def test_develop_methods_and_reproduce_have_no_authorization_call() -> None:
    from agents import method_development

    develop_src = inspect.getsource(method_development.develop_methods)
    reproduce_src = inspect.getsource(method_development.reproduce)
    for text in (develop_src, reproduce_src):
        assert "authorize" not in text
        assert "Authorization" not in text
        assert "require_registered" not in text


def test_develop_methods_and_reproduce_signatures_omit_authorization() -> None:
    """Characterize the isolation acceptance gap: the engine API itself has no Policy A parameters."""
    from agents.method_development import develop_methods, reproduce

    for fn in (develop_methods, reproduce):
        names = set(inspect.signature(fn).parameters)
        assert "authorizer" not in names
        assert "journal" not in names
        assert "explicit" not in names
