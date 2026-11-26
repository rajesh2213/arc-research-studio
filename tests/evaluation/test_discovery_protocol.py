"""Preregistration contract, freeze and readiness gates). Fixtures come from ``protocol_fixtures`` and are SYNTHETIC: they test the tooling and are never evaluation evidence.
The real D3 protocol is a draft and must stay not ready."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import evaluation.discovery_protocol as discovery_protocol
import evaluation.locked_run as locked_run
from evaluation.discovery_protocol import (
    EvaluationProtocol,
    HeldOutIdentity,
    ProtocolError,
    assess_readiness,
    code_drift,
    fingerprint_protocol,
    load_protocol,
    preregister,
    verify_preregistration,
)
from protocol_fixtures import attestations, development_task, held_out, protocol, protocol_data, verifications
from science.d3_problem_set import FROZEN

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "experiments" / "evaluation" / "protocols" / "d3_e5_heldout_v1.json"


def _prereg(tmp_path: Path, item: EvaluationProtocol | None = None) -> dict[str, Any]:
    path = preregister(item or protocol(), tmp_path, created_at="2026-10-26T00:00:00Z", allow_synthetic=True)
    return json.loads(path.read_text(encoding="utf-8"))


                                                                                          


def test_the_fixture_is_valid_and_marked_synthetic() -> None:
    item = protocol()
    assert item.synthetic is True and item.status == "complete" and item.unresolved() == []
    assert EvaluationProtocol.model_validate({**protocol_data(), "synthetic": False}).synthetic is False


def _without(key: str) -> dict[str, Any]:
    data = protocol_data()
    del data[key]
    return data


def _edit(path: list[Any], value: Any) -> dict[str, Any]:
    data = protocol_data()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_without("objective"), "objective"),
        (_without("case_rules"), "case_rules"),
        (_edit(["thresholds", 1, "value"], None), "has no finite value"),
        (_edit(["thresholds", 1, "status"], "unresolved"), "names who decides it"),
        (_edit(["thresholds", 1, "comparator"], "<="), "points the wrong way"),
        (_edit(["thresholds", 1, "value"], 1.5), "from 0 to 1"),
        (_edit(["thresholds", 0, "value"], 0.5), "non-negative whole number"),
        (_edit(["thresholds", 0, "value"], -1), "non-negative whole number"),
        (_edit(["hypotheses", 0, "threshold_id"], "T2"), "threshold on another metric"),
        (_edit(["hypotheses", 0, "metric_id"], "missing"), "unknown metric"),
        (_edit(["case_rules"], protocol_data()["case_rules"][:5]), "exactly once"),
        (_edit(["comparison", "tie_breaks"], ["worst_case_comparisons"]), "cannot also be a tie-break"),
        (_edit(["generation", "random_seeds"], [7]), "lists no seeds"),
        (_edit(["generation", "method_budget", "max_candidates"], 51), "deployment's limits"),
        (_edit(["execution", "network"], True), "network"),
        (_edit(["execution", "model_calls"], True), "model_calls"),
        (_edit(["execution", "code_execution"], True), "code_execution"),
        (_edit(["execution", "experiment_execution_budget"], 1), "experiment_execution_budget"),
        (_edit(["execution", "permitted_operations"], ["shell"]), "permitted_operations"),
        (_edit(["scope", "families"], ["graph_colouring"]), "outside the capability"),
        (_edit(["scope", "sizes"], [7]), "sizes must be"),
        (_edit(["development", "fingerprint"], "f" * 64), "not a frozen development set"),
        (_edit(["held_out", "dataset_id"], "d3-development"), "cannot be named as a held-out set"),
        (_edit(["held_out", "fingerprint"], FROZEN["1.0.0"]["fingerprint"]), "cannot be named as a held-out set"),
        (_edit(["reference_policy", "unverified_citations"], "scored"), "unverified_citations"),
        (_edit(["change_record", 0, "version"], "0.9.0"), "last change record"),
        (_edit(["held_out_requirements", "required_attestations"], ["authorship"]), "omit attestations"),
    ],
)
def test_invalid_contradictory_or_unsafe_protocols_are_rejected(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EvaluationProtocol.model_validate(data)


def test_unresolved_human_decisions_keep_a_protocol_from_being_complete() -> None:
    unresolved = {"threshold_id": "T2", "metric_id": "selection_rate", "comparator": ">=", "value": None, "status": "unresolved", "decision_owner": "project owner", "rationale": "needs a person"}
    thresholds = [protocol_data()["thresholds"][0], unresolved]
    with pytest.raises(ValidationError, match="cannot be complete"):
        protocol(thresholds=thresholds)
    draft = protocol(thresholds=thresholds, status="draft", decisions=[{"decision_id": "D1", "question": "How many problems?", "owner": "owner", "status": "unresolved"}])
    assert draft.unresolved() == ["threshold:T2", "decision:D1"]
    with pytest.raises(ValidationError, match="records its resolution"):
        protocol(decisions=[{"decision_id": "D1", "question": "q", "owner": "o", "status": "decided"}])


def test_the_real_d3_protocol_is_a_draft_with_unresolved_human_decisions() -> None:
    draft = load_protocol(DRAFT)
    assert draft.synthetic is False and draft.status == "draft" and draft.held_out is None
                                                                                              
    assert not any(item.startswith("threshold:") for item in draft.unresolved())
    assert any(item.startswith("decision:") for item in draft.unresolved())
    assert [item.status for item in draft.thresholds if item.metric_id == "evaluator_contradictions"] == ["set"]
    assert [item.status for item in draft.thresholds if item.metric_id == "generated_selection_rate"] == ["descriptive"]
    assert draft.development.fingerprint == FROZEN["1.0.0"]["fingerprint"]
    assert draft.reference_policy.ground_truth == ["verified_external_reference"] and draft.reference_policy.unverified_citations == "reported_only"
    assert set(draft.reference_policy.verification_required_for) == {"development_published_values", "held_out_scored_references"}
    with pytest.raises(ProtocolError, match="not complete"):
        preregister(draft, ROOT / "experiments" / "evaluation" / "preregistrations", created_at="never")


                                                                                            


def test_formatting_and_key_order_keep_the_fingerprint_and_substance_changes_it(tmp_path: Path) -> None:
    data = protocol_data()
    base = fingerprint_protocol(EvaluationProtocol.model_validate(data))
    reordered = json.loads(json.dumps(data, indent=4, sort_keys=True))
    explicit = copy.deepcopy(data)
    explicit["held_out_requirements"] = dict(reversed(list(explicit["held_out_requirements"].items())))
    assert fingerprint_protocol(EvaluationProtocol.model_validate(reordered)) == base
    assert fingerprint_protocol(EvaluationProtocol.model_validate(explicit)) == base
    target = tmp_path / "protocol.json"
    target.write_text(json.dumps(data), encoding="utf-8")
    assert fingerprint_protocol(load_protocol(target)) == base
    changes = [
        ["thresholds", 1, "value"],
        ["generation", "method_budget", "max_revisions"],
        ["generation", "strategies"],
        ["case_rules", 0, "treatment"],
        ["comparison", "resolution"],
        ["held_out", "fingerprint"],
    ]
    values = [0.6, 3, ["greedy_balanced"], "excluded_from_denominator_with_reason", 1e-6, "a" * 64]
    for path, value in zip(changes, values):
        assert fingerprint_protocol(EvaluationProtocol.model_validate(_edit(path, value))) != base, path


def test_code_identity_changes_are_detected_and_block_preregistration(tmp_path: Path) -> None:
    files = dict(protocol().code.files)
    assert code_drift(protocol()) == []
    files["src/science/comparison_generator.py"] = "0" * 64
    stale = protocol(code={**protocol_data()["code"], "files": files})
    assert code_drift(stale) == ["src/science/comparison_generator.py"]
    with pytest.raises(ProtocolError, match="evaluated code differs"):
        preregister(stale, tmp_path, created_at="t", allow_synthetic=True)


                                                                                              


def test_preregistration_is_written_once_and_verifies(tmp_path: Path) -> None:
    with pytest.raises(ProtocolError, match="synthetic test protocol"):
        preregister(protocol(), tmp_path, created_at="t")
    record = _prereg(tmp_path)
    path = next(tmp_path.glob("*.prereg.json"))
    before = path.read_bytes()
    assert record["protocol_fingerprint"] == fingerprint_protocol(protocol()) and record["synthetic"] is True
    assert verify_preregistration(record, protocol()) == []
    assert any("does not show" in text or "Who authored" in text for text in record["integrity"]["attested_not_enforced"] + [discovery_protocol.__doc__])
    with pytest.raises(ProtocolError, match="never overwritten"):
        preregister(protocol(), tmp_path, created_at="later", allow_synthetic=True)
    assert path.read_bytes() == before


def test_edited_records_and_changed_protocols_are_detected(tmp_path: Path) -> None:
    record = _prereg(tmp_path)
    edited = copy.deepcopy(record)
    edited["protocol"]["thresholds"][1]["value"] = 0.1
    assert "edited after it was written" in verify_preregistration(edited)[0]
    changed = protocol(thresholds=[protocol_data()["thresholds"][0], {**protocol_data()["thresholds"][1], "value": 0.4}])
    assert any("amend it as a new version" in text for text in verify_preregistration(record, changed))


def test_amendments_need_a_new_version_that_names_what_it_supersedes(tmp_path: Path) -> None:
    first = _prereg(tmp_path)
    log = protocol_data()["change_record"]
    unnamed = protocol(protocol_version="1.0.1", change_record=[*log, {"version": "1.0.1", "date": "2026-10-27", "change": "raise threshold", "reason": "r"}])
    with pytest.raises(ProtocolError, match="must name the preregistration it supersedes"):
        preregister(unnamed, tmp_path, created_at="t", allow_synthetic=True)
    named = protocol(
        protocol_version="1.0.1",
        change_record=[*log, {"version": "1.0.1", "date": "2026-10-27", "change": "raise threshold", "reason": "r", "supersedes": first["protocol_fingerprint"]}],
    )
    assert preregister(named, tmp_path, created_at="t", allow_synthetic=True).name == "test-fixture-protocol_v1.0.1.prereg.json"


                                                                                              


def test_readiness_moves_through_every_gate_only_with_evidence(tmp_path: Path) -> None:
    item = protocol()
    assert assess_readiness(item, allow_synthetic=True).status == "not_ready"
    record = _prereg(tmp_path)
    assert assess_readiness(item, preregistration=record, allow_synthetic=True).status == "awaiting_independent_set"
    step = assess_readiness(item, preregistration=record, held_out=held_out(), allow_synthetic=True)
    assert step.status == "awaiting_reference_verification"
    step = assess_readiness(item, preregistration=record, held_out=held_out(), reference_verifications=verifications(), allow_synthetic=True)
    assert step.status == "awaiting_independent_review"
    assert any("no qualifying authorship" in text for text in step.blockers["awaiting_independent_review"])
    ready = assess_readiness(
        item, preregistration=record, held_out=held_out(), reference_verifications=verifications(),
        attestations=attestations(record["record_fingerprint"]), allow_synthetic=True,
    )
    assert ready.status == "ready_for_authorized_evaluation" and ready.synthetic is True
    assert all(not items for items in ready.blockers.values())


def test_synthetic_evidence_never_advances_a_real_assessment(tmp_path: Path) -> None:
    record = _prereg(tmp_path)
    result = assess_readiness(protocol(), preregistration=record, held_out=held_out(), reference_verifications=verifications(), attestations=attestations(record["record_fingerprint"]))
    assert result.status == "not_ready" and "synthetic test evidence" in result.blockers["not_ready"][0]


def test_development_data_cannot_pose_as_a_held_out_set(tmp_path: Path) -> None:
    record = _prereg(tmp_path)
    leaked = held_out(tasks=[development_task(), *held_out().tasks[1:]])
    result = assess_readiness(protocol(), preregistration=record, held_out=leaked, allow_synthetic=True)
    assert result.status == "awaiting_independent_set" and "identical to development tasks" in result.blockers["awaiting_independent_set"][0]
    with pytest.raises(ValidationError, match="cannot be named as a held-out set"):
        HeldOutIdentity(dataset_id="d3-development", dataset_version="1.0.0", fingerprint="a" * 64)
    with pytest.raises(ValidationError):
        held_out(kind="development")
    other = held_out(fingerprint="b" * 64)
    assert "differs from the identity named" in assess_readiness(protocol(), preregistration=record, held_out=other, allow_synthetic=True).blockers["awaiting_independent_set"][0]
    outside = held_out(tasks=[{"family": "sort", "size": 6}], references=[])
    narrow = protocol(scope={**protocol_data()["scope"], "sizes": [2, 3, 4, 5]})
    assert any("outside the preregistered scope" in text for text in assess_readiness(narrow, held_out=outside, allow_synthetic=True).blockers["awaiting_independent_set"])


def test_references_need_independent_verification_of_the_recorded_value(tmp_path: Path) -> None:
    record = _prereg(tmp_path)
    base = {"preregistration": record, "held_out": held_out(), "allow_synthetic": True}
    by_assistant = [verifications()[0].model_copy(update={"verified_by": "coding assistant"})]
    wrong_value = [verifications()[0].model_copy(update={"value": 6})]
    for evidence in (None, by_assistant, wrong_value):
        assert assess_readiness(protocol(), reference_verifications=evidence, **base).status == "awaiting_reference_verification"
    assert assess_readiness(protocol(), reference_verifications=verifications(), **base).status == "awaiting_independent_review"


def test_development_values_count_as_verified_only_for_the_recorded_value(tmp_path: Path) -> None:
    from science.d3_problem_set import load_problem_set

    required = {**protocol_data()["reference_policy"], "verification_required_for": ["development_published_values", "held_out_scored_references"]}
    item = protocol(reference_policy=required)
    record = _prereg(tmp_path, item)
    published = [ref for problem in load_problem_set().problems for ref in problem.references if ref.origin == "published"]
    template = verifications()[0]
    checked = [template.model_copy(update={"reference_id": ref.reference_id, "value": ref.value}) for ref in published]
    base = {"preregistration": record, "held_out": held_out(), "allow_synthetic": True}
    assert assess_readiness(item, reference_verifications=[*verifications(), *checked], **base).status == "awaiting_independent_review"
    checked[0] = checked[0].model_copy(update={"value": checked[0].value + 1})
    blocked = assess_readiness(item, reference_verifications=[*verifications(), *checked], **base)
    assert blocked.blockers["awaiting_reference_verification"] == ["1 development published values are not verified against their sources"]


def test_incomplete_or_non_independent_review_evidence_blocks(tmp_path: Path) -> None:
    record = _prereg(tmp_path)
    base = {"preregistration": record, "held_out": held_out(), "reference_verifications": verifications(), "allow_synthetic": True}
    self_verified = attestations(record["record_fingerprint"], verifier="Fixture Author")
    assert "verified only by its own author" in " ".join(assess_readiness(protocol(), attestations=self_verified, **base).blockers["awaiting_independent_review"])
    by_assistant = attestations(record["record_fingerprint"], verifier="Coding Assistant")
    assert "excluded from attesting" in " ".join(assess_readiness(protocol(), attestations=by_assistant, **base).blockers["awaiting_independent_review"])
    wrong_subject = [item.model_copy(update={"subject_fingerprint": "c" * 64}) for item in attestations(record["record_fingerprint"])]
    assert "refers to other content" in " ".join(assess_readiness(protocol(), attestations=wrong_subject, **base).blockers["awaiting_independent_review"])
    without_authorization = attestations(record["record_fingerprint"])[:3]
    assert assess_readiness(protocol(), attestations=without_authorization, **base).blockers["awaiting_independent_review"] == ["no qualifying evaluation_authorization attestation"]


def test_the_current_d3_state_is_not_ready_and_names_every_blocker() -> None:
    result = assess_readiness(load_protocol(DRAFT))
    assert result.status == "not_ready" and result.synthetic is False
                                                                                 
    assert any(text.startswith("unresolved decision:") for text in result.blockers["not_ready"])
    assert "no preregistration record" in result.blockers["not_ready"]
    assert result.blockers["awaiting_independent_set"] == ["no held-out set has been provided"]
    assert "25 development published values are not verified against their sources" in result.blockers["awaiting_reference_verification"]
    assert {"no qualifying authorship attestation", "no qualifying independent_verification attestation"} <= set(result.blockers["awaiting_independent_review"])


                                                                                                


def test_the_tooling_has_no_database_network_model_or_execution_path() -> None:
    for module in (discovery_protocol, locked_run):
        source = inspect.getsource(module)
        for banned in ("sqlalchemy", "alembic", "psycopg", "persistence", "requests", "urllib", "socket", "subprocess", "langchain", "openai", "eval(", "exec(", "develop_methods", "run_problem"):
            assert banned not in source, (module.__name__, banned)
