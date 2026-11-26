"""M8 — cross-workstream synthesis, evidence reuse, hypothesis assessment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.json_io import atomic_write_json
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.synthesis import (
    CrossWorkstreamSynthesisOutput,
    SynthesisStore,
)
from programs.workstreams import WorkstreamStore, deterministic_workstream_id
from providers import ScriptedFailure, ScriptedModelProvider


def _stack(tmp_path: Path, *, provider: Any = None) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="M8",
        objective="Cross-workstream synthesis",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    workstreams = WorkstreamStore(
        programs, architect=architect, attempts=attempts
    )
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    synthesis = SynthesisStore(
        programs,
        workstreams=workstreams,
        hypotheses=hypotheses,
        experiments=experiments,
        evidence=evidence,
        shared_evidence=shared,
        claims=claims,
        provider=provider,
    )
    return {
        "programs": programs,
        "program_id": program_id,
        "claims": claims,
        "evidence": evidence,
        "attempts": attempts,
        "seats": seats,
        "architect": architect,
        "workstreams": workstreams,
        "hypotheses": hypotheses,
        "shared": shared,
        "experiments": experiments,
        "synthesis": synthesis,
        "root": root,
    }


def _hyp(ctx: dict, statement: str = "Noise is adversarial") -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement=statement,
        rationale=f"Why {statement}",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _seed_ws(ctx: dict, *, suffix: str, hyp_ids: list[str] | None = None) -> str:
    program_id = ctx["program_id"]
    plan_id = "aplan-" + (suffix[:1] * 16)
    ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref=f"grp-{suffix}")
    now = "2026-11-24T00:00:00Z"
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws_id,
        "program_id": program_id,
        "portfolio_id": None,
        "portfolio_version": None,
        "hypothesis_ids": list(hyp_ids or []),
        "strategy_role": "independent",
        "plan_id": plan_id,
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [],
        "status": "armed",
        "strategy_proposal_id": None,
        "strategy_group_ref": f"grp-{suffix}",
        "plan_intent_refs": [],
        "binding_generation": 1,
        "arm_operation_id": "arm-test",
        "status_reason": "test_fixture",
        "created_at": now,
        "updated_at": now,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / program_id
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    return ws_id


def _evidence(ctx: dict, text: str = "observation") -> dict[str, Any]:
    return ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key=f"ev-{text}",
        content_ref={"storage": "inline", "inline_text": text},
    )


def _attach_ws(ctx: dict, evidence_id: str, workstream_id: str, *, key: str) -> dict:
    return ctx["shared"].attach_to_workstream(
        ctx["program_id"],
        evidence_id=evidence_id,
        workstream_id=workstream_id,
        idempotency_key=key,
    )


def _attach_hver(
    ctx: dict, evidence_id: str, hyp: dict, *, key: str
) -> dict:
    return ctx["shared"].attach_to_hypothesis_version(
        ctx["program_id"],
        evidence_id=evidence_id,
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=hyp["head_version_id"],
        idempotency_key=key,
    )


def _complete_design(**extra: Any) -> dict[str, Any]:
    body = {
        "independent_variables": ["noise_rate"],
        "dependent_variables": ["recall@10"],
        "procedure": "Vary noise; measure recall.",
        "measurement_methods": ["holdout eval"],
        "success_criteria": ["recall improves >= 2pp"],
        "failure_criteria": ["recall flat"],
    }
    body.update(extra)
    return body


                                                                                


def test_create_requires_two_workstreams(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ws1 = _seed_ws(ctx, suffix="a")
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].create_synthesis(
            ctx["program_id"],
            title="Too few",
            research_objective="Compare",
            workstream_ids=[ws1],
        )
    assert exc.value.code == "insufficient_workstream_count"


def test_reject_duplicate_and_cross_program_workstream(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ws1 = _seed_ws(ctx, suffix="a")
    with pytest.raises(ProgramError) as dup:
        ctx["synthesis"].create_synthesis(
            ctx["program_id"],
            title="Dup",
            research_objective="Compare",
            workstream_ids=[ws1, ws1],
        )
    assert dup.value.code == "duplicate_workstream_selection"

    other = ctx["programs"].create_program(title="O", objective="O")
    foreign_ws = deterministic_workstream_id(
        plan_id="aplan-" + ("z" * 16), group_ref="foreign"
    )
    path = (
        ctx["programs"].root
        / "workstreams"
        / other["program_id"]
        / "workstreams"
        / f"{foreign_ws}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        path,
        {
            "kind": "research_workstream",
            "schema_version": 1,
            "workstream_id": foreign_ws,
            "program_id": other["program_id"],
            "hypothesis_ids": [],
            "strategy_role": "independent",
            "plan_id": "aplan-" + ("z" * 16),
            "seat_ids": [],
            "task_ids": [],
            "execution_refs": [],
            "status": "armed",
            "binding_generation": 1,
            "created_at": "2026-11-24T00:00:00Z",
            "updated_at": "2026-11-24T00:00:00Z",
        },
    )
    with pytest.raises(ProgramError) as cross:
        ctx["synthesis"].create_synthesis(
            ctx["program_id"],
            title="Cross",
            research_objective="Compare",
            workstream_ids=[ws1, foreign_ws],
        )
    assert cross.value.code in {
        "unknown_workstream",
        "program_ownership_mismatch",
        "invalid_workstream",
    }


def test_generate_deterministic_and_verified_false(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "shared-obs")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="att-a")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="att-b")
    _attach_hver(ctx, evid["evidence_id"], hyp, key="att-h")

    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Noise compare",
        research_objective="Compare two workstreams on noise",
        workstream_ids=[ws1, ws2],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-1",
        use_llm=False,
    )
    assert out["verified"] is False
    version = out["version"]
    assert version["verified"] is False
    assert version["designation"] == "unverified_synthesis_draft"
    assert version["canonical_evidence_count"] == 1
    # Three attachments / two WS do not increase canonical count
    assert version["input_manifest"]["attachment_count"] >= 2
    assert any(
        a.get("independence") == "reused_evidence" for a in version["agreements"]
    )
    for assessment in version["hypothesis_assessments"]:
        assert assessment["verified"] is False
        assert assessment["hypothesis_version_id"] == hyp["head_version_id"]


def test_reuse_not_independent_confirmation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    ws3 = _seed_ws(ctx, suffix="c", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "one-item")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="a1")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="a2")
    _attach_ws(ctx, evid["evidence_id"], ws3, key="a3")

    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Triple cite",
        research_objective="Reuse check",
        workstream_ids=[ws1, ws2, ws3],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-reuse",
        use_llm=False,
    )
    assert out["version"]["canonical_evidence_count"] == 1
    reuse = out["version"]["reuse_classifications"]
    evid_rows = [r for r in reuse if r.get("evidence_id") == evid["evidence_id"]]
    assert evid_rows
    assert evid_rows[0]["classification"] == "reused_evidence"
    assert evid_rows[0]["attachment_references"] == 3


def test_exel_and_eatt_remain_distinct(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "both-links")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="eatt-1")

    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="E",
        research_question="Q?",
        workstream_ids=[ws2],
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    ctx["experiments"].link_evidence(
        ctx["program_id"],
        exp["experiment_id"],
        evidence_id=evid["evidence_id"],
        role="design_reference",
        design_version_id=design["design"]["design_version_id"],
    )

    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Kinds",
        research_objective="Distinguish link kinds",
        workstream_ids=[ws1, ws2],
        experiment_ids=[exp["experiment_id"]],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-kinds",
        use_llm=False,
    )
    manifest = out["version"]["input_manifest"]
    assert any(a.get("relationship_kind") == "eatt" for a in manifest["attachments"])
    assert any(
        a.get("relationship_kind") == "exel"
        for a in manifest["experiment_evidence_links"]
    )
    assert manifest["canonical_evidence_count"] == 1


def test_hypothesis_assessment_pins_version(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    old = hyp["head_version_id"]
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "pin")
    _attach_hver(ctx, evid["evidence_id"], hyp, key="pin-h")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="pin-a")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="pin-b")

    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Pin",
        research_objective="Pin versions",
        workstream_ids=[ws1, ws2],
        hypothesis_version_ids=[old],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-pin",
        use_llm=False,
    )
    revised = ctx["hypotheses"].add_revision(
        hyp["hypothesis_id"],
        statement="Noise is structured",
        rationale="Updated",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )
    new_vid = revised["hypothesis"]["head_version_id"]
    assert new_vid != old
                                     
    version = ctx["synthesis"].get_version(
        ctx["program_id"],
        syn["synthesis_id"],
        out["version"]["version_id"],
    )
    assert version["hypothesis_assessments"][0]["hypothesis_version_id"] == old
    assert version["verified"] is False


def test_llm_invalid_citation_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "real")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="r1")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="r2")

    provider = ScriptedModelProvider(
        [
            CrossWorkstreamSynthesisOutput(
                objective_summary="Bad cites",
                agreements=[
                    {
                        "finding": "Agree",
                        "workstream_ids": [ws1, ws2],
                        "evidence_ids": ["evid-doesnotexist0001"],
                        "evidence_reuse": "reused",
                        "independence": "reused_evidence",
                    }
                ],
                verified=False,
            )
        ]
    )
    ctx["synthesis"].provider = provider
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="LLM bad",
        research_objective="Reject bad cites",
        workstream_ids=[ws1, ws2],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].generate(
            ctx["program_id"],
            syn["synthesis_id"],
            idempotency_key="gen-bad",
            use_llm=True,
        )
    assert exc.value.code == "invalid_evidence_citation"


def test_llm_reused_evidence_cannot_claim_replication(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "reuse-rep")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="rr1")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="rr2")

    provider = ScriptedModelProvider(
        [
            CrossWorkstreamSynthesisOutput(
                objective_summary="Overclaim",
                agreements=[
                    {
                        "finding": "Agree",
                        "workstream_ids": [ws1, ws2],
                        "evidence_ids": [evid["evidence_id"]],
                        "evidence_reuse": "distinct",
                        "independence": "replication_candidate",
                    }
                ],
                verified=False,
            )
        ]
    )
    ctx["synthesis"].provider = provider
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Overclaim",
        research_objective="Reject overclaim",
        workstream_ids=[ws1, ws2],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].generate(
            ctx["program_id"],
            syn["synthesis_id"],
            idempotency_key="gen-over",
            use_llm=True,
        )
    assert exc.value.code == "invalid_replication_classification"


def test_idempotent_generate_and_no_duplicate_events(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Idem",
        research_objective="Retry",
        workstream_ids=[ws1, ws2],
    )
    a = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="same-gen",
        use_llm=False,
    )
    b = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="same-gen",
        use_llm=False,
    )
    assert a["version"]["version_id"] == b["version"]["version_id"]
    assert b["recovered"] is True
    events = ProgramEventStore(ctx["programs"]).list_events(ctx["program_id"])
    generated = [
        e for e in events["events"] if e.get("event_type") == "synthesis_generated"
    ]
    assert len(generated) == 1


def test_idempotency_conflict_on_different_input(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    ws3 = _seed_ws(ctx, suffix="c", hyp_ids=[hyp["hypothesis_id"]])
    syn1 = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="A",
        research_objective="A",
        workstream_ids=[ws1, ws2],
    )
    syn2 = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="B",
        research_objective="B",
        workstream_ids=[ws1, ws3],
    )
    ctx["synthesis"].generate(
        ctx["program_id"],
        syn1["synthesis_id"],
        idempotency_key="shared-key",
        use_llm=False,
    )
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].generate(
            ctx["program_id"],
            syn2["synthesis_id"],
            idempotency_key="shared-key",
            use_llm=False,
        )
    assert exc.value.code == "idempotency_conflict"


def test_stale_scope_detected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = _evidence(ctx, "before")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="s1")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="s2")

                                                                     
    def _mutate_then_respond(schema, value):  # noqa: ANN001
        extra = _evidence(ctx, "during")
        _attach_ws(ctx, extra["evidence_id"], ws1, key="s3")
        return CrossWorkstreamSynthesisOutput(
            objective_summary="Stale",
            agreements=[],
            verified=False,
        )

    provider = ScriptedModelProvider([_mutate_then_respond])
    ctx["synthesis"].provider = provider
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Stale",
        research_objective="Detect stale",
        workstream_ids=[ws1, ws2],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].generate(
            ctx["program_id"],
            syn["synthesis_id"],
            idempotency_key="gen-stale",
            use_llm=True,
        )
    assert exc.value.code == "stale_synthesis_scope"


def test_provider_failure_does_not_publish(tmp_path: Path) -> None:
    provider = ScriptedModelProvider(
        [ScriptedFailure(code="timeout", message="down")]
    )
    ctx = _stack(tmp_path, provider=provider)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Fail",
        research_objective="No fabricate",
        workstream_ids=[ws1, ws2],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].generate(
            ctx["program_id"],
            syn["synthesis_id"],
            idempotency_key="gen-fail",
            use_llm=True,
        )
    assert exc.value.code == "provider_unavailable"
    got = ctx["synthesis"].get_synthesis(ctx["program_id"], syn["synthesis_id"])
    assert got["current_version_id"] is None


def test_f4_claim_state_unchanged(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    claim = ctx["claims"].propose_claim(
        ctx["program_id"],
        statement="Noise hurts recall",
        idempotency_key="m8-claim-1",
    )
    before = claim["status"]
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="F4",
        research_objective="Do not verify",
        workstream_ids=[ws1, ws2],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-f4",
        use_llm=False,
    )
    assert out["verified"] is False
    after = ctx["claims"].get_claim(claim["claim_id"])
    assert after["status"] == before
    assert after["status"] != "Verified"


def test_versions_immutable_after_new_generation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Hist",
        research_objective="History",
        workstream_ids=[ws1, ws2],
    )
    v1 = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-v1",
        use_llm=False,
    )
    evid = _evidence(ctx, "later")
    _attach_ws(ctx, evid["evidence_id"], ws1, key="later-a")
    _attach_ws(ctx, evid["evidence_id"], ws2, key="later-b")
    v2 = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-v2",
        use_llm=False,
    )
    assert v1["version"]["version_id"] != v2["version"]["version_id"]
    old = ctx["synthesis"].get_version(
        ctx["program_id"],
        syn["synthesis_id"],
        v1["version"]["version_id"],
    )
    assert old["input_fingerprint"] == v1["version"]["input_fingerprint"]
    assert old["canonical_evidence_count"] == 0


def test_corrupt_missing_version_detected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Corrupt",
        research_objective="Pointer",
        workstream_ids=[ws1, ws2],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-corrupt",
        use_llm=False,
    )
    path = ctx["synthesis"]._synthesis_path(ctx["program_id"], syn["synthesis_id"])
    body = json.loads(path.read_text(encoding="utf-8"))
    body["current_version_id"] = "synv-" + ("f" * 16)
    atomic_write_json(path, body)
    with pytest.raises(ProgramError) as exc:
        ctx["synthesis"].get_synthesis(ctx["program_id"], syn["synthesis_id"])
    assert exc.value.code == "corrupt_synthesis"
                                          
    assert ctx["synthesis"]._version_path(
        ctx["program_id"], out["version"]["version_id"]
    ).is_file()


def test_execution_limitations_in_manifest(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Exec",
        research_question="Q?",
        workstream_ids=[ws1],
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
                                                              
    sess_id = "sess-m8lab00000001"
    sess_path = ctx["root"] / ".arc" / "lab_sessions" / f"{sess_id}.json"
    sess_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(sess_path, {"session_id": sess_id, "status": "closed"})
    ctx["experiments"].link_execution(
        ctx["program_id"],
        exp["experiment_id"],
        design_version_id=design["design"]["design_version_id"],
        execution_kind="lab_session",
        execution_id=sess_id,
    )
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="Lab limit",
        research_objective="Reference only",
        workstream_ids=[ws1, ws2],
        experiment_ids=[exp["experiment_id"]],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="gen-lab",
        use_llm=False,
    )
    outcomes = out["version"]["input_manifest"]["execution_outcomes"]
    assert outcomes
    assert outcomes[0]["outcome_status"] == "reference_only"
    assert outcomes[0]["scientifically_successful"] is None
