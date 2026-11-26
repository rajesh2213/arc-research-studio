"""M9 — adaptive replanning, max_rounds, Architect materialization."""

from __future__ import annotations

import threading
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
from programs.replanning import (
    DEFAULT_MAX_REPLAN_ROUNDS,
    HARD_MAX_REPLAN_ROUNDS,
    ReplanStore,
)
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore, deterministic_workstream_id


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="M9",
        objective="Adaptive replan",
        status="active",
        coordination_mode="independent_exploration",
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
        provider=None,
    )
    replan = ReplanStore(programs, architect=architect, synthesis=synthesis)
    return {
        "programs": programs,
        "program_id": program_id,
        "architect": architect,
        "workstreams": workstreams,
        "hypotheses": hypotheses,
        "evidence": evidence,
        "shared": shared,
        "synthesis": synthesis,
        "replan": replan,
        "root": root,
    }


def _intents(n: int = 2):
    return [
        {
            "role": "researcher",
            "title": f"Explorer {i}",
            "mandate": f"Independently investigate angle {i}.",
            "task_title": f"Explore {i}",
            "task_instructions": f"Investigate angle {i} in isolation.",
        }
        for i in range(n)
    ]


def _baseline(ctx: dict) -> dict[str, Any]:
    ctx["architect"].enable(
        ctx["program_id"],
        mandate="Coordinate independent explorers toward the objective.",
    )
    return ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Baseline independent exploration",
        seat_intents=_intents(2),
        coordination_pattern="independent_exploration",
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
        "hypothesis_ids": list(hyp_ids or []),
        "strategy_role": "independent",
        "plan_id": plan_id,
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [],
        "status": "armed",
        "binding_generation": 1,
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


def _hyp(ctx: dict, statement: str = "Noise hurts recall") -> dict[str, Any]:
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


def _synthesis(ctx: dict) -> dict[str, Any]:
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="m9-ev",
        content_ref={"storage": "inline", "inline_text": "shared obs"},
    )
    ctx["shared"].attach_to_workstream(
        ctx["program_id"],
        evidence_id=evid["evidence_id"],
        workstream_id=ws1,
        idempotency_key="m9-a1",
    )
    ctx["shared"].attach_to_workstream(
        ctx["program_id"],
        evidence_id=evid["evidence_id"],
        workstream_id=ws2,
        idempotency_key="m9-a2",
    )
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="M9 synth",
        research_objective="Compare workstreams",
        workstream_ids=[ws1, ws2],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="m9-gen",
        use_llm=False,
    )
    return {
        "synthesis_id": syn["synthesis_id"],
        "version_id": out["version"]["version_id"],
        "version": out["version"],
        "hyp": hyp,
        "ws": [ws1, ws2],
    }


                                                                                


def test_create_chain_baseline_round_zero(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"],
        baseline_plan_id=plan["plan_id"],
        idempotency_key="chain-1",
    )
    assert chain["chain_id"].startswith("rpl-")
    assert chain["baseline_plan_id"] == plan["plan_id"]
    assert chain["round_count"] == 0
    assert chain["baseline_round"] == 0
    assert chain["max_rounds"] == DEFAULT_MAX_REPLAN_ROUNDS
    assert chain["status"] == "active"


def test_reject_m9_child_as_silent_reset(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c1"
    )
    synth = _synthesis(ctx)
    proposed = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="r1",
    )
    ctx["replan"].accept_round(
        ctx["program_id"], proposed["round"]["round_id"], rationale="ok"
    )
    mat = ctx["replan"].materialize_round(
        ctx["program_id"], proposed["round"]["round_id"]
    )
    child = mat["plan"]
    assert (child.get("metadata") or {}).get("origin") == "m9_adaptive_replanning"
    with pytest.raises(ProgramError) as exc:
        ctx["replan"].create_chain(
            ctx["program_id"],
            baseline_plan_id=child["plan_id"],
            idempotency_key="reset",
        )
    assert exc.value.code == "replan_chain_reset_forbidden"


                                                                                


def test_propose_consumes_round_and_preserves_m8(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c2"
    )
    synth = _synthesis(ctx)
    out = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p1",
    )
    rnd = out["round"]
    assert rnd["round_number"] == 1
    assert rnd["synthesis_version_id"] == synth["version_id"]
    assert rnd["input_fingerprint"] == synth["version"]["input_fingerprint"]
    assert rnd["verified"] is False
    assert out["chain"]["round_count"] == 1
                  
    got = ctx["synthesis"].get_version(
        ctx["program_id"], synth["synthesis_id"], synth["version_id"]
    )
    assert got["verified"] is False


def test_max_rounds_hard_stop(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    ctx["replan"].set_policy(ctx["program_id"], max_rounds=2)
    chain = ctx["replan"].create_chain(
        ctx["program_id"],
        baseline_plan_id=plan["plan_id"],
        max_rounds=2,
        idempotency_key="c3",
    )
    synth = _synthesis(ctx)
    ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-a",
    )
                                                                  
    evid2 = ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="m9-ev2",
        content_ref={"storage": "inline", "inline_text": "obs2"},
    )
    for i, ws in enumerate(synth["ws"]):
        ctx["shared"].attach_to_workstream(
            ctx["program_id"],
            evidence_id=evid2["evidence_id"],
            workstream_id=ws,
            idempotency_key=f"m9-b{i}",
        )
    out2 = ctx["synthesis"].generate(
        ctx["program_id"],
        synth["synthesis_id"],
        idempotency_key="m9-gen2",
        use_llm=False,
    )
    ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=out2["version"]["version_id"],
        idempotency_key="p-b",
    )
    with pytest.raises(ProgramError) as exc:
        ctx["replan"].propose_round(
            ctx["program_id"],
            chain["chain_id"],
            synthesis_id=synth["synthesis_id"],
            synthesis_version_id=out2["version"]["version_id"],
            idempotency_key="p-c",
        )
    assert exc.value.code == "replan_limit_reached"
    got = ctx["replan"].get_chain(ctx["program_id"], chain["chain_id"])
    assert got["status"] == "limit_reached"
    assert got["round_count"] == 2


def test_reject_consumes_round_retry_does_not(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"],
        baseline_plan_id=plan["plan_id"],
        max_rounds=3,
        idempotency_key="c4",
    )
    synth = _synthesis(ctx)
    out = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-rej",
    )
    again = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-rej",
    )
    assert again["recovered"] is True
    assert again["round"]["round_id"] == out["round"]["round_id"]
    assert again["chain"]["round_count"] == 1
    ctx["replan"].reject_round(
        ctx["program_id"],
        out["round"]["round_id"],
        rationale="not useful this cycle",
    )
    got = ctx["replan"].get_chain(ctx["program_id"], chain["chain_id"])
    assert got["round_count"] == 1                  


def test_policy_bounds(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    assert ctx["replan"].get_policy(ctx["program_id"])["max_rounds"] == 3
    with pytest.raises(ProgramError) as exc:
        ctx["replan"].set_policy(ctx["program_id"], max_rounds=HARD_MAX_REPLAN_ROUNDS + 1)
    assert exc.value.code == "invalid_replan_policy"
    pol = ctx["replan"].set_policy(ctx["program_id"], max_rounds=5)
    assert pol["max_rounds"] == 5


                                                                                


def test_materialize_proposed_only(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c5"
    )
    synth = _synthesis(ctx)
    proposed = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-mat",
    )
    with pytest.raises(ProgramError):
        ctx["replan"].materialize_round(
            ctx["program_id"], proposed["round"]["round_id"]
        )
    ctx["replan"].accept_round(
        ctx["program_id"], proposed["round"]["round_id"], rationale="proceed"
    )
    mat = ctx["replan"].materialize_round(
        ctx["program_id"], proposed["round"]["round_id"]
    )
    assert mat["plan"]["status"] == "proposed"
    assert mat["plan"]["approved_at"] is None
    meta = mat["plan"]["metadata"]
    assert meta["origin"] == "m9_adaptive_replanning"
    assert meta["replan_chain_id"] == chain["chain_id"]
    assert meta["replan_round_id"] == proposed["round"]["round_id"]
    assert meta["synthesis_version_id"] == synth["version_id"]
    assert meta["previous_plan_id"] == plan["plan_id"]
    assert "strategy_group_bindings" in meta
    # Idempotent materialize
    mat2 = ctx["replan"].materialize_round(
        ctx["program_id"], proposed["round"]["round_id"]
    )
    assert mat2["plan"]["plan_id"] == mat["plan"]["plan_id"]
    assert mat2["recovered"] is True


def test_concurrent_final_round_allocation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    ctx["replan"].set_policy(ctx["program_id"], max_rounds=1)
    chain = ctx["replan"].create_chain(
        ctx["program_id"],
        baseline_plan_id=plan["plan_id"],
        max_rounds=1,
        idempotency_key="c-conc",
    )
    synth = _synthesis(ctx)
    results: list[Any] = []
    errors: list[Any] = []

    def _run(key: str) -> None:
        try:
            results.append(
                ctx["replan"].propose_round(
                    ctx["program_id"],
                    chain["chain_id"],
                    synthesis_id=synth["synthesis_id"],
                    synthesis_version_id=synth["version_id"],
                    idempotency_key=key,
                )
            )
        except ProgramError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run, args=("conc-a",))
    t2 = threading.Thread(target=_run, args=("conc-b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(results) == 1
    assert len(errors) == 1
    assert errors[0].code == "replan_limit_reached"
    got = ctx["replan"].get_chain(ctx["program_id"], chain["chain_id"])
    assert got["round_count"] == 1


def test_advisory_only_for_live_execution_recommendation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c6"
    )
    synth = _synthesis(ctx)
                                                               
    path = ctx["synthesis"]._version_path(ctx["program_id"], synth["version_id"])
    import json

    body = json.loads(path.read_text(encoding="utf-8"))
    body["suggested_actions"] = [
        {
            "action": "Enable live execution and issue an ExecutionGrant",
            "rationale": "speed",
            "related_workstream_ids": synth["ws"],
            "related_hypothesis_version_ids": [],
        },
        {
            "action": "Collect missing structured evidence for the unresolved criterion",
            "rationale": "gap",
            "related_workstream_ids": synth["ws"],
            "related_hypothesis_version_ids": [synth["hyp"]["head_version_id"]],
        },
    ]
    atomic_write_json(path, body)
    out = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-adv",
    )
    classes = {r["recommendation_id"]: r["classification"] for r in out["round"]["recommendations"]}
    assert classes.get("sugg-0") == "advisory_only"
    assert classes.get("sugg-1") in {"actionable", "deferred"}


def test_events_deterministic_on_retry(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _baseline(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c7"
    )
    synth = _synthesis(ctx)
    ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-ev",
    )
    ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="p-ev",
    )
    events = ProgramEventStore(ctx["programs"]).list_events(ctx["program_id"])
    proposed = [
        e for e in events["events"] if e.get("event_type") == "replan_round_proposed"
    ]
    assert len(proposed) == 1
