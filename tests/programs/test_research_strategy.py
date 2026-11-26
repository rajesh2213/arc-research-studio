"""M4 — research strategy selection tests (scripted providers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.hypotheses import HypothesisStore
from programs.reconciliation import ReconciliationService
from programs.research_strategy import ResearchStrategyPlanner
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from providers import ScriptedModelProvider


def _stack(tmp_path: Path, *, budgets: dict | None = None):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    program = programs.create_program(
        title="P",
        objective="Investigate retrieval under noise with competing mechanisms",
        coordination_mode="independent_exploration",
        status="active",
        budgets=budgets
        or {"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    hyp = HypothesisStore(programs)
    return programs, hyp, architect, seats, attempts, program["program_id"]


def _fields(statement: str) -> dict[str, Any]:
    return {
        "statement": statement,
        "rationale": f"Why {statement}",
        "assumptions": ["Labels mostly stable"],
        "success_criteria": ["Recall@10 improves"],
        "failure_criteria": ["Recall@10 flat"],
        "expected_information_gain_band": "medium",
        "information_gain_rationale": "Discriminates approaches",
        "uncertainty_notes": "Noise model unknown",
    }


def _seed(hyp: HypothesisStore, program_id: str, *statements: str) -> list[dict]:
    return [hyp.create_hypothesis(program_id, **_fields(s)) for s in statements]


def _reconcile(hyp: HypothesisStore, program_id: str, key: str = "rec-1") -> dict:
    service = ReconciliationService(hyp, provider=None)
    return service.analyze_portfolio(
        program_id, idempotency_key=key, include_semantic=False
    )


def _single(**overrides: Any) -> dict:
    body = {
        "strategy": "A",
        "decision": "single_agent_recommended",
        "rationale": "One investigator can answer this bounded question.",
        "groups": [],
        "seat_intents": [],
        "uncertainty": "Low",
        "information_gain_summary": "medium",
    }
    body.update(overrides)
    return body


def _collab(hyp_ids: list[str], **overrides: Any) -> dict:
    body = {
        "strategy": "B",
        "decision": "collaborative_team_proposed",
        "rationale": "Specialists should collaborate on one coupled problem.",
        "coordination_pattern": "specialist_collaboration",
        "groups": [
            {
                "purpose": "Coupled investigation",
                "hypothesis_ids": hyp_ids,
                "responsibilities": ["literature", "analysis"],
                "required_roles": ["researcher", "analyst"],
                "independence": "shared_context",
                "rationale": "Shared mechanism",
            }
        ],
        "seat_intents": [
            {
                "role": "researcher",
                "title": "Literature",
                "mandate": "Survey related work.",
                "task_title": "Lit review",
                "task_instructions": "Collect sources.",
            },
            {
                "role": "analyst",
                "title": "Analyst",
                "mandate": "Analyse evidence.",
                "task_title": "Analyse",
                "task_instructions": "Compare findings.",
            },
        ],
        "uncertainty": "Medium",
    }
    body.update(overrides)
    return body


def _independent(hyp_ids: list[str], **overrides: Any) -> dict:
    intents = []
    groups = []
    for i, hid in enumerate(hyp_ids[:3]):
        groups.append(
            {
                "purpose": f"Direction {i}",
                "hypothesis_ids": [hid],
                "responsibilities": ["investigate"],
                "required_roles": ["researcher"],
                "independence": "independent",
                "rationale": "Distinct proposition",
            }
        )
        intents.append(
            {
                "role": "researcher",
                "title": f"Explorer {i}",
                "mandate": f"Investigate hypothesis {hid}.",
                "task_title": f"Explore {i}",
                "task_instructions": "Gather evidence.",
            }
        )
    body = {
        "strategy": "C",
        "decision": "independent_workstreams_proposed",
        "rationale": "Distinct directions warrant independent exploration.",
        "coordination_pattern": "independent_exploration",
        "groups": groups,
        "seat_intents": intents,
        "uncertainty": "Medium",
    }
    body.update(overrides)
    return body


def test_strategy_a_no_architect_plan(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    _seed(hyp, program_id, "What is the boiling point of water at 1 atm?")
    _reconcile(hyp, program_id)
    provider = ScriptedModelProvider([_single()])
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-a")
    assert result["decision"] == "single_agent_recommended"
    assert result["strategy"] == "A"
    assert result["architect_plan"] is None
    assert architect.list_plans(program_id) == []


def _clear_pending(hyp: HypothesisStore, program_id: str, key: str) -> None:
    rec = _reconcile(hyp, program_id, key=key)
    service = ReconciliationService(hyp)
    for d in rec["decisions"]:
        if d["status"] == "pending":
            service.reject_decision(program_id, d["decision_id"], rejected_by="op")


def test_strategy_b_collaborative_plan(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(program_id, mandate="Coordinate research.", execution_mode="ASK")
    hyps = _seed(hyp, program_id, "Mechanism A", "Mechanism A refined")
    _clear_pending(hyp, program_id, "rec-b")
    provider = ScriptedModelProvider(
        [_collab([h["hypothesis_id"] for h in hyps])]
    )
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-b")
    assert result["decision"] == "collaborative_team_proposed"
    plan = result["architect_plan"]
    assert plan is not None
    assert plan["status"] == "proposed"
    assert plan["approved_at"] is None
    assert len(plan["seat_intents"]) == 2
    assert plan["metadata"]["origin"] == "m4_research_strategy"
    assert plan["metadata"]["strategy_proposal_id"] == result["strategy_proposal_id"]


def test_strategy_c_fewer_groups_than_hypotheses(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(program_id, mandate="Coordinate research.")
    hyps = _seed(
        hyp,
        program_id,
        "H1 distinct",
        "H2 distinct",
        "H3 distinct",
        "H4 distinct",
        "H5 distinct",
        "H6 distinct",
    )
    _clear_pending(hyp, program_id, "rec-c")
                                                                
    provider = ScriptedModelProvider(
        [
            _independent(
                [h["hypothesis_id"] for h in hyps],
                groups=[
                    {
                        "purpose": "Cluster 1",
                        "hypothesis_ids": [hyps[0]["hypothesis_id"], hyps[1]["hypothesis_id"]],
                        "responsibilities": ["investigate"],
                        "required_roles": ["researcher"],
                        "independence": "independent",
                        "rationale": "Related",
                    },
                    {
                        "purpose": "Cluster 2",
                        "hypothesis_ids": [hyps[2]["hypothesis_id"], hyps[3]["hypothesis_id"]],
                        "responsibilities": ["investigate"],
                        "required_roles": ["researcher"],
                        "independence": "independent",
                        "rationale": "Related",
                    },
                    {
                        "purpose": "Cluster 3",
                        "hypothesis_ids": [hyps[4]["hypothesis_id"], hyps[5]["hypothesis_id"]],
                        "responsibilities": ["investigate"],
                        "required_roles": ["analyst"],
                        "independence": "independent",
                        "rationale": "Related",
                    },
                ],
                seat_intents=[
                    {
                        "role": "researcher",
                        "title": "Explorer 1",
                        "mandate": "Investigate cluster 1.",
                        "task_title": "C1",
                        "task_instructions": "Work C1",
                    },
                    {
                        "role": "researcher",
                        "title": "Explorer 2",
                        "mandate": "Investigate cluster 2.",
                        "task_title": "C2",
                        "task_instructions": "Work C2",
                    },
                    {
                        "role": "analyst",
                        "title": "Explorer 3",
                        "mandate": "Investigate cluster 3.",
                        "task_title": "C3",
                        "task_instructions": "Work C3",
                    },
                ],
            )
        ]
    )
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-c")
    assert result["decision"] == "independent_workstreams_proposed"
    assert len(result["proposed_groups"]) == 3
    assert len(result["architect_plan"]["seat_intents"]) == 3
    assert len(result["hypothesis_ids"]) == 6


def test_reconciliation_incomplete_without_analysis(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    _seed(hyp, program_id, "Unreconciled")
    provider = ScriptedModelProvider([_single()])
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-inc")
    assert result["decision"] == "reconciliation_incomplete"
    assert result["architect_plan"] is None
    assert provider.remaining == 1                  


def test_pending_material_blocks_planning(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    fields = _fields("Same exact content for pending equivalent")
    hyp.create_hypothesis(program_id, **fields)
    hyp.create_hypothesis(program_id, **fields)
    _reconcile(hyp, program_id)                                   
    provider = ScriptedModelProvider([_single()])
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-pend")
    assert result["decision"] == "reconciliation_incomplete"
    assert "pending_material_reconciliation_decisions" in result["warnings"]


def test_single_agent_only_mode(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(
        program_id, mandate="Coordinate", execution_mode="SINGLE_AGENT_ONLY"
    )
    hyps = _seed(hyp, program_id, "A", "B")
                                                                                
    rec = _reconcile(hyp, program_id)
    for d in rec["decisions"]:
        ReconciliationService(hyp).reject_decision(
            program_id, d["decision_id"], rejected_by="op"
        )
    provider = ScriptedModelProvider(
        [_collab([h["hypothesis_id"] for h in hyps])]
    )
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-sao")
    assert result["decision"] == "single_agent_recommended"
    assert result["architect_plan"] is None
    assert architect.list_plans(program_id) == []


def test_idempotent_replay_and_plan_recovery(tmp_path: Path) -> None:
    programs, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(program_id, mandate="Coordinate")
    hyps = _seed(hyp, program_id, "A", "B")
    rec = _reconcile(hyp, program_id)
    for d in rec["decisions"]:
        ReconciliationService(hyp).reject_decision(
            program_id, d["decision_id"], rejected_by="op"
        )
    provider = ScriptedModelProvider(
        [_collab([h["hypothesis_id"] for h in hyps])]
    )
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
                                                                                         
    real_propose = architect.propose_plan
    state = {"n": 0}

    def boom(*args: Any, **kwargs: Any) -> Any:
        state["n"] += 1
        plan = real_propose(*args, **kwargs)
        raise OSError("injected after propose_plan")

    architect.propose_plan = boom  # type: ignore[method-assign]
    with pytest.raises(OSError):
        planner.plan_from_portfolio(program_id, idempotency_key="k-rec")
    architect.propose_plan = real_propose  # type: ignore[method-assign]

    assert len(architect.list_plans(program_id)) == 1
    provider2 = ScriptedModelProvider([{"strategy": "A", "decision": "single_agent_recommended", "rationale": "unused"}])
    planner2 = ResearchStrategyPlanner(hyp, ArchitectStore(
        programs, workspace="ws",
        seats=SeatStore(programs, workspace="ws"),
        attempts=AttemptStore(programs, workspace="ws"),
    ), provider=provider2)
                                    
    seats = SeatStore(programs, workspace="ws")
    attempts = AttemptStore(programs, workspace="ws")
    seats.bind_attempts(attempts)
    attempts.bind_seats(seats)
    architect2 = ArchitectStore(programs, workspace="ws", seats=seats, attempts=attempts)
    planner2 = ResearchStrategyPlanner(hyp, architect2, provider=provider2)
    result = planner2.plan_from_portfolio(program_id, idempotency_key="k-rec")
    assert result["recovered"] is True or result["idempotent_replay"] is True or result["architect_plan_id"]
    assert len(architect2.list_plans(program_id)) == 1
    assert provider2.remaining == 1                                     


def test_stale_portfolio_during_llm(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(program_id, mandate="Coordinate")
    hyps = _seed(hyp, program_id, "A", "B")
    rec = _reconcile(hyp, program_id)
    for d in rec["decisions"]:
        ReconciliationService(hyp).reject_decision(
            program_id, d["decision_id"], rejected_by="op"
        )

    def mutate_then_respond(schema: Any, value: Any) -> dict:
        hyp.create_hypothesis(program_id, **_fields("Late arrival changes portfolio"))
        return _collab([h["hypothesis_id"] for h in hyps])

    provider = ScriptedModelProvider([mutate_then_respond])
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    with pytest.raises(ProgramError) as exc:
        planner.plan_from_portfolio(program_id, idempotency_key="k-stale")
    assert exc.value.code == "stale_strategy_proposal"
    assert architect.list_plans(program_id) == []


def test_feasibility_reports_serial_concurrency(tmp_path: Path) -> None:
    _, hyp, architect, *_rest, program_id = _stack(tmp_path)
    architect.enable(program_id, mandate="Coordinate")
    hyps = _seed(hyp, program_id, "A", "B")
    rec = _reconcile(hyp, program_id)
    for d in rec["decisions"]:
        ReconciliationService(hyp).reject_decision(
            program_id, d["decision_id"], rejected_by="op"
        )
    provider = ScriptedModelProvider(
        [_collab([h["hypothesis_id"] for h in hyps])]
    )
    planner = ResearchStrategyPlanner(hyp, architect, provider=provider)
    result = planner.plan_from_portfolio(program_id, idempotency_key="k-conc")
    assert result["feasibility"]["workspace_max_concurrent_runs"] == 1
    assert result["feasibility"]["actual_concurrency"] == 1
    assert result["feasibility"]["planned_parallelism"] == 2
