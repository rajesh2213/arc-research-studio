"""Fleet graph projection — truthful edges only."""

from __future__ import annotations

from programs.fleet_graph import build_fleet_graph


def test_fleet_graph_assigns_seats_without_fabricating_communication() -> None:
    graph = build_fleet_graph(
        program_id="prog-abc12345",
        plan={
            "plan_id": "aplan-abc12345",
            "coordination_pattern": "independent_exploration",
            "spawned": [
                {
                    "seat_id": "seat-researcher1",
                    "task_id": "task-research01",
                    "attempt_id": "att-attempt0001",
                    "title": "Literature",
                }
            ],
            "seat_intents": [],
        },
        session={
            "architect_seat_id": "seat-architect1",
            "mandate": "Coordinate research",
            "title": "Research Architect",
            "armed": True,
        },
        seats=[
            {
                "seat_id": "seat-architect1",
                "role": "architect",
                "title": "Research Architect",
                "status": "active",
            },
            {
                "seat_id": "seat-researcher1",
                "role": "researcher",
                "title": "Literature",
                "mandate": "Survey sources",
                "status": "active",
            },
        ],
        events=[
            {
                "sequence": 1,
                "event_type": "task_assigned",
                "seat_id": "seat-researcher1",
                "task_id": "task-research01",
                "payload": {},
            },
            {
                "sequence": 2,
                "event_type": "attempt_prepared",
                "seat_id": "seat-researcher1",
                "task_id": "task-research01",
                "attempt_id": "att-attempt0001",
                "payload": {"status": "queued"},
            },
        ],
        attempts_by_id={
            "att-attempt0001": {
                "attempt_id": "att-attempt0001",
                "seat_id": "seat-researcher1",
                "task_id": "task-research01",
                "status": "queued",
                "metadata": {"runtime_provider": "openai", "model": "gpt-4o-mini"},
            }
        },
    )
    kinds = {edge["kind"] for edge in graph["edges"]}
    assert "architect_assigns_seat" in kinds
    assert "seat_assigned_task" in kinds
    assert "agent_communication" not in kinds
    assert graph["architect"]["seat_id"] == "seat-architect1"
    attempt_nodes = [n for n in graph["nodes"] if n["kind"] == "attempt"]
    assert len(attempt_nodes) == 1
    assert attempt_nodes[0]["runtime_provider"] == "openai"


def test_communication_edge_requires_real_event() -> None:
    graph = build_fleet_graph(
        program_id="prog-abc12345",
        plan={"plan_id": "aplan-abc12345", "spawned": [], "seat_intents": []},
        session={"architect_seat_id": "seat-architect1"},
        seats=[
            {"seat_id": "seat-architect1", "role": "architect"},
            {"seat_id": "seat-a", "role": "researcher"},
            {"seat_id": "seat-b", "role": "analyst"},
        ],
        events=[
            {
                "sequence": 9,
                "event_type": "agent_message_sent",
                "seat_id": "seat-a",
                "payload": {"from_seat_id": "seat-a", "to_seat_id": "seat-b"},
            }
        ],
        attempts_by_id={},
    )
    comm = [e for e in graph["edges"] if e["kind"] == "agent_communication"]
    assert len(comm) == 1
    assert comm[0]["from"] == "seat-a"
    assert comm[0]["to"] == "seat-b"
