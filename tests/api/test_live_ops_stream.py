""" — SSE public_event delivery + live-ops fields."""

from __future__ import annotations

from api.stream import public_event


def test_public_event_defaults_to_replay_and_exposes_ops() -> None:
    item = {
        "event_id": "event-" + ("a" * 32),
        "sequence": 0,
        "event_type": "search",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00Z",
        "payload": {
            "schema": "arc.event.v1",
            "kind": "search",
            "outcome": "completed",
            "stage": "gather",
            "operation": "search_papers",
            "metadata": {
                "query": "LoRA adapters",
                "hit_count": 3,
                "subquestion": "Compare LoRA and QLoRA",
                "tool": "search_papers",
            },
            "artifacts": [],
            "stop_reason": None,
        },
    }
    body = public_event(item)
    assert body["delivery"] == "replay"
    assert body["ops"]["query"] == "LoRA adapters"
    assert body["ops"]["hit_count"] == 3
    assert body["ops"]["subquestion"] == "Compare LoRA and QLoRA"


def test_public_event_marks_live_delivery_and_tokens() -> None:
    item = {
        "event_id": "event-" + ("b" * 32),
        "sequence": 1,
        "event_type": "token_burn",
        "status": "recorded",
        "created_at": "2026-01-01T00:00:01Z",
        "payload": {
            "schema": "arc.event.v1",
            "kind": "token_burn",
            "outcome": "recorded",
            "stage": None,
            "operation": "research_plan",
            "metadata": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
            "artifacts": [],
            "stop_reason": None,
        },
    }
    body = public_event(item, delivery="live")
    assert body["delivery"] == "live"
    assert body["tokens"] == {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}


def test_experiment_queue_never_implies_execution() -> None:
    item = {
        "event_id": "event-" + ("c" * 32),
        "sequence": 2,
        "event_type": "experiment_queue",
        "status": "blocked",
        "created_at": "2026-01-01T00:00:02Z",
        "payload": {
            "schema": "arc.event.v1",
            "kind": "experiment_queue",
            "outcome": "blocked",
            "stage": "experiments",
            "operation": None,
            "metadata": {"execution_implied": False, "blocker": "experiment_budget_zero", "spec_count": 1},
            "artifacts": [],
            "stop_reason": None,
        },
    }
    body = public_event(item, delivery="replay")
    assert body["ops"]["execution_implied"] is False
    assert body["ops"]["blocker"] == "experiment_budget_zero"
