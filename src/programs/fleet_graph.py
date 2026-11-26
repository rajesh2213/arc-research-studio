"""Fleet graph projection from ProgramEventStore + durable fleet records.

Truthful nodes/edges only. Communication edges require real peer events.
"""

from __future__ import annotations

from typing import Any, Mapping

from programs.events import ProgramEventStore

_COMM_EVENT_TYPES = frozenset(
    {
        "agent_message_sent",
        "agent_message_delivered",
    }
)

_ASSIGN_TASK = frozenset({"task_assigned"})
_ATTEMPT_EVENTS = frozenset(
    {
        "attempt_prepared",
        "attempt_linked",
        "execution_grant_issued",
        "execution_grant_consumed",
        "attempt_start_requested",
        "attempt_execution_started",
        "attempt_execution_completed",
        "attempt_execution_failed",
        "attempt_cancelled",
        "attempt_cancellation_requested",
        "attempt_status_changed",
        "concurrency_refused",
    }
)
_EVIDENCE_EVENTS = frozenset(
    {
        "evidence_created",
        "evidence_attached",
        "evidence_linked",
        "architect_synthesis_drafted",
        "synthesis_created",
        "synthesis_generated",
    }
)


def build_fleet_graph(
    *,
    program_id: str,
    plan: Mapping[str, Any],
    session: Mapping[str, Any] | None,
    seats: list[Mapping[str, Any]],
    events: list[Mapping[str, Any]],
    attempts_by_id: Mapping[str, Mapping[str, Any]],
    as_of_sequence: int | None = None,
) -> dict[str, Any]:
    """Project an interactive fleet graph from persisted state and events."""
    filtered = list(events)
    if as_of_sequence is not None:
        filtered = [
            event
            for event in filtered
            if int(event.get("sequence") or 0) <= int(as_of_sequence)
        ]
    max_seq = max((int(event.get("sequence") or 0) for event in filtered), default=0)

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    edge_keys: set[str] = set()

    def add_node(node_id: str, kind: str, **fields: Any) -> None:
        existing = nodes.get(node_id)
        if existing is None:
            nodes[node_id] = {"id": node_id, "kind": kind, **fields}
        else:
            existing.update({k: v for k, v in fields.items() if v is not None})

    def add_edge(
        kind: str,
        source: str,
        target: str,
        *,
        at_sequence: int | None = None,
        event_type: str | None = None,
    ) -> None:
        key = f"{kind}:{source}:{target}:{event_type or ''}"
        if key in edge_keys:
            return
        edge_keys.add(key)
        edges.append(
            {
                "kind": kind,
                "from": source,
                "to": target,
                "at_sequence": at_sequence,
                "event_type": event_type,
            }
        )

    architect_seat_id = None
    if isinstance(session, Mapping):
        architect_seat_id = session.get("architect_seat_id") or session.get("seat_id")
    if not isinstance(architect_seat_id, str):
        for seat in seats:
            if seat.get("role") == "architect":
                architect_seat_id = seat.get("seat_id")
                break
    if isinstance(architect_seat_id, str):
        add_node(
            architect_seat_id,
            "architect",
            role="architect",
            title=(session or {}).get("title") or "Research Architect",
            mandate=(session or {}).get("mandate"),
            status=(session or {}).get("status"),
        )

    seat_by_id = {
        str(seat.get("seat_id")): seat
        for seat in seats
        if isinstance(seat.get("seat_id"), str)
    }
    for seat_id, seat in seat_by_id.items():
        if seat.get("role") == "architect":
            continue
        add_node(
            seat_id,
            "seat",
            role=seat.get("role"),
            title=seat.get("title"),
            mandate=seat.get("mandate"),
            status=seat.get("status"),
        )
        if isinstance(architect_seat_id, str):
            add_edge("architect_assigns_seat", architect_seat_id, seat_id)

    plan_id = str(plan.get("plan_id") or "")
    for unit in plan.get("spawned") or []:
        if not isinstance(unit, Mapping):
            continue
        seat_id = unit.get("seat_id")
        task_id = unit.get("task_id")
        attempt_id = unit.get("attempt_id")
        if isinstance(seat_id, str) and isinstance(task_id, str):
            add_node(
                task_id,
                "task",
                title=unit.get("task_title") or unit.get("title"),
                seat_id=seat_id,
            )
            add_edge("seat_assigned_task", seat_id, task_id)
        if isinstance(attempt_id, str):
            attempt = attempts_by_id.get(attempt_id) or {}
            meta = attempt.get("metadata") if isinstance(attempt.get("metadata"), Mapping) else {}
            add_node(
                attempt_id,
                "attempt",
                status=attempt.get("status") or "unknown",
                seat_id=seat_id,
                task_id=task_id,
                run_id=attempt.get("run_id"),
                runtime_provider=meta.get("runtime_provider"),
                model=meta.get("model"),
            )
            if isinstance(task_id, str):
                add_edge("attempt_bound", task_id, attempt_id)

    for intent in plan.get("seat_intents") or []:
        if not isinstance(intent, Mapping):
            continue
        depends = intent.get("depends_on")
        if not isinstance(depends, list):
            continue
        for dep in depends:
            if isinstance(dep, str) and dep.startswith("seat:") and intent.get("seat_id"):
                add_edge(
                    "execution_depends_on",
                    dep.removeprefix("seat:"),
                    str(intent.get("seat_id")),
                )

    for event in filtered:
        et = str(event.get("event_type") or "")
        seq = int(event.get("sequence") or 0)
        seat_id = event.get("seat_id")
        task_id = event.get("task_id")
        attempt_id = event.get("attempt_id")
        payload = event.get("payload") if isinstance(event.get("payload"), Mapping) else {}

        if et in _COMM_EVENT_TYPES:
            source = payload.get("from_seat_id") or seat_id
            target = payload.get("to_seat_id")
            if isinstance(source, str) and isinstance(target, str):
                add_edge(
                    "agent_communication",
                    source,
                    target,
                    at_sequence=seq,
                    event_type=et,
                )

        if et in _ASSIGN_TASK and isinstance(seat_id, str) and isinstance(task_id, str):
            add_edge(
                "seat_assigned_task",
                seat_id,
                task_id,
                at_sequence=seq,
                event_type=et,
            )

        if et in _ATTEMPT_EVENTS and isinstance(attempt_id, str):
            add_node(
                attempt_id,
                "attempt",
                status=payload.get("status")
                or (attempts_by_id.get(attempt_id) or {}).get("status"),
            )
            if isinstance(task_id, str):
                add_edge(
                    "attempt_transition",
                    task_id,
                    attempt_id,
                    at_sequence=seq,
                    event_type=et,
                )

        if et in _EVIDENCE_EVENTS:
            evid = payload.get("evidence_id") or payload.get("synthesis_id")
            if isinstance(evid, str):
                add_node(evid, "evidence", event_type=et)
                source = attempt_id or seat_id or architect_seat_id
                if isinstance(source, str):
                    add_edge(
                        "produces_evidence",
                        source,
                        evid,
                        at_sequence=seq,
                        event_type=et,
                    )

    live = {
        "attempt_by_seat": {},
        "event_sequence": max_seq,
        "stale": False,
    }
    for attempt_id, attempt in attempts_by_id.items():
        seat_id = attempt.get("seat_id")
        if isinstance(seat_id, str):
            live["attempt_by_seat"][seat_id] = {
                "attempt_id": attempt_id,
                "status": attempt.get("status"),
                "run_id": attempt.get("run_id"),
            }

    return {
        "program_id": program_id,
        "plan_id": plan_id,
        "coordination_pattern": plan.get("coordination_pattern"),
        "architect": {
            "seat_id": architect_seat_id,
            "armed": bool((session or {}).get("armed"))
            if session is not None
            else plan.get("status") == "executed",
            "active_plan_id": plan_id,
            "mandate": (session or {}).get("mandate") if session else None,
        },
        "nodes": list(nodes.values()),
        "edges": edges,
        "live": live,
        "as_of_sequence": as_of_sequence if as_of_sequence is not None else max_seq,
        "event_count": len(filtered),
    }


def list_events_for_graph(
    events: ProgramEventStore, program_id: str, *, limit: int = 500
) -> list[dict[str, Any]]:
    """Fetch a bounded event window for graph projection."""
    batch = events.list_events(program_id, cursor=None, limit=min(max(limit, 1), 500))
    rows = list(batch.get("events") or [])
    while batch.get("has_more") and len(rows) < limit:
        batch = events.list_events(
            program_id,
            cursor=batch.get("next_cursor"),
            limit=min(200, limit - len(rows)),
        )
        more = list(batch.get("events") or [])
        if not more:
            break
        rows.extend(more)
    return rows
