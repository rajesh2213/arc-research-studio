"""Shared atomic JSON + Gate-3 outbox helpers for Claim/Evidence stores.

F4 v1 persistence protocol (see ``docs/f4/F4_0_CRITICAL_GATES.md`` Gate 1/3):

1. Hold ``ProgramStore._lock``.
2. Mutate entity in memory; bump ``entity_version``.
3. Write A: atomic JSON with ``pending_events`` populated (deterministic event_ids).
4. Append each pending event via ``ProgramEventStore`` (skip duplicate event_id).
5. Write B: clear ``pending_events``; atomic write again.

Multi-process writers against the same workspace are **unsupported**.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable

from programs.store import ProgramError

# Serialization matches ProgramStore._write_program.
_JSON_DUMP_KW: dict[str, Any] = {"indent": 2, "sort_keys": True}


def atomic_write_json(path: Path, body: dict[str, Any]) -> None:
    """Write UTF-8 JSON via temp file + ``Path.replace`` (same-volume atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Match ProgramStore: ``prog-x.json`` → ``prog-x.tmp``.
    tmp = path.with_suffix(".tmp") if path.suffix == ".json" else path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(body, **_JSON_DUMP_KW) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json_object(path: Path, *, corrupt_code: str) -> dict[str, Any]:
    """Read a JSON object document; raise ProgramError on corrupt/missing shape."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProgramError(corrupt_code, "document could not be read") from exc
    if not isinstance(data, dict):
        raise ProgramError(corrupt_code, "document payload is invalid")
    return data


def new_event_id() -> str:
    return f"pevt-{uuid.uuid4().hex[:16]}"


def draft_pending_event(
    *,
    event_type: str,
    program_id: str,
    payload: dict[str, Any] | None = None,
    seat_id: str | None = None,
    task_id: str | None = None,
    attempt_id: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build a Gate-3 outbox draft with a pre-assigned ``event_id``."""
    return {
        "event_id": event_id or new_event_id(),
        "event_type": event_type,
        "program_id": program_id,
        "seat_id": seat_id,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "payload": dict(payload or {}),
    }


def flush_pending_events(
    events_store: Any,
    program_id: str,
    pending: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append pending drafts under an already-held program lock.

    Skips drafts whose ``event_id`` is already present in the JSONL log.
    Returns the list of event bodies that were newly appended (or found).
    """
    if not pending:
        return []
    existing_ids = events_store.event_ids_unlocked(program_id)
    appended: list[dict[str, Any]] = []
    for draft in pending:
        if not isinstance(draft, dict):
            continue
        eid = str(draft.get("event_id") or "")
        etype = str(draft.get("event_type") or "")
        if not eid or not etype:
            continue
        if eid in existing_ids:
            continue
        body = events_store.append_with_event_id_unlocked(
            program_id,
            etype,
            event_id=eid,
            seat_id=draft.get("seat_id"),
            task_id=draft.get("task_id"),
            attempt_id=draft.get("attempt_id"),
            payload=draft.get("payload") if isinstance(draft.get("payload"), dict) else {},
        )
        existing_ids.add(eid)
        appended.append(body)
    return appended


def mutate_with_outbox(
    *,
    path: Path,
    body: dict[str, Any],
    pending: list[dict[str, Any]],
    events_store: Any,
    program_id: str,
    write: Callable[[Path, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Write A (with pending) → flush → Write B (clear pending). Caller holds lock.

    Sets ``audit_pending`` True between A and B; clears on success.
    Returns the final body (pending_events cleared).
    """
    writer = write or atomic_write_json
    body = dict(body)
    body["pending_events"] = list(pending)
    body["audit_pending"] = bool(pending)
    writer(path, body)
    if pending:
        flush_pending_events(events_store, program_id, pending)
    body["pending_events"] = []
    body["audit_pending"] = False
    writer(path, body)
    return body


def recover_pending_if_needed(
    *,
    path: Path,
    body: dict[str, Any],
    events_store: Any,
    program_id: str,
    write: Callable[[Path, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """If ``pending_events`` non-empty, flush then clear (idempotent by event_id)."""
    pending = body.get("pending_events") or []
    if not isinstance(pending, list) or not pending:
        if body.get("audit_pending"):
            body = dict(body)
            body["audit_pending"] = False
            (write or atomic_write_json)(path, body)
        return body
    return mutate_with_outbox(
        path=path,
        body=body,
        pending=[p for p in pending if isinstance(p, dict)],
        events_store=events_store,
        program_id=program_id,
        write=write,
    )


def require_entity_version(body: dict[str, Any], expected: int | None, *, field: str = "entity_version") -> None:
    if expected is None:
        return
    current = body.get("entity_version")
    if not isinstance(current, int) or current != expected:
        raise ProgramError(
            "concurrent_modification",
            "entity_version conflict",
            fields=[field],
        )


def bump_entity_version(body: dict[str, Any]) -> int:
    current = body.get("entity_version")
    if not isinstance(current, int) or current < 1:
        current = 1
    else:
        current = current + 1
    body["entity_version"] = current
    return current
