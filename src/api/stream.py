"""Server-sent frames for one run's stored events (API-03).

The frames are a reading of ``research_run_events``. They are not a second
log. A cursor names the last event the client already has. The next frame is
the following stored row. A cursor this run does not have, or a hole in the
sequence, is refused. Earlier rows are not sent in its place.

Frames may include a ``delivery`` marker (``replay`` vs ``live``) and
research-ops fields so the UI can narrate search, sources, and tokens without
implying a live experiment from a static artifact.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from credentials.redaction import redact
from api.errors import ApiError

_EVENT_ID = re.compile(r"^event-[a-f0-9]{32}\Z")
_BUDGET_FIELDS = ("resource", "amount", "limit", "remaining", "reservation_id")
_APPROVAL_FIELDS = ("action_id", "action_type", "decision_id")
_OPS_STRING_FIELDS = (
    "query",
    "subquestion",
    "hypothesis_id",
    "blocker",
    "tool",
    "detail",
    "role",
    "spend_usd",
)
_OPS_INT_FIELDS = (
    "hit_count",
    "source_count",
    "span_count",
    "spec_count",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)
Delivery = Literal["live", "replay"]


def public_event(item: dict[str, Any], *, delivery: Delivery = "replay") -> dict[str, Any]:
    """Fields a client can render. Metadata text, secrets and tracebacks stay in the store."""
    payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
    stop = payload.get("stop_reason") if isinstance(payload.get("stop_reason"), dict) else {}
    artifacts = []
    for artifact in payload.get("artifacts") or []:
        if isinstance(artifact, dict):
            artifacts.append({"artifact_id": artifact.get("artifact_id"), "digest": artifact.get("digest")})
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    budget = {
        key: metadata[key]
        for key in _BUDGET_FIELDS
        if key in metadata and isinstance(metadata[key], (str, int, float)) and not isinstance(metadata[key], bool)
    }
    body: dict[str, Any] = {
        "event_id": item.get("event_id"),
        "sequence": item.get("sequence"),
        "event_type": item.get("event_type"),
        "status": item.get("status"),
        "stage": payload.get("stage"),
        "operation": payload.get("operation"),
        "created_at": item.get("created_at"),
        "stop_code": stop.get("code"),
        "stop_category": stop.get("category"),
        "artifacts": artifacts,
        "delivery": delivery if delivery in {"live", "replay"} else "replay",
    }
    if budget:
        body["budget"] = budget
    for key in _APPROVAL_FIELDS:
        value = metadata.get(key)
        if isinstance(value, str):
            body[key] = value
    ops: dict[str, Any] = {}
    for key in _OPS_STRING_FIELDS:
        value = metadata.get(key)
        if isinstance(value, str) and value:
            ops[key] = value
    for key in _OPS_INT_FIELDS:
        value = metadata.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            ops[key] = value
    if metadata.get("execution_implied") is False:
        ops["execution_implied"] = False
    if ops:
        body["ops"] = ops
    tokens = {
        key: ops[key]
        for key in ("input_tokens", "output_tokens", "total_tokens")
        if key in ops
    }
    if tokens:
        body["tokens"] = tokens
    return body


def events_after(events: list[dict[str, Any]], cursor: str | None) -> list[dict[str, Any]]:
    """Stored events strictly after ``cursor``. ``None`` starts at sequence 0."""
    if cursor is not None and _EVENT_ID.fullmatch(cursor) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["after"])
    if cursor is None:
        selected = list(events)
        expected = 0
    else:
        found = [index for index, item in enumerate(events) if item.get("event_id") == cursor]
        if len(found) != 1:
            raise ApiError(409, "replay_unavailable", "that event is outside the retained history for this run")
        selected = events[found[0] + 1 :]
        sequence = events[found[0]].get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            raise ApiError(409, "replay_unavailable", "that event is outside the retained history for this run")
        expected = sequence + 1
    if cursor is None and not selected:
        return []
    for item in selected:
        sequence = item.get("sequence")
        if sequence != expected:
            raise ApiError(409, "replay_unavailable", "that event is outside the retained history for this run")
        expected += 1
    return selected


def format_sse(event: str, data: dict[str, Any], event_id: str | None = None) -> bytes:
    lines = []
    if event_id is not None:
        if _EVENT_ID.fullmatch(event_id) is None:
            raise ApiError(500, "internal_error", "the request could not be completed")
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(redact(data), sort_keys=True, separators=(",", ":")))
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def caught_up() -> bytes:
    return b": caught-up\n\n"
