"""Project-scoped conversation persistence . Threads and messages are stored as JSON under ``<workspace>/conversations/``.
This sidesteps the research-run SQLite schema so chat does not require a store
upgrade. Loopback API security still gates every route."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_THREAD = re.compile(r"^conv-[a-z0-9]{8,32}\Z")
_MSG = re.compile(r"^msg-[a-z0-9]{8,32}\Z")
_ATTACHMENT = re.compile(r"^upl-[0-9a-f]{16}\Z|^doc-[0-9a-f]{64}\Z")
_DOC_ID = re.compile(r"^doc-[0-9a-f]{64}\Z")
_SOURCE_KINDS = frozenset({"url", "doi", "corpus", "upload"})
_SCOPE_KEYS = frozenset({"uploads", "corpus", "web"})


class ConversationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class ConversationStore:
    """One store rooted at a workspace directory."""

    def __init__(self, workspace_root: Path) -> None:
        self.root = Path(workspace_root) / "conversations"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def create(self, *, title: str | None = None) -> dict[str, Any]:
        thread_id = f"conv-{uuid.uuid4().hex[:16]}"
        now = _now()
        body = {
            "kind": "research_conversation",
            "schema_version": 1,
            "conversation_id": thread_id,
            "title": (title or "Research chat").strip() or "Research chat",
            "created_at": now,
            "updated_at": now,
            "active_run_id": None,
            "program_id": None,
            "resource_refs": {},
            "messages": [],
        }
        self._write(thread_id, body)
        return dict(body)

    def list(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("conv-*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or data.get("kind") != "research_conversation":
                continue
            rows.append(
                {
                    "conversation_id": data.get("conversation_id"),
                    "title": data.get("title"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "active_run_id": data.get("active_run_id"),
                    "program_id": data.get("program_id"),
                    "resource_refs": dict(data.get("resource_refs") or {}),
                    "message_count": len(data.get("messages") or []),
                }
            )
        rows.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        return rows

    def get(self, conversation_id: str) -> dict[str, Any]:
        return self._read(conversation_id)

    def delete(self, conversation_id: str, *, allow_nonempty: bool = False) -> None:
        """Remove a conversation JSON file. Empty threads are always deletable."""
        with self._lock:
            body = self._read(conversation_id)
            messages = body.get("messages") or []
            if messages and not allow_nonempty:
                raise ConversationError(
                    "conversation_not_empty",
                    "only empty conversations can be deleted from this control",
                )
            path = self._path(conversation_id)
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise ConversationError("delete_failed", "conversation could not be deleted") from exc

    def append_message(
        self,
        conversation_id: str,
        *,
        role: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if role not in {"user", "assistant", "system"}:
            raise ConversationError("invalid_role", "role must be user, assistant, or system")
        content = (text or "").strip()
        if not content:
            raise ConversationError("empty_message", "message text is required")
        with self._lock:
            body = self._read(conversation_id)
            message = {
                "message_id": f"msg-{uuid.uuid4().hex[:16]}",
                "role": role,
                "text": content[:20_000],
                "created_at": _now(),
                "metadata": normalize_message_metadata(metadata),
            }
            messages = list(body.get("messages") or [])
            messages.append(message)
            body["messages"] = messages
            body["updated_at"] = message["created_at"]
            if role == "user" and (not body.get("title") or body.get("title") == "Research chat"):
                body["title"] = content.split("\n", 1)[0][:80]
            run_id = (metadata or {}).get("run_id")
            if isinstance(run_id, str) and run_id:
                body["active_run_id"] = run_id
            self._write(conversation_id, body)
            return message

    def set_active_run(self, conversation_id: str, run_id: str | None) -> dict[str, Any]:
        with self._lock:
            body = self._read(conversation_id)
            body["active_run_id"] = run_id
            body["updated_at"] = _now()
            self._write(conversation_id, body)
            return dict(body)

    def bind_program(self, conversation_id: str, program_id: str | None) -> dict[str, Any]:
        """Optionally associate a Program with this conversation (C1)."""
        with self._lock:
            body = self._read(conversation_id)
            existing = body.get("program_id")
            if (
                existing
                and program_id
                and existing != program_id
            ):
                raise ConversationError(
                    "program_binding_conflict",
                    "conversation is already bound to a different program",
                )
            if program_id:
                body["program_id"] = program_id
            body["updated_at"] = _now()
            self._write(conversation_id, body)
            return dict(body)

    def set_resource_refs(
        self, conversation_id: str, refs: dict[str, Any]
    ) -> dict[str, Any]:
        """Persist durable research-resource references (not full record copies)."""
        with self._lock:
            body = self._read(conversation_id)
            merged = dict(body.get("resource_refs") or {})
            merged.update(dict(refs or {}))
            body["resource_refs"] = merged
            if refs.get("program_id") and not body.get("program_id"):
                body["program_id"] = refs["program_id"]
            body["updated_at"] = _now()
            self._write(conversation_id, body)
            return dict(body)

    def _path(self, conversation_id: str) -> Path:
        if _THREAD.fullmatch(conversation_id) is None:
            raise ConversationError("invalid_conversation_id", "conversation id is invalid")
        return self.root / f"{conversation_id}.json"

    def _read(self, conversation_id: str) -> dict[str, Any]:
        path = self._path(conversation_id)
        if not path.is_file():
            raise ConversationError("unknown_conversation", "conversation was not found")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConversationError("corrupt_conversation", "conversation could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != "research_conversation":
            raise ConversationError("corrupt_conversation", "conversation payload is invalid")
        return data

    def _write(self, conversation_id: str, body: dict[str, Any]) -> None:
        path = self._path(conversation_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def normalize_message_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Validate additive ingest fields on conversation messages (W3).

    Preserves unrelated metadata keys. Drops malformed attachment/source entries.
    """
    base = dict(metadata or {})
    attachments_raw = base.get("attachments")
    if attachments_raw is not None:
        if not isinstance(attachments_raw, list):
            raise ConversationError("invalid_attachments", "attachments must be a list")
        cleaned: list[dict[str, Any]] = []
        for item in attachments_raw[:32]:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            media = item.get("media_type")
            if not isinstance(media, str) or not media.strip():
                continue
            size = item.get("size_bytes")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0 or size > 32 * 1024 * 1024:
                continue
            status = item.get("status")
            if not isinstance(status, str) or not status.strip():
                status = "unknown"
            row: dict[str, Any] = {
                "name": name.strip()[:240],
                "media_type": media.strip()[:120],
                "size_bytes": size,
                "status": status.strip()[:40],
            }
            attachment_id = item.get("attachment_id")
            if isinstance(attachment_id, str) and _ATTACHMENT.fullmatch(attachment_id):
                row["attachment_id"] = attachment_id
            document_id = item.get("document_id")
            if isinstance(document_id, str) and _DOC_ID.fullmatch(document_id):
                row["document_id"] = document_id
            source_path = item.get("source_path")
            if isinstance(source_path, str) and source_path.strip() and ".." not in source_path:
                row["source_path"] = source_path.strip()[:400]
            error = item.get("error")
            if isinstance(error, str) and error.strip():
                row["error"] = error.strip()[:300]
            cleaned.append(row)
        base["attachments"] = cleaned
    refs_raw = base.get("source_refs")
    if refs_raw is not None:
        if not isinstance(refs_raw, list):
            raise ConversationError("invalid_source_refs", "source_refs must be a list")
        refs: list[dict[str, Any]] = []
        for item in refs_raw[:16]:
            if not isinstance(item, dict):
                continue
            kind = item.get("kind")
            value = item.get("value")
            if kind not in _SOURCE_KINDS or not isinstance(value, str) or not value.strip():
                continue
            ref: dict[str, Any] = {"kind": kind, "value": value.strip()[:2048]}
            status = item.get("status")
            if isinstance(status, str) and status.strip():
                ref["status"] = status.strip()[:40]
            connector = item.get("connector_id")
            if isinstance(connector, str) and connector.strip():
                ref["connector_id"] = connector.strip()[:64]
            label = item.get("label")
            if isinstance(label, str) and label.strip():
                ref["label"] = label.strip()[:200]
            refs.append(ref)
        base["source_refs"] = refs
    scope_raw = base.get("source_scope")
    if scope_raw is not None:
        if not isinstance(scope_raw, dict):
            raise ConversationError("invalid_source_scope", "source_scope must be an object")
        scope: dict[str, bool] = {}
        for key in _SCOPE_KEYS:
            value = scope_raw.get(key)
            if isinstance(value, bool):
                scope[key] = value
        if scope:
            base["source_scope"] = scope
    return base
