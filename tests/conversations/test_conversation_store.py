""" — conversation persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from conversations.store import ConversationError, ConversationStore


def test_create_list_get_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    created = store.create(title="LoRA chat")
    assert created["conversation_id"].startswith("conv-")
    listed = store.list()
    assert len(listed) == 1
    assert listed[0]["title"] == "LoRA chat"
    msg = store.append_message(created["conversation_id"], role="user", text="Compare LoRA and QLoRA")
    assert msg["role"] == "user"
    thread = store.get(created["conversation_id"])
    assert len(thread["messages"]) == 1
    store.set_active_run(created["conversation_id"], "run-abcdef0123456789")
    assert store.get(created["conversation_id"])["active_run_id"] == "run-abcdef0123456789"


def test_unknown_and_empty_message(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    with pytest.raises(ConversationError) as exc:
        store.get("conv-deadbeefdeadbeef")
    assert exc.value.code == "unknown_conversation"
    created = store.create()
    with pytest.raises(ConversationError) as exc2:
        store.append_message(created["conversation_id"], role="user", text="   ")
    assert exc2.value.code == "empty_message"
