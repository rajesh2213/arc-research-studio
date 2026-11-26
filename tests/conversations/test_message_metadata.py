from __future__ import annotations

import pytest

from conversations.store import ConversationError, normalize_message_metadata


def test_normalize_attachments_and_scope() -> None:
    meta = normalize_message_metadata(
        {
            "attachments": [
                {
                    "attachment_id": "upl-abcdef0123456789",
                    "document_id": "doc-" + "a" * 64,
                    "name": "paper.pdf",
                    "media_type": "application/pdf",
                    "size_bytes": 1200,
                    "status": "indexed",
                }
            ],
            "source_refs": [{"kind": "doi", "value": "10.1234/x"}],
            "source_scope": {"uploads": True, "corpus": True, "web": False, "bogus": True},
            "entry_mode": "idea",
        }
    )
    assert len(meta["attachments"]) == 1
    assert meta["source_refs"][0]["kind"] == "doi"
    assert meta["source_scope"] == {"uploads": True, "corpus": True, "web": False}
    assert meta["entry_mode"] == "idea"


def test_rejects_invalid_scope_type() -> None:
    with pytest.raises(ConversationError):
        normalize_message_metadata({"source_scope": "nope"})