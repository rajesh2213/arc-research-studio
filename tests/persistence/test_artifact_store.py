"""ST-03: content-addressed artifacts in the workspace store.

Bytes are opaque: the store hashes, writes and verifies them and never
interprets them. Integrity is checked; scientific correctness is not.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import init_workspace
from persistence.artifacts import ARTIFACT_DIRECTORY, ArtifactStore
from persistence.errors import (
    ArtifactIntegrityError,
    ArtifactWriteFailed,
    DatabaseWriteError,
    FingerprintConflict,
    PayloadInvalid,
    RecordNotFound,
    StorePathInvalid,
)
from persistence.models import STORED_ARTIFACT_KINDS
from persistence.workspace_store import STORE_DIRECTORY, open_workspace_store

_POLICY = RefinementPolicy().model_dump()
_RUN = "run-st03store01"
_JSON = json.dumps({"result": [1, 2, 3]}, sort_keys=True).encode("utf-8")
_PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


@pytest.fixture()
def store(tmp_path: Path) -> Any:
    workspace = init_workspace(tmp_path / "ws")
    opened = open_workspace_store(workspace.root)
    service = opened.persistence()
    service.begin_run(run_id=_RUN, question="What does the store keep?", configuration=service.run_configuration(_POLICY), stage="plan")
    yield opened
    opened.close()


def _blob(store: Any, digest: str) -> Path:
    return store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "sha256" / digest[:2] / digest


def _put(store: Any, data: bytes, **overrides: Any) -> Any:
    metadata = {"media_type": "application/json", "kind": "report", "producer": "arc.test", "stage": "finish"}
    metadata.update(overrides)
    return store.artifacts.put(_RUN, data, **metadata)


def test_an_artifact_is_stored_by_its_sha256_and_read_back_verified(store: Any) -> None:
    stored = _put(store, _JSON, producer_version="1.0", fingerprint="b" * 64, provenance=[{"type": "run", "id": _RUN}])
    digest = hashlib.sha256(_JSON).hexdigest()
    assert stored.digest == digest and stored.size_bytes == len(_JSON)
    assert stored.artifact_id.startswith("artifact-") and stored.run_id == _RUN and stored.stage == "finish"
    assert stored.producer == "arc.test" and stored.producer_version == "1.0" and stored.fingerprint == "b" * 64
    assert stored.provenance == [{"type": "run", "id": _RUN, "fingerprint": None}]
    assert _blob(store, digest).read_bytes() == _JSON
    assert store.artifacts.read(stored.artifact_id) == _JSON
    assert store.artifacts.verify(stored.artifact_id) == store.artifacts.get(stored.artifact_id)


def test_a_producer_version_that_was_not_supplied_stays_empty(store: Any) -> None:
    assert _put(store, b"plain").producer_version is None


def test_the_same_bytes_are_stored_once_and_different_bytes_get_a_different_address(store: Any) -> None:
    first = _put(store, _JSON)
    again = _put(store, _JSON)
    assert again.replayed and again.artifact_id == first.artifact_id
    other = _put(store, _JSON + b" ")
    assert other.digest != first.digest and other.artifact_id != first.artifact_id
    service = store.persistence()
    service.begin_run(run_id="run-st03second1", question="Same bytes, another run?", configuration=service.run_configuration(_POLICY))
    shared = store.artifacts.put("run-st03second1", _JSON, media_type="application/json", kind="report", producer="arc.test")
    assert shared.digest == first.digest and shared.artifact_id != first.artifact_id
    blobs = [path for path in (store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "sha256").rglob("*") if path.is_file()]
    assert len(blobs) == 2


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda path: path.write_bytes(path.read_bytes()[:-1] + b"X"), "tampered"),
        (lambda path: path.write_bytes(path.read_bytes() + b"extra"), "tampered"),
        (lambda path: path.write_bytes(path.read_bytes()[:5]), "truncated"),
        (lambda path: path.unlink(), "missing"),
    ],
    ids=["altered", "extended", "truncated", "missing"],
)
def test_damaged_content_is_detected_on_read(store: Any, damage: Any, reason: str) -> None:
    stored = _put(store, _JSON)
    damage(_blob(store, stored.digest))
    with pytest.raises(ArtifactIntegrityError) as caught:
        store.artifacts.read(stored.artifact_id)
    assert caught.value.reason == reason


def test_existing_bytes_that_do_not_match_their_address_are_never_overwritten(store: Any) -> None:
    stored = _put(store, _JSON)
    path = _blob(store, stored.digest)
    path.write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError):
        _put(store, _JSON)
    assert path.read_bytes() == b"tampered"


class _FailingStream(io.RawIOBase):
    def __init__(self) -> None:
        self.calls = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        self.calls += 1
        if self.calls > 1:
            raise OSError("disk went away")
        return b"partial content"


def test_a_failed_write_leaves_no_file_and_no_metadata(store: Any) -> None:
    with pytest.raises(ArtifactWriteFailed):
        store.artifacts.put_stream(_RUN, _FailingStream(), media_type="text/plain", kind="log", producer="arc.test")
    small = ArtifactStore(store.database_path.parent, store.repository, workspace_root=store.root, max_bytes=4)
    with pytest.raises(ArtifactWriteFailed, match="larger"):
        small.put(_RUN, b"too large", media_type="text/plain", kind="log", producer="arc.test")
    assert store.repository.list_stored_artifacts(_RUN) == []
    assert [path for path in (store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY).rglob("*") if path.is_file()] == []
    assert store.artifacts.audit().clean


def test_a_failed_metadata_registration_removes_the_new_bytes(store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise DatabaseWriteError("Database write failed")

    monkeypatch.setattr(store.repository, "register_stored_artifact", refuse)
    with pytest.raises(DatabaseWriteError):
        _put(store, _JSON)
    monkeypatch.undo()
    assert not _blob(store, hashlib.sha256(_JSON).hexdigest()).exists()
    assert store.repository.list_stored_artifacts(_RUN) == []
    assert store.artifacts.audit().clean


def test_writes_go_through_a_temporary_file_and_an_atomic_replace(store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def watch(source: Any, target: Any) -> None:
        replaced.append((Path(source).name, Path(target).name))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", watch)
    stored = _put(store, _JSON)
    assert len(replaced) == 1
    temporary, final = replaced[0]
    assert temporary.startswith(".tmp-") and temporary.endswith(".part") and final == stored.digest

    def crash(source: Any, target: Any) -> None:
        raise OSError("crash before rename")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(ArtifactWriteFailed):
        _put(store, b"never visible")
    monkeypatch.setattr(os, "replace", real_replace)
    assert not _blob(store, hashlib.sha256(b"never visible").hexdigest()).exists()
    assert [path.name for path in (store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY).rglob(".tmp-*")] == []
    assert len(store.repository.list_stored_artifacts(_RUN)) == 1


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"media_type": "text/html"}, PayloadInvalid, "media type"),
        ({"media_type": "application/x-python"}, PayloadInvalid, "media type"),
        ({"kind": "script"}, PayloadInvalid, "kind"),
        ({"producer": ""}, PayloadInvalid, "producer"),
        ({"producer": "../escape"}, PayloadInvalid, "producer"),
        ({"producer_version": "1.0; rm"}, PayloadInvalid, "version"),
        ({"stage": "Finish!"}, PayloadInvalid, "stage"),
        ({"fingerprint": "abc"}, PayloadInvalid, "fingerprint"),
        ({"provenance": [{"type": "run", "id": "../../etc"}]}, PayloadInvalid, "provenance"),
        ({"provenance": [{"type": "run", "id": "x", "path": "y"}]}, PayloadInvalid, "provenance"),
        ({"producer": "sk-secretproducer"}, PayloadInvalid, "forbidden"),
    ],
)
def test_invalid_metadata_is_refused_before_any_bytes_are_written(store: Any, overrides: dict[str, Any], error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        _put(store, _JSON, **overrides)
    assert not (store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "sha256").exists() or not any(
        path.is_file() for path in (store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "sha256").rglob("*")
    )


def test_an_unknown_run_or_a_conflicting_declaration_is_refused(store: Any) -> None:
    with pytest.raises(RecordNotFound):
        store.artifacts.put("run-st03missing1", _JSON, media_type="application/json", kind="report", producer="arc.test")
    with pytest.raises(PayloadInvalid):
        store.artifacts.put("not-a-run", _JSON, media_type="application/json", kind="report", producer="arc.test")
    _put(store, _JSON)
    with pytest.raises(FingerprintConflict):
        _put(store, _JSON, kind="table")
    assert [item.kind for item in store.artifacts.list_run(_RUN)] == ["report"]
    with pytest.raises(PayloadInvalid):
        store.artifacts.get("artifact-../../x")


def _link_directory(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_artifact_directories_that_are_links_or_leave_the_workspace_are_refused(store: Any, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    artifacts = store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY
    _link_directory(artifacts, outside)
    with pytest.raises(StorePathInvalid, match="link"):
        _put(store, _JSON)
    assert list(outside.iterdir()) == []
    assert store.repository.list_stored_artifacts(_RUN) == []


def test_a_blob_replaced_by_a_link_is_refused(store: Any, tmp_path: Path) -> None:
    stored = _put(store, _JSON)
    path = _blob(store, stored.digest)
    decoy = tmp_path / "decoy"
    decoy.write_bytes(_JSON)
    path.unlink()
    try:
        os.symlink(decoy, path)
    except (OSError, NotImplementedError):
        pytest.skip("creating a file symlink needs a privilege this account does not hold")
    with pytest.raises(ArtifactIntegrityError) as caught:
        store.artifacts.read(stored.artifact_id)
    assert caught.value.reason == "not_a_file"


def test_artifacts_are_linked_to_their_run_and_listed_after_reopen(store: Any) -> None:
    report = _put(store, _JSON, kind="report")
    table = _put(store, b"a,b\n1,2\n", media_type="text/csv", kind="table", stage="claims")
    root = store.root
    store.close()
    with open_workspace_store(root, create=False) as reopened:
        listed = reopened.artifacts.list_run(_RUN)
        assert {item.artifact_id for item in listed} == {report.artifact_id, table.artifact_id}
        assert all(item.run_id == _RUN for item in listed)
        assert reopened.artifacts.read(table.artifact_id) == b"a,b\n1,2\n"
        assert reopened.artifacts.audit().clean


def test_the_artifact_event_refers_to_the_artifact_by_id_and_digest_only(store: Any) -> None:
    secretless = b"payload-bytes-that-must-not-enter-events " * 8
    stored = _put(store, secretless, media_type="text/plain", kind="log")
    events = [event for event in store.repository.list_events(_RUN) if event["event_type"] == "artifact"]
    assert len(events) == 1
    payload = events[0]["payload"]
    assert payload["artifacts"] == [{"artifact_id": stored.artifact_id, "digest": stored.digest}]
    assert events[0]["fingerprint"] == stored.digest
    assert "payload-bytes" not in json.dumps(payload)
    assert payload["metadata"]["size_bytes"] == len(secretless)


@pytest.mark.parametrize(
    ("data", "media_type", "kind"),
    [
        (_JSON, "application/json", "data"),
        ("Résumé of findings\n".encode("utf-8"), "text/plain", "report"),
        (b"# Report\n\n<script>alert(1)</script>\n", "text/markdown", "report"),
        (b"a\tb\n1\t2\n", "text/tab-separated-values", "table"),
        (_PNG, "image/png", "figure"),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 64, "image/jpeg", "figure"),
        (b"import os\nos.system('echo unsafe')\n", "application/octet-stream", "other"),
        (bytes(range(256)), "application/octet-stream", "structure"),
        (b"\x00\x01" * 512, "application/octet-stream", "trajectory"),
    ],
)
def test_every_supported_type_is_kept_as_inert_bytes(store: Any, data: bytes, media_type: str, kind: str) -> None:
    stored = _put(store, data, media_type=media_type, kind=kind)
    assert store.artifacts.read(stored.artifact_id) == data
    assert stored.media_type == media_type and stored.kind in STORED_ARTIFACT_KINDS


def test_orphans_are_reported_and_quarantined_without_deleting_anything(store: Any) -> None:
    stored = _put(store, _JSON)
    orphan_digest = hashlib.sha256(b"orphan").hexdigest()
    orphan = _blob(store, orphan_digest)
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"orphan")
    stale = store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "sha256" / ".tmp-abandoned.part"
    stale.write_bytes(b"half")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    fresh = stale.with_name(".tmp-active.part")
    fresh.write_bytes(b"in progress")
    _blob(store, stored.digest).unlink()

    report = store.artifacts.audit()
    assert report.orphan_blobs == [orphan_digest]
    assert report.missing_blobs == [stored.digest]
    assert report.stale_temporary == ["sha256/.tmp-abandoned.part"]

    moved = store.artifacts.quarantine_orphans()
    assert sorted(moved) == sorted([f"sha256/{orphan_digest[:2]}/{orphan_digest}", "sha256/.tmp-abandoned.part"])
    quarantine = store.root / STORE_DIRECTORY / ARTIFACT_DIRECTORY / "quarantine"
    assert sorted(path.read_bytes() for path in quarantine.iterdir()) == [b"half", b"orphan"]
    assert fresh.exists()
    after = store.artifacts.audit()
    assert after.orphan_blobs == [] and after.stale_temporary == [] and after.missing_blobs == [stored.digest]
