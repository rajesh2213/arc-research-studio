"""Content-addressed artifact storage in a workspace (ST-03).

Bytes are stored once per SHA-256 digest at
``<workspace>/.arc/artifacts/sha256/<first two hex>/<digest>``; the digest is
the content address. Each run that registers those bytes gets one metadata row
in ``research_stored_artifacts`` (id ``artifact-`` + SHA-256 of run id and
digest) recording the declared media type, kind, producer and version, stage,
size, optional fingerprints and provenance references.

The store treats every artifact as inert bytes: it never parses, renders,
imports or executes content, and the media type is the caller's declaration
from a fixed list (no sniffing). It checks integrity, not scientific
correctness.

Write protocol (``put`` / ``put_stream``):
  1. validate the metadata and check the run exists, before any bytes are written;
  2. stream the bytes into a temporary file beside the target while hashing,
     flush and fsync it, then ``os.replace`` it onto the digest path. Existing
     bytes for the digest are verified and kept; different bytes are refused;
  3. register the metadata row and an ``artifact`` event in one transaction.
If step 2 fails nothing is registered and the temporary file is removed. If
step 3 fails, bytes this call created and no row references are removed; if
that removal fails too they remain as an orphan that ``audit`` reports and
``quarantine_orphans`` moves aside. A row whose bytes are gone is reported by
``audit`` and fails ``read``.

Paths are built from the validated digest only. The artifact directories must
be real directories inside the workspace: a symlink, junction or anything that
resolves elsewhere is refused, and so is a blob that is a link.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from observability.events import RunEvent
from persistence.errors import (
    ArtifactIntegrityError,
    ArtifactWriteFailed,
    PersistenceError,
    StorePathInvalid,
)
from persistence.repository import ResearchRunRepository, stored_artifact_id, validate_stored_artifact

ARTIFACT_DIRECTORY = "artifacts"
DEFAULT_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
_ALGORITHM = "sha256"
_QUARANTINE = "quarantine"
_TEMP_PREFIX = ".tmp-"
_CHUNK = 1024 * 1024
_HEX = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class StoredArtifact:
    """Metadata of one registered artifact. ``reference()`` is what events carry."""

    artifact_id: str
    run_id: str
    digest: str
    size_bytes: int
    media_type: str
    kind: str
    stage: str | None
    producer: str
    producer_version: str | None
    fingerprint: str | None
    manifest_fingerprint: str | None
    provenance: list[dict[str, Any]]
    created_at: str | None
    replayed: bool = False

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> StoredArtifact:
        return cls(**{key: record[key] for key in cls.__dataclass_fields__ if key in record})

    def reference(self) -> dict[str, str]:
        return {"artifact_id": self.artifact_id, "digest": self.digest}


@dataclass(frozen=True)
class ArtifactAudit:
    """Disagreements between files and metadata. Nothing is changed by an audit."""

    orphan_blobs: list[str] = field(default_factory=list)
    missing_blobs: list[str] = field(default_factory=list)
    stale_temporary: list[str] = field(default_factory=list)
    unexpected_entries: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.orphan_blobs or self.missing_blobs or self.stale_temporary or self.unexpected_entries)


class ArtifactStore:
    def __init__(
        self,
        store_directory: Path,
        repository: ResearchRunRepository,
        *,
        workspace_root: Path,
        max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.directory = Path(store_directory) / ARTIFACT_DIRECTORY
        self.repository = repository
        self.max_bytes = max_bytes

    def put(self, run_id: str, data: bytes | bytearray | memoryview, **metadata: Any) -> StoredArtifact:
        """Store ``data`` for ``run_id``. See ``put_stream`` for the metadata fields."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("artifact data must be bytes")
        return self.put_stream(run_id, io.BytesIO(bytes(data)), **metadata)

    def put_stream(
        self,
        run_id: str,
        stream: BinaryIO,
        *,
        media_type: str,
        kind: str,
        producer: str,
        producer_version: str | None = None,
        stage: str | None = None,
        fingerprint: str | None = None,
        manifest_fingerprint: str | None = None,
        provenance: list[dict[str, Any]] | None = None,
    ) -> StoredArtifact:
        declared = {
            "run_id": run_id,
            "media_type": media_type,
            "kind": kind,
            "producer": producer,
            "producer_version": producer_version,
            "stage": stage,
            "fingerprint": fingerprint,
            "manifest_fingerprint": manifest_fingerprint,
            "provenance": provenance,
        }
        placeholder = "0" * 64
        validate_stored_artifact(
            {**declared, "digest": placeholder, "size_bytes": 0, "artifact_id": stored_artifact_id(str(run_id), placeholder)}
        )
        self.repository.get_run(run_id)
        digest, size, created = self._write_blob(stream)
        record = {**declared, "digest": digest, "size_bytes": size, "artifact_id": stored_artifact_id(run_id, digest)}
        event = RunEvent(
            kind="artifact",
            outcome="stored",
            stage=stage,
            operation=producer[:64],
            metadata={
                "kind": kind,
                "media_type": media_type,
                "size_bytes": size,
                "producer": producer,
                **({"producer_version": producer_version} if producer_version is not None else {}),
            },
            artifacts=[{"artifact_id": record["artifact_id"], "digest": digest}],
        )
        try:
            stored = self.repository.register_stored_artifact(
                record,
                event={"event_type": "artifact", "status": "stored", "fingerprint": digest, "payload": event.payload()},
            )
        except PersistenceError:
            if created:
                self._discard_unreferenced(digest)
            raise
        except Exception as exc:
            if created:
                self._discard_unreferenced(digest)
            raise ArtifactWriteFailed("Artifact metadata was not stored") from exc
        return StoredArtifact.from_record(stored)

    def get(self, artifact_id: str) -> StoredArtifact:
        return StoredArtifact.from_record(self.repository.get_stored_artifact(artifact_id))

    def list_run(self, run_id: str) -> list[StoredArtifact]:
        return [StoredArtifact.from_record(item) for item in self.repository.list_stored_artifacts(run_id)]

    def read(self, artifact_id: str) -> bytes:
        """The verified bytes. Raises ``ArtifactIntegrityError`` for missing, truncated or altered content."""
        artifact = self.get(artifact_id)
        return self._read_verified(artifact.digest, artifact.size_bytes)

    def verify(self, artifact_id: str) -> StoredArtifact:
        artifact = self.get(artifact_id)
        self._read_verified(artifact.digest, artifact.size_bytes)
        return artifact

    def audit(self, *, stale_after_seconds: float = 3600.0) -> ArtifactAudit:
        registered = self.repository.stored_artifact_digests()
        present: set[str] = set()
        temporary: list[str] = []
        unexpected: list[str] = []
        blobs = self.directory / _ALGORITHM
        now = time.time()
        if blobs.is_dir() and not blobs.is_symlink():
            for prefix in sorted(blobs.iterdir()):
                relative = prefix.relative_to(self.directory).as_posix()
                if prefix.name.startswith(_TEMP_PREFIX) and prefix.is_file() and not prefix.is_symlink():
                    if now - prefix.stat().st_mtime >= stale_after_seconds:
                        temporary.append(relative)
                    continue
                if not _is_prefix(prefix.name) or prefix.is_symlink() or _is_junction(prefix) or not prefix.is_dir():
                    unexpected.append(relative)
                    continue
                for entry in sorted(prefix.iterdir()):
                    relative = entry.relative_to(self.directory).as_posix()
                    if _is_digest(entry.name) and entry.name.startswith(prefix.name) and entry.is_file() and not entry.is_symlink():
                        present.add(entry.name)
                    else:
                        unexpected.append(relative)
        return ArtifactAudit(
            orphan_blobs=sorted(present - set(registered)),
            missing_blobs=sorted(set(registered) - present),
            stale_temporary=temporary,
            unexpected_entries=unexpected,
        )

    def quarantine_orphans(self, *, stale_after_seconds: float = 3600.0) -> list[str]:
        """Move unreferenced blobs and stale temporary files to ``artifacts/quarantine``. Nothing is deleted."""
        report = self.audit(stale_after_seconds=stale_after_seconds)
        moved: list[str] = []
        if not report.orphan_blobs and not report.stale_temporary:
            return moved
        quarantine = self._directory(self.directory / _QUARANTINE)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        for digest in report.orphan_blobs:
            source = self.directory / _ALGORITHM / digest[:2] / digest
            if digest in self.repository.stored_artifact_digests():
                continue
            os.replace(source, quarantine / f"{stamp}-{digest}")
            moved.append(source.relative_to(self.directory).as_posix())
        for relative in report.stale_temporary:
            source = self.directory / relative
            os.replace(source, quarantine / f"{stamp}-{source.name}")
            moved.append(relative)
        return moved

    def _write_blob(self, stream: BinaryIO) -> tuple[str, int, bool]:
        staging = self._directory(self.directory / _ALGORITHM)
        handle, temporary = tempfile.mkstemp(dir=staging, prefix=_TEMP_PREFIX, suffix=".part")
        hasher = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(handle, "wb") as output:
                while True:
                    chunk = stream.read(_CHUNK)
                    if not chunk:
                        break
                    if not isinstance(chunk, (bytes, bytearray)):
                        raise TypeError("artifact stream must yield bytes")
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ArtifactWriteFailed(f"Artifact is larger than {self.max_bytes} bytes")
                    hasher.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            digest = hasher.hexdigest()
            target_directory = self._directory(self.directory / _ALGORITHM / digest[:2])
            target = target_directory / digest
            if target.exists() or target.is_symlink():
                self._read_verified(digest, size)
                os.unlink(temporary)
                return digest, size, False
            os.replace(temporary, target)
            return digest, size, True
        except (ArtifactIntegrityError, ArtifactWriteFailed, StorePathInvalid, TypeError):
            _remove_quietly(temporary)
            raise
        except OSError as exc:
            _remove_quietly(temporary)
            raise ArtifactWriteFailed("Artifact bytes were not written") from exc

    def _read_verified(self, digest: str, size: int) -> bytes:
        if not _is_digest(digest):
            raise ArtifactIntegrityError("Artifact digest is invalid", reason="invalid_digest")
        path = self._blob_path(digest)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ArtifactIntegrityError("Artifact content is not a regular file", reason="not_a_file")
        try:
            with open(path, "rb") as stream:
                data = stream.read(size + 1)
        except FileNotFoundError:
            raise ArtifactIntegrityError("Artifact content is missing", reason="missing") from None
        except OSError as exc:
            raise ArtifactIntegrityError("Artifact content cannot be read", reason="unreadable") from exc
        if len(data) < size:
            raise ArtifactIntegrityError("Artifact content is truncated", reason="truncated")
        if len(data) > size or hashlib.sha256(data).hexdigest() != digest:
            raise ArtifactIntegrityError("Artifact content does not match its digest", reason="tampered")
        return data

    def _blob_path(self, digest: str) -> Path:
        blobs = self._checked(self.directory / _ALGORITHM)
        return self._checked(blobs / digest[:2]) / digest

    def _directory(self, path: Path) -> Path:
        """Create ``path`` and its parents below the workspace store if needed; refuse links and escapes."""
        relative = path.relative_to(self.workspace_root) if path.is_absolute() else path
        current = self.workspace_root
        for part in relative.parts:
            current = current / part
            if current.is_symlink() or _is_junction(current):
                raise StorePathInvalid("An artifact directory is a link; the store refuses it")
            if current.exists():
                if not current.is_dir():
                    raise StorePathInvalid("An artifact directory path is not a directory")
            else:
                current.mkdir()
        return self._checked(path)

    def _checked(self, path: Path) -> Path:
        if path.is_symlink() or _is_junction(path):
            raise StorePathInvalid("An artifact directory is a link; the store refuses it")
        expected = os.path.normcase(os.path.abspath(path))
        if os.path.normcase(str(path.resolve())) != expected or not path.resolve().is_relative_to(self.workspace_root):
            raise StorePathInvalid("An artifact directory resolves outside the workspace")
        return path

    def _discard_unreferenced(self, digest: str) -> None:
        try:
            if digest not in self.repository.stored_artifact_digests():
                os.unlink(self._blob_path(digest))
        except (OSError, PersistenceError):
            pass


def _is_digest(name: str) -> bool:
    return len(name) == 64 and set(name) <= _HEX


def _is_prefix(name: str) -> bool:
    return len(name) == 2 and set(name) <= _HEX


def _is_junction(path: Path) -> bool:
    checker = getattr(os.path, "isjunction", None)
    if checker is not None:
        return bool(checker(path))
    try:
        attributes = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        return False
    return bool(attributes & 0x400)


def _remove_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


__all__ = ["ARTIFACT_DIRECTORY", "ArtifactAudit", "ArtifactStore", "StoredArtifact"]
