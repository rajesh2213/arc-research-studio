"""Credential stores, the trusted resolver and backend selection.

A ``CredentialStore`` files values under validated reference names. Only
``get`` returns a value, wrapped in ``Credential``; ``CredentialResolver``
exposes that to provider construction and nothing else. Administration goes
through ``credentials.management.CredentialManager``, which never returns one.

Backends:
  - ``windows_credential_manager``: the Windows Credential Manager, per user,
    through ``advapi32`` (``credentials.windows``). No extra dependency.
  - ``keyring``: an injected module with the ``keyring`` package's API, or that
    package when it is installed. It is not an ARC dependency.
  - ``user_file``: a JSON file in a per-user directory with owner-only access
    (``credentials.file_store``). Used only when selection is allowed to fall
    back to it, and the fallback is reported.
  - ``memory``: process lifetime only, for tests and ephemeral sessions.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from credentials.errors import (
    CredentialCollision,
    CredentialNotFound,
    CredentialStoreCorrupt,
    CredentialStoreFailure,
    CredentialStoreUnavailable,
    InvalidCredentialReference,
    InvalidCredentialValue,
)
from credentials.reference import is_reference, reference_key, value_problem
from credentials.secret import Credential

logger = logging.getLogger(__name__)


class CredentialStore(Protocol):
    backend: str

    def put(self, reference: str, value: str) -> bool:
        """Store or replace; True when a value was replaced."""

    def get(self, reference: str) -> Credential: ...

    def contains(self, reference: str) -> bool: ...

    def delete(self, reference: str) -> bool:
        """True when a value was removed."""

    def references(self) -> tuple[str, ...]: ...


def check_reference(reference: object) -> str:
    if not is_reference(reference):
        raise InvalidCredentialReference(
            "credential references are letters, digits, '_', '.' or '-', starting with a letter, at most 64 characters, "
            "and must not look like a key"
        )
    return reference  # type: ignore[return-value]


def check_value(value: object, reference: str) -> str:
    problem = value_problem(value)
    if problem is not None:
        raise InvalidCredentialValue(problem, reference=reference)
    return value  # type: ignore[return-value]


def collision(reference: str) -> CredentialCollision:
    return CredentialCollision(
        f"credential {reference!r} differs only in case from a stored reference; names are case-insensitive",
        reference=reference,
    )


def not_found(reference: str) -> CredentialNotFound:
    return CredentialNotFound(f"credential {reference!r} is not stored", reference=reference)


class MappingStore:
    """Shared rules for stores that read and write the whole mapping: ``{key: (reference, value)}``."""

    backend = "mapping"

    def _read(self) -> dict[str, tuple[str, str]]:
        raise NotImplementedError

    def _write(self, entries: dict[str, tuple[str, str]]) -> None:
        raise NotImplementedError

    def _entry(self, entries: dict[str, tuple[str, str]], reference: str) -> tuple[str, str] | None:
        entry = entries.get(reference_key(reference))
        if entry is not None and entry[0] != reference:
            raise collision(reference)
        return entry

    def put(self, reference: str, value: str) -> bool:
        check_reference(reference)
        check_value(value, reference)
        entries = self._read()
        replaced = self._entry(entries, reference) is not None
        entries[reference_key(reference)] = (reference, value)
        self._write(entries)
        return replaced

    def get(self, reference: str) -> Credential:
        check_reference(reference)
        entry = self._entry(self._read(), reference)
        if entry is None:
            raise not_found(reference)
        return Credential(entry[1])

    def contains(self, reference: str) -> bool:
        check_reference(reference)
        return self._entry(self._read(), reference) is not None

    def delete(self, reference: str) -> bool:
        check_reference(reference)
        entries = self._read()
        if self._entry(entries, reference) is None:
            return False
        del entries[reference_key(reference)]
        self._write(entries)
        return True

    def references(self) -> tuple[str, ...]:
        return tuple(sorted(entry[0] for entry in self._read().values()))


class InMemoryCredentialStore(MappingStore):
    """Values live for the process only; nothing is written anywhere."""

    backend = "memory"

    def __init__(self) -> None:
        self.__entries: dict[str, tuple[str, str]] = {}

    def _read(self) -> dict[str, tuple[str, str]]:
        return dict(self.__entries)

    def _write(self, entries: dict[str, tuple[str, str]]) -> None:
        self.__entries = dict(entries)

    def __repr__(self) -> str:
        return f"InMemoryCredentialStore(references={len(self.__entries)})"


class CredentialResolver:
    """The trusted boundary that turns a reference into a ``Credential`` for provider construction.

    Hand it only to code that builds providers. The research graph, tools, API
    responses and UI receive provider objects or ``CredentialManager`` results,
    never this.
    """

    def __init__(self, store: CredentialStore) -> None:
        self._store = store

    @property
    def backend(self) -> str:
        return self._store.backend

    def exists(self, reference: str) -> bool:
        return self._store.contains(reference)

    def resolve(self, reference: str) -> Credential:
        return self._store.get(reference)

    def __repr__(self) -> str:
        return f"CredentialResolver(backend={self.backend!r})"

    def __reduce__(self) -> Any:
        raise TypeError("credential resolvers cannot be pickled")



_UNAVAILABLE_ERRORS = ("NoKeyringError", "KeyringLocked", "InitError")


class KeyringCredentialStore:
    """A store over a module with the ``keyring`` API (``get_password``, ``set_password``, ``delete_password``).

    ``keyring`` cannot list entries, so the reference names (never values) are
    kept in one index entry, ``__arc_index__``, which no reference can equal.
    """

    backend = "keyring"
    INDEX = "__arc_index__"

    def __init__(self, keyring_module: Any, *, service: str = "arc") -> None:
        self._keyring = keyring_module
        self.service = service

    def __repr__(self) -> str:
        return f"KeyringCredentialStore(service={self.service!r})"

    def _call(self, stage: str, name: str, *args: Any) -> Any:
        failure: str | None = None
        try:
            return getattr(self._keyring, name)(self.service, *args)
        except Exception as exc:
            failure = type(exc).__name__
        if failure in _UNAVAILABLE_ERRORS:
            raise CredentialStoreUnavailable(f"the OS credential store is unavailable during {stage} ({failure})")
        raise CredentialStoreFailure(f"the OS credential store failed during {stage} ({failure})")

    def _index(self) -> dict[str, str]:
        raw = self._call("reading the index", "get_password", self.INDEX)
        if raw is None:
            return {}
        index: Any = None
        try:
            index = json.loads(raw)
        except (TypeError, ValueError):
            index = None
        if not isinstance(index, dict) or any(
            not is_reference(reference) or key != reference_key(reference) for key, reference in index.items()
        ):
            raise CredentialStoreCorrupt("the credential index in the OS store is malformed")
        return index

    def _save_index(self, index: dict[str, str]) -> None:
        self._call("writing the index", "set_password", self.INDEX, json.dumps(index, sort_keys=True))

    def put(self, reference: str, value: str) -> bool:
        check_reference(reference)
        check_value(value, reference)
        index = self._index()
        key = reference_key(reference)
        if index.get(key, reference) != reference:
            raise collision(reference)
        replaced = key in index
        self._call("storing", "set_password", key, value)
        if not replaced:
            self._save_index({**index, key: reference})
        return replaced

    def get(self, reference: str) -> Credential:
        check_reference(reference)
        index = self._index()
        key = reference_key(reference)
        if index.get(key, reference) != reference:
            raise collision(reference)
        value = self._call("reading", "get_password", key) if key in index else None
        if value is None:
            raise not_found(reference)
        if value_problem(value) is not None:
            raise CredentialStoreCorrupt(f"the stored value for {reference!r} is malformed", reference=reference)
        return Credential(value)

    def contains(self, reference: str) -> bool:
        check_reference(reference)
        index = self._index()
        key = reference_key(reference)
        if index.get(key, reference) != reference:
            raise collision(reference)
        return key in index

    def delete(self, reference: str) -> bool:
        if not self.contains(reference):
            return False
        index = self._index()
        key = reference_key(reference)
        self._call("deleting", "delete_password", key)
        del index[key]
        self._save_index(index)
        return True

    def references(self) -> tuple[str, ...]:
        return tuple(sorted(self._index().values()))


def load_keyring() -> Any | None:
    """The installed ``keyring`` package, or None. Not an ARC dependency."""
    if importlib.util.find_spec("keyring") is None:
        return None
    return importlib.import_module("keyring")




def default_directory(platform: str | None = None) -> Path:
    """The per-user directory for the file store; never inside a workspace or project."""
    platform = platform or sys.platform
    home = Path.home()
    if platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        return base / "ARC" / "credentials"
    if platform == "darwin":
        return home / "Library" / "Application Support" / "ARC" / "credentials"
    return Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "arc" / "credentials"


@dataclass(frozen=True)
class StoreSelection:
    store: CredentialStore
    backend: str
    fallback_reason: str | None = None

    def describe(self) -> dict[str, str | None]:
        return {"backend": self.backend, "fallback_reason": self.fallback_reason}


def _os_store(platform: str, keyring_module: Any, windows_api: Any) -> tuple[CredentialStore | None, str | None]:
    if platform == "win32":
        from credentials.windows import WindowsCredentialStore

        candidate: CredentialStore = WindowsCredentialStore(api=windows_api)
    else:
        module = keyring_module if keyring_module is not None else load_keyring()
        if module is None:
            return None, "no OS credential store is available: the keyring package is not installed"
        backend = getattr(module, "get_keyring", lambda: None)()
        if backend is not None and getattr(backend, "priority", 1) <= 0:
            return None, f"no OS credential store is available: keyring has no usable backend ({type(backend).__name__})"
        candidate = KeyringCredentialStore(module)
    try:
        candidate.references()
    except (CredentialStoreUnavailable, CredentialStoreFailure) as exc:
        return None, f"the OS credential store cannot be used: {exc.message}"
    return candidate, None


def select_credential_store(
    *,
    allow_file_fallback: bool = False,
    directory: Path | str | None = None,
    exclude: Iterable[Path | str] = (),
    platform: str | None = None,
    keyring_module: Any = None,
    windows_api: Any = None,
) -> StoreSelection:
    """The OS credential store when it works; otherwise the user-only file store, only if allowed.

    A fallback is logged as a warning and named in ``fallback_reason``. Without
    ``allow_file_fallback`` an unusable OS store raises ``CredentialStoreUnavailable``.
    ``exclude`` lists workspace and project roots the file store must stay out of.
    """
    platform = platform or sys.platform
    store, reason = _os_store(platform, keyring_module, windows_api)
    if store is not None:
        return StoreSelection(store, store.backend)
    if not allow_file_fallback:
        raise CredentialStoreUnavailable(f"{reason}; allow the user-only file store to use it instead")
    from credentials.file_store import UserFileCredentialStore

    fallback = UserFileCredentialStore(Path(directory) if directory is not None else default_directory(platform), exclude=exclude)
    logger.warning("OS credential store unavailable (%s); using the user-only file store", reason)
    return StoreSelection(fallback, fallback.backend, reason)
