"""Write-only credential administration: the contract the local API and UI will expose.

``CredentialManager`` accepts a value once and answers with response models
that have no field able to carry it: reference names, configured state,
whether a value was replaced or removed, the backend, and typed failures.
There is no method that returns a value, a ``Credential`` or a resolver, and
failures never repeat the submitted value or an invalid reference name (which
could itself be a pasted key).
"""

from __future__ import annotations

import logging
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, SecretStr

from credentials.errors import CredentialError, CredentialExists
from credentials.reference import is_reference
from credentials.store import CredentialStore, check_reference

logger = logging.getLogger(__name__)

Operation = Literal["store", "delete", "status", "list"]


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CredentialStatus(_Response):
    reference: str
    configured: bool


class CredentialStored(_Response):
    ok: Literal[True] = True
    operation: Literal["store"] = "store"
    reference: str
    configured: Literal[True] = True
    replaced: bool
    backend: str


class CredentialDeleted(_Response):
    ok: Literal[True] = True
    operation: Literal["delete"] = "delete"
    reference: str
    deleted: bool
    backend: str


class CredentialState(_Response):
    ok: Literal[True] = True
    operation: Literal["status"] = "status"
    reference: str
    configured: bool
    backend: str


class CredentialListing(_Response):
    ok: Literal[True] = True
    operation: Literal["list"] = "list"
    backend: str
    credentials: tuple[CredentialStatus, ...]


class CredentialFailure(_Response):
    ok: Literal[False] = False
    operation: Operation
    reference: str | None
    code: str
    message: str


CredentialResponse = Union[CredentialStored, CredentialDeleted, CredentialState, CredentialListing, CredentialFailure]


class CredentialSubmission(BaseModel):
    """What an API request carries to store a credential. ``secret`` is masked in ``repr`` and JSON."""

    model_config = ConfigDict(extra="forbid")

    reference: str
    secret: SecretStr
    replace: bool = False


class CredentialManager:
    """Store, replace, delete and list credentials. Never returns a value. The store is held privately."""

    def __init__(self, store: CredentialStore) -> None:
        self._store = store

    @property
    def backend(self) -> str:
        return self._store.backend

    def __repr__(self) -> str:
        return f"CredentialManager(backend={self.backend!r})"

    def __reduce__(self) -> object:
        raise TypeError("credential managers cannot be pickled")

    def _failure(self, operation: Operation, reference: object, error: CredentialError | None, kind: str | None = None) -> CredentialFailure:
        name = reference if is_reference(reference) else None
        if error is not None:
            code, message = error.code, error.message
        else:
            code, message = "store_failed", f"the credential store failed ({kind})"
        logger.warning("credential %s failed for %s: %s", operation, name or "(invalid reference)", code)
        return CredentialFailure(operation=operation, reference=name, code=code, message=message)  # type: ignore[arg-type]

    def store(self, reference: str, secret: str | SecretStr, *, replace: bool = False) -> CredentialStored | CredentialFailure:
        """Store ``secret`` under ``reference``. An existing value is replaced only with ``replace=True``."""
        error: CredentialError | None = None
        kind: str | None = None
        replaced = False
        try:
            check_reference(reference)
            if not replace and self._store.contains(reference):
                raise CredentialExists(f"credential {reference!r} is already configured; replace it explicitly", reference=reference)
            replaced = self._store.put(reference, secret.get_secret_value() if isinstance(secret, SecretStr) else secret)
        except CredentialError as exc:
            error = exc
        except Exception as exc:
            kind = type(exc).__name__
        if error is not None or kind is not None:
            return self._failure("store", reference, error, kind)
        logger.info("credential %s stored in %s (replaced: %s)", reference, self.backend, replaced)
        return CredentialStored(reference=reference, replaced=replaced, backend=self.backend)

    def submit(self, submission: CredentialSubmission) -> CredentialStored | CredentialFailure:
        return self.store(submission.reference, submission.secret, replace=submission.replace)

    def delete(self, reference: str) -> CredentialDeleted | CredentialFailure:
        error: CredentialError | None = None
        kind: str | None = None
        deleted = False
        try:
            deleted = self._store.delete(check_reference(reference))
        except CredentialError as exc:
            error = exc
        except Exception as exc:
            kind = type(exc).__name__
        if error is not None or kind is not None:
            return self._failure("delete", reference, error, kind)
        logger.info("credential %s deleted from %s (was stored: %s)", reference, self.backend, deleted)
        return CredentialDeleted(reference=reference, deleted=deleted, backend=self.backend)

    def status(self, reference: str) -> CredentialState | CredentialFailure:
        error: CredentialError | None = None
        kind: str | None = None
        configured = False
        try:
            configured = self._store.contains(check_reference(reference))
        except CredentialError as exc:
            error = exc
        except Exception as exc:
            kind = type(exc).__name__
        if error is not None or kind is not None:
            return self._failure("status", reference, error, kind)
        return CredentialState(reference=reference, configured=configured, backend=self.backend)

    def list(self) -> CredentialListing | CredentialFailure:
        error: CredentialError | None = None
        kind: str | None = None
        names: tuple[str, ...] = ()
        try:
            names = self._store.references()
        except CredentialError as exc:
            error = exc
        except Exception as exc:
            kind = type(exc).__name__
        if error is not None or kind is not None:
            return self._failure("list", None, error, kind)
        return CredentialListing(
            backend=self.backend,
            credentials=tuple(CredentialStatus(reference=name, configured=True) for name in names),
        )
