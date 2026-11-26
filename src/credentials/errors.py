"""Typed credential errors. Messages name references, backends and stages; never a value.

Every error is raised without exception context, because underlying errors
(a JSON decode error carries the whole document) can hold a value.
"""

from __future__ import annotations


class CredentialError(Exception):
    """Base error. ``code`` is stable; ``reference`` is None when the given name was not a valid reference."""

    code = "credential_error"

    def __init__(self, message: str, *, reference: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.reference = reference

    def describe(self) -> dict[str, str | None]:
        return {"code": self.code, "reference": self.reference, "message": self.message}


class InvalidCredentialReference(CredentialError):
    code = "invalid_reference"


class InvalidCredentialValue(CredentialError):
    code = "invalid_value"


class CredentialNotFound(CredentialError):
    code = "not_found"


class CredentialExists(CredentialError):
    code = "already_configured"


class CredentialCollision(CredentialError):
    code = "collision"


class CredentialStoreUnavailable(CredentialError):
    code = "store_unavailable"


class CredentialStoreInsecure(CredentialError):
    code = "store_insecure"


class CredentialStoreCorrupt(CredentialError):
    code = "store_corrupt"


class CredentialStoreFailure(CredentialError):
    code = "store_failed"
