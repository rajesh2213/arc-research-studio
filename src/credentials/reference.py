"""Credential reference names and credential values: what may be stored, and under which name.

A reference name (``providers.<name>.credential`` in a workspace) is letters,
digits, ``_``, ``.`` or ``-``, starting with a letter, at most 64 characters,
and must not look like a key. Names are matched case-insensitively by every
store, because the Windows Credential Manager compares target names that way;
two names differing only in case are a collision, not two credentials.
"""

from __future__ import annotations

import re

REFERENCE_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")
KEY_PREFIXES = ("sk-", "sk_")
MAX_VALUE_BYTES = 2048


def looks_like_key(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith(KEY_PREFIXES) or "://" in lowered


def is_reference(value: object) -> bool:
    return isinstance(value, str) and bool(REFERENCE_PATTERN.match(value)) and not looks_like_key(value)


def reference_key(reference: str) -> str:
    """The case-insensitive key a store files ``reference`` under."""
    return reference.lower()


def value_problem(value: object) -> str | None:
    """Why ``value`` cannot be stored, without repeating it; None when it can."""
    if not isinstance(value, str) or not value:
        return "the credential must be non-empty text"
    if value != value.strip():
        return "the credential has leading or trailing whitespace; remove it"
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return "the credential contains control characters"
    if len(value.encode("utf-8")) > MAX_VALUE_BYTES:
        return f"the credential is longer than {MAX_VALUE_BYTES} bytes"
    return None
