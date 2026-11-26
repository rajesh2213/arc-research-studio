"""Redaction of known credential values: a defence behind the rule that values never enter records.

``redact_text`` and ``redact`` replace the value of every live ``Credential``
with ``<redacted>``. ``contains_known_secret`` lets a persistence or export
boundary refuse a record instead of storing it. ``RedactingLogFilter``, added
to handlers by ``install_log_redaction``, rewrites a log record's message,
traceback and stack text before any handler formats it.
"""

from __future__ import annotations

import logging
from typing import Any

from credentials.secret import live_values

REDACTED = "<redacted>"


def redact_text(text: str) -> str:
    for value in live_values():
        if value in text:
            text = text.replace(value, REDACTED)
    return text


def redact(value: Any) -> Any:
    """A copy of a JSON-like value with known credential values replaced, in keys and strings."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {redact(key): redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def contains_known_secret(value: Any) -> bool:
    values = live_values()
    if not values:
        return False

    def walk(item: Any) -> bool:
        if isinstance(item, str):
            return any(secret in item for secret in values)
        if isinstance(item, dict):
            return any(walk(key) or walk(child) for key, child in item.items())
        if isinstance(item, (list, tuple)):
            return any(walk(child) for child in item)
        return False

    return walk(value)


class RedactingLogFilter(logging.Filter):
    """Replaces known credential values in a record's message, traceback and stack text."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not live_values():
            return True
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        redacted = redact_text(message)
        if redacted != message:
            record.msg, record.args = redacted, None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info)
        return True


def install_log_redaction(logger: logging.Logger | None = None) -> RedactingLogFilter:
    """Add one ``RedactingLogFilter`` to every handler of ``logger`` (the root logger by default)."""
    target = logger if logger is not None else logging.getLogger()
    shared = RedactingLogFilter()
    for handler in target.handlers:
        if not any(isinstance(item, RedactingLogFilter) for item in handler.filters):
            handler.addFilter(shared)
    return shared
