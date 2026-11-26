# SPDX-License-Identifier: Apache-2.0
"""Minimal helpers for logging handled failures without sensitive exception content."""

from __future__ import annotations

import logging


def log_handled_failure(logger: logging.Logger, event: str) -> None:
    """Record that an operation failed without traceback or exception message."""
    logger.error(event)
