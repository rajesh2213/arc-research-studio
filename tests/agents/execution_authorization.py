"""Explicit in-process authorization for tests.

The principal is an unauthenticated label. Nothing here verifies a person.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from permissions.authorization import AuthorizationJournal, ExplicitAuthorization, in_process_scope


def execution_grant(question: Any, run_id: str | None, *activities: str, root: Path | None = None) -> dict[str, Any]:
    """Policy A auth helper for L1/L2 tests — NOT ``runtime.ExecutionGrant``.

    Returns authorizer/journal/explicit decision objects. Do not confuse with the
    workspace-persisted ExecutionGrant that funds ExperimentSession.
    """
    from tests.permissions.test_permission_enforcement import _authorizer

    workspace = root or Path(tempfile.mkdtemp(prefix="arc-authz-"))
    chosen = activities or ("computation", "method_development")
    explicit = {
        activity: ExplicitAuthorization.explicit(
            principal="operator.local",
            decision="approved",
            scope=in_process_scope(workspace=workspace, activity=activity, question=question, run_id=run_id),
        )
        for activity in chosen
    }
    return {
        "execution_authorizer": _authorizer({"execution_classes": ["in_process_registered"]}),
        "authorization_journal": AuthorizationJournal(workspace),
        "explicit_authorization": explicit,
    }


@contextmanager
def computation_scope(question: Any = "registered-computation", run_id: str | None = None) -> Iterator[dict[str, Any]]:
    """Bind one explicit computation decision for direct registry calls in a test."""
    from science.registry import registered_computation_authorization

    grant = execution_grant(question, run_id, "computation")
    with registered_computation_authorization(
        grant["execution_authorizer"],
        grant["authorization_journal"],
        grant["explicit_authorization"]["computation"],
        question=question,
        run_id=run_id,
        requester="registered_computation",
    ):
        yield grant


def stage_authorization(question: Any, run_id: str | None = None, activity: str = "computation") -> dict[str, Any]:
    """Keyword arguments for ``run_physics_stage`` or ``run_method_stage``."""
    grant = execution_grant(question, run_id, activity)
    return {
        "authorizer": grant["execution_authorizer"],
        "journal": grant["authorization_journal"],
        "explicit": grant["explicit_authorization"],
        "run_id": run_id,
    }
