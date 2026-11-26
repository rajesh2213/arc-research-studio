"""Explicit local-operator authorization for registered computations in these tests.

The principal is an unauthenticated label. Each registry call still evaluates
live policy and writes its own decision. This fixture does not authorize
``supervised_worker``, ``container``, or ``generated_code``.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _explicit_registered_computation():
    from tests.agents.execution_authorization import computation_scope

    with computation_scope():
        yield
