"""Optional demo harness import — skipped when archive scripts are not shipped."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def test_demo_harness_module_loads() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "capability_demos.py"
    )
    if not path.is_file():
        pytest.skip("capability demo harness is not part of the public tree")
    spec = importlib.util.spec_from_file_location("capability_demos", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
