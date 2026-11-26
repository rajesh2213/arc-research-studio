from __future__ import annotations

import sys

import pytest

import agents.experiment_sandbox as sandbox
from synthetic_corpus import catalog_rows, write_dataset_root


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip host-worker tests where the Windows job object does not exist.

    The mark is per test. Importing the agent suite and the tests that do not
    start the host worker still run.
    """
    del config
    if sys.platform == "win32":
        return
    skip = pytest.mark.skip(reason="The host experiment worker requires a Windows job object")
    for item in items:
        if item.get_closest_marker("windows_job") is not None:
            item.add_marker(skip)


@pytest.fixture
def synthetic_corpus(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    """Point the worker at the synthetic corpus, in this process and in sandboxed children.

    The sandbox copies only allow-listed variables into the child, and ``ARC_DATASET_ROOT`` is not one of them; in
    production only the container backend sets it, for the dataset mount. The fixture adds it to the environment the
    sandbox builds, for this test only, so the sandboxed worker reads the same synthetic root.
    """
    root = write_dataset_root(tmp_path_factory.mktemp("dataset-root"))
    monkeypatch.setenv("ARC_DATASET_ROOT", str(root))
    child_env = sandbox._child_env
    monkeypatch.setattr(sandbox, "_child_env", lambda: {**child_env(), "ARC_DATASET_ROOT": str(root)})
    return catalog_rows()
