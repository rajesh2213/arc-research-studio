from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RETRIEVAL_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)


def _missing_embeddings() -> str | None:
    if importlib.util.find_spec("sentence_transformers") is None:
        return 'needs the embeddings extra: pip install -e ".[embeddings]"'
    return None


def _missing_retrieval_models() -> str | None:
    missing = _missing_embeddings()
    if missing:
        return missing
    from huggingface_hub import constants

    from agents.experiment_sandbox import _model_cache_env

    worker_hub = _model_cache_env().get("HF_HUB_CACHE")
    hubs = {Path(constants.HF_HUB_CACHE)}
    if worker_hub is not None:
        hubs.add(Path(worker_hub))
    cached = worker_hub is not None and all(
        (hub / f"models--{name.replace('/', '--')}").is_dir() for hub in hubs for name in RETRIEVAL_MODELS
    )
    if not cached:
        return (
            "needs " + " and ".join(RETRIEVAL_MODELS) + " in the default local Hugging Face cache; "
            "tests run offline and never download models"
        )
    return None


def _missing_container_integration() -> str | None:
    import os

    if os.environ.get("ARC_CONTAINER_ISOLATION_TEST") != "1":
        return "Set ARC_CONTAINER_ISOLATION_TEST=1 with a prepared local image to verify container isolation"
    return None


def _missing_postgresql() -> str | None:
    import os

    if not os.environ.get("ARC_POSTGRES_URL"):
        return "postgresql tests need ARC_POSTGRES_URL; offline CI skips them"
    return None


def _missing_live_network() -> str | None:
    import os

    if os.environ.get("ARC_BL05_OFFLINE") == "1":
        return "live_network tests are blocked when ARC_BL05_OFFLINE=1"
    return None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-quarantined-bl06",
        action="store_true",
        default=False,
        help=(
            "Run tests marked quarantine_bl06 (historical intermittent sandbox "
            "timeout under full-suite load). Default: skip those tests."
        ),
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    checks = {
        "embeddings": _missing_embeddings,
        "local_retrieval_models": _missing_retrieval_models,
        "container_integration": _missing_container_integration,
        "postgresql": _missing_postgresql,
        "live_network": _missing_live_network,
    }
    reasons: dict[str, str | None] = {}
    run_quarantined = bool(config.getoption("--run-quarantined-bl06"))
    bl06_skip = pytest.mark.skip(
        reason=(
            "BL-06 quarantine: intermittent Windows-job sandbox wall-clock timeout "
            "under full-suite load (2026-10-26). Re-run with --run-quarantined-bl06; "
            "quarantined under intermittent full-suite load"
        )
    )
    for item in items:
        if not run_quarantined and item.get_closest_marker("quarantine_bl06") is not None:
            item.add_marker(bl06_skip)
        for marker, check in checks.items():
            if item.get_closest_marker(marker) is None:
                continue
            if marker not in reasons:
                reasons[marker] = check()
            if reasons[marker]:
                item.add_marker(pytest.mark.skip(reason=reasons[marker]))


@pytest.fixture(autouse=True)
def _bl05_offline_socket_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ARC_BL05_OFFLINE=1, non-loopback TCP connects fail the test (BL-05).

    Loopback remains allowed so local API/ASGI tests can bind 127.0.0.1.
    """
    import os
    import socket

    if os.environ.get("ARC_BL05_OFFLINE") != "1":
        return

    real_connect = socket.socket.connect
    real_create = socket.create_connection

    def _is_loopback(address: object) -> bool:
        host: object
        if isinstance(address, tuple) and address:
            host = address[0]
        else:
            host = address
        if isinstance(host, bytes):
            host = host.decode("utf-8", errors="replace")
        if not isinstance(host, str):
            return False
        if host in {"127.0.0.1", "::1", "localhost"}:
            return True
        # RFC 1122 loopback range — used by opt-in bind tests (e.g. 127.0.0.2).
        if host.startswith("127."):
            parts = host.split(".")
            return len(parts) == 4 and all(part.isdigit() and 0 <= int(part) <= 255 for part in parts)
        return False

    def guarded_connect(self: socket.socket, address: object) -> None:
        if not _is_loopback(address):
            raise AssertionError("BL-05 offline guard: a test opened a non-loopback socket")
        return real_connect(self, address)

    def guarded_create(address: object, *args: object, **kwargs: object) -> object:
        if not _is_loopback(address):
            raise AssertionError("BL-05 offline guard: a test opened a non-loopback socket")
        return real_create(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create)
