"""Product-edge refusals for isolation acceptance. Not an interpreter security claim."""

from __future__ import annotations

from pathlib import Path

from api.product_boundary import (
    FORBIDDEN_EXECUTION_SEGMENTS,
    METHOD_ENGINE_ENTRYPOINTS,
    PRODUCT_BOUNDARY_LIMITATIONS,
    SUPPORTED_METHOD_DEVELOPMENT_ENTRY,
)
from cli.__main__ import main


def test_forbidden_catalog_covers_method_engine_and_registry() -> None:
    assert METHOD_ENGINE_ENTRYPOINTS <= FORBIDDEN_EXECUTION_SEGMENTS
    assert "develop_methods" in FORBIDDEN_EXECUTION_SEGMENTS
    assert "reproduce" in FORBIDDEN_EXECUTION_SEGMENTS
    assert "verify_mathematics" in FORBIDDEN_EXECUTION_SEGMENTS
    assert SUPPORTED_METHOD_DEVELOPMENT_ENTRY.endswith("run_method_stage")
    assert any("bypass" in item for item in PRODUCT_BOUNDARY_LIMITATIONS)


def test_http_module_uses_shared_forbidden_set() -> None:
    from api import http as http_mod

    assert http_mod._FORBIDDEN is FORBIDDEN_EXECUTION_SEGMENTS


def test_cli_refuses_forbidden_execution_names(capsys: pytest.CaptureFixture[str]) -> None:
    for name in sorted(METHOD_ENGINE_ENTRYPOINTS | {"verify_mathematics", "run_registered_computation"}):
        code = main([name])
        assert code == 2
        err = capsys.readouterr().err
        assert "not a CLI command" in err


def test_application_module_documents_stage_only_path() -> None:
    text = Path("src/api/application.py").read_text(encoding="utf-8")
    assert "does not" in text.lower() or "Does not" in text
    assert "develop_methods" in text
    assert "reproduce" in text
    assert "run_method_stage" in text
