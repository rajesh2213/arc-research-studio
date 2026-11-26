"""Import-boundary tests: keyword/facade must not load sentence_transformers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


def _run_isolated(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) if not existing else os.pathsep.join([str(SRC), existing])
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
        check=False,
    )


def test_keyword_and_facade_import_without_sentence_transformers() -> None:
    script = r"""
import sys
assert "sentence_transformers" not in sys.modules, "already loaded"
from retrieval.keyword_search import KeywordSearch
from retrieval.facade import RetrievalFacade
from retrieval import KeywordSearch as KS
from retrieval import RetrievalFacade as RF
assert "sentence_transformers" not in sys.modules, sys.modules.keys()
kw = KeywordSearch()
facade = RetrievalFacade(keyword=kw)
assert facade.retrieve("hello", top_k=1, mode="bm25") == []
assert "sentence_transformers" not in sys.modules
print("ok")
"""
    result = _run_isolated(script)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_vector_search_module_import_without_sentence_transformers() -> None:
    script = r"""
import sys
assert "sentence_transformers" not in sys.modules
from retrieval.vector_search import VectorSearch, MODEL_NAME
assert MODEL_NAME
vs = VectorSearch()  # encoder stays None until encode is required
assert vs.encoder is None
assert "sentence_transformers" not in sys.modules
print("ok")
"""
    result = _run_isolated(script)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_package_getattr_exports_facade() -> None:
    from retrieval import RetrievalFacade
    from retrieval.facade import RetrievalFacade as Direct

    assert RetrievalFacade is Direct
