"""Offline checks of the declared dependency groups. They read the manifests and install nothing."""

from __future__ import annotations

import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
CORE = [Requirement(line) for line in PROJECT["dependencies"]]
EXTRAS = {
    name: [Requirement(line) for line in lines]
    for name, lines in PROJECT["optional-dependencies"].items()
}
LOCKED_EXTRAS = ("dev", "postgres", "ragas")
HEAVY = {
    "accelerate",
    "bitsandbytes",
    "datasets",
    "peft",
    "ragas",
    "scikit-learn",
    "sentence-transformers",
    "torch",
    "transformers",
    "trl",
}


def _names(requirements: list[Requirement]) -> set[str]:
    return {canonicalize_name(req.name) for req in requirements}


def _pins(path: Path) -> dict[str, Version]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        req = Requirement(body)
        (spec,) = req.specifier
        assert spec.operator == "==", body
        pins[canonicalize_name(req.name)] = Version(spec.version)
    return pins


def test_core_excludes_training_gpu_and_model_stacks() -> None:
    assert _names(CORE).isdisjoint(HEAVY)
    assert _names(CORE).isdisjoint({"pytest", "psycopg", "alembic"})


def test_extras_hold_the_optional_stacks() -> None:
    assert set(EXTRAS) == {"dev", "embeddings", "postgres", "ragas", "training", "chemistry"}
    assert "rdkit" in _names(EXTRAS["chemistry"])
    assert {"torch", "bitsandbytes", "peft", "trl", "transformers", "datasets"} <= _names(EXTRAS["training"])
    assert {"sentence-transformers", "transformers"} <= _names(EXTRAS["embeddings"])
    assert {"psycopg", "alembic"} <= _names(EXTRAS["postgres"])
    assert "ragas" in _names(EXTRAS["ragas"])
    assert "pytest" in _names(EXTRAS["dev"])


def test_every_requirement_is_bounded_except_torch() -> None:
    for req in CORE + [req for reqs in EXTRAS.values() for req in reqs]:
        operators = {spec.operator for spec in req.specifier}
        assert ">=" in operators, req
        if canonicalize_name(req.name) != "torch":
            assert "<" in operators, req


def test_requirements_txt_defers_to_pyproject() -> None:
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == ["-e .[dev]"]


def test_constraints_cover_core_and_locked_extras_within_declared_ranges() -> None:
    pins = _pins(ROOT / "constraints.txt")
    declared = CORE + [req for name in LOCKED_EXTRAS for req in EXTRAS[name]]
    assert "arc" not in pins
    assert set(pins).isdisjoint({"torch", "bitsandbytes", "peft", "trl", "sentence-transformers"})
    for req in declared:
        name = canonicalize_name(req.name)
        assert name in pins, name
        assert req.specifier.contains(pins[name], prereleases=True), (name, pins[name])


def test_worker_image_pins_satisfy_core_ranges() -> None:
    worker = _pins(ROOT / "docker" / "experiment-worker" / "requirements.txt")
    core = {canonicalize_name(req.name): req for req in CORE}
    shared = set(worker) & set(core)
    assert shared == {"numpy", "pydantic", "rank-bm25"}
    for name in shared:
        assert core[name].specifier.contains(worker[name]), (name, worker[name])
