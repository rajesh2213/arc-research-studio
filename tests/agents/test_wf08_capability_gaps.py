"""WF-08: missing capabilities name the gap and list only real registry matches."""

from __future__ import annotations

from typing import Any

import pytest

import agents.research_intake as research_intake
from agents.capability_gaps import enrich_routing_gaps, matching_manifests_for_gap
from agents.research_intake import ResearchEntryPoint
from capabilities.manifest import validate_capability_manifest
from capabilities.registry import CapabilityRegistry
from tests.agents.test_research_intake import _entry, _method


@pytest.fixture
def no_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no investigation should start")

    monkeypatch.setattr(research_intake, "build_research_graph", never)


def _biology_extension_manifest() -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "id": "fixture:biology_methods",
        "version": "0.0.1",
        "title": "Biology method fixture",
        "summary": "Fixture extension for biology method development tests.",
        "capability_class": "method_development",
        "task_types": ["verify_claim"],
        "inputs": [
            {
                "name": "task",
                "artifact_type": "method_task",
                "description": "A typed biology method task.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object"},
                "stored_kind": None,
            }
        ],
        "outputs": [
            {
                "name": "record",
                "artifact_type": "method_record",
                "description": "Method development record.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object"},
                "stored_kind": None,
            }
        ],
        "preconditions": [{"id": "fixture_only", "description": "Test fixture only."}],
        "postconditions": [{"id": "no_install", "description": "Nothing was installed."}],
        "evidence_kinds": ["software"],
        "execution": {"execution_class": "in_process_registered", "side_effects": []},
        "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
        "resources": {
            "max_seconds_per_call": 1,
            "estimated_seconds_per_call": 0.1,
            "max_input_bytes": 4096,
            "max_output_bytes": 4096,
        },
        "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
        "dependencies": [],
        "licence": {"expression": "MIT"},
        "known_limitations": ["Fixture only."],
        "reproducibility": {
            "determinism": "deterministic",
            "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
        },
    }


def test_unsupported_names_gap_without_fabricating_manifests(no_graph: None) -> None:
    registry = CapabilityRegistry()
    registry.register_builtin(validate_capability_manifest(_biology_extension_manifest()))
    from capabilities.builtins import physics_manifest

    registry.register_builtin(physics_manifest())
    entry = _entry([], capability_registry=registry, method_capabilities=(_method(),))
    result = entry.submit({"question": "q", "domain": "biology", "investigation": ["method_development"]})
    assert result["status"] == "unsupported"
    [gap] = result["routing"]["gaps"]
    assert gap["activity"] == "method_development"
    assert gap["domain"] == "biology"
    assert gap["matching_manifests"][0]["id"] == "fixture:biology_methods"
    assert gap["next_action"]["manifest_ids"] == ["fixture:biology_methods"]
    assert gap["outcome_hint"] == "capability_unavailable"
    assert result["run"] is None


def test_no_manifest_match_does_not_invent_an_extension(no_graph: None) -> None:
    registry = CapabilityRegistry()
    from capabilities.builtins import physics_manifest

    registry.register_builtin(physics_manifest())
    entry = _entry([], capability_registry=registry)
    result = entry.submit({"question": "q", "domain": "biology", "investigation": ["method_development"]})
    [gap] = result["routing"]["gaps"]
    assert gap["matching_manifests"] == []
    assert gap["next_action"]["action"] == "supply_missing_capability_or_inputs"
    assert "invent" in gap["next_action"]["detail"].lower() or "do not invent" in gap["next_action"]["detail"].lower()


def test_matching_requires_domain_alignment() -> None:
    registry = CapabilityRegistry()
    from capabilities.builtins import physics_manifest

    registry.register_builtin(physics_manifest())
    gap = {"activity": "computation", "domain": "biology", "reason": "no_capability", "missing": ["ops"]}
    assert matching_manifests_for_gap(gap, registry=registry) == []
    physics_gap = {"activity": "computation", "domain": "physics", "reason": "no_capability", "missing": ["ops"]}
    matches = matching_manifests_for_gap(physics_gap, registry=registry, available_ids=set())
    assert [item["id"] for item in matches] == ["registered_operations:physics"]


def test_enrich_routing_preserves_non_gap_statuses() -> None:
    routing = {"status": "routed", "gaps": [], "available": []}
    assert enrich_routing_gaps(routing, registry=None)["status"] == "routed"
