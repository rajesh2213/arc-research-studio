"""CP-03 envelope and BG-04 resource-limit enforcement."""

from __future__ import annotations

import time
from typing import Any

import pytest

from capabilities.builtins import register_builtins
from capabilities.invocation import BoundCapability, CapabilityInvoker, bound_from_manifest
from capabilities.registry import CapabilityRegistry
from capabilities.selection import select_capabilities, shared_engine_source_violations
from science.molecular_fixture import molecular_manifest
from tests.permissions.test_permission_enforcement import _authorizer


def test_a_successful_call_returns_the_envelope_with_fingerprints() -> None:
    bound = BoundCapability(
        capability_id="demo:echo",
        version="1.0.0",
        handler=lambda payload: {"echo": payload},
        capability_class="computation",
        max_input_bytes=4096,
        max_output_bytes=4096,
        max_seconds_per_call=1,
    )
    envelope = CapabilityInvoker().invoke(bound, {"value": 1})
    assert envelope.ok is True
    assert envelope.failure_class is None
    assert envelope.capability_id == "demo:echo"
    assert envelope.input_fingerprint and envelope.output_fingerprint
    assert envelope.result == {"echo": {"value": 1}}


def test_unauthorized_execution_class_is_refused_before_the_handler() -> None:
    calls: list[Any] = []

    def handler(payload: Any) -> Any:
        calls.append(payload)
        return payload

    bound = BoundCapability(
        capability_id="demo:container",
        version="1.0.0",
        handler=handler,
        capability_class="computation",
        execution_class="container",
    )
    envelope = CapabilityInvoker(authorizer=_authorizer({"capability_classes": ["computation"]})).invoke(bound, {})
    assert envelope.ok is False and envelope.failure_class == "refused"
    assert calls == []


def test_input_and_output_size_limits_are_enforced() -> None:
    bound = BoundCapability(
        capability_id="demo:size",
        version="1.0.0",
        handler=lambda payload: {"blob": "x" * 100},
        capability_class="computation",
        max_input_bytes=16,
        max_output_bytes=16,
    )
    invoker = CapabilityInvoker(authorizer=_authorizer({"capability_classes": ["computation"], "execution_classes": ["in_process_registered"]}))
    oversized_in = invoker.invoke(bound, {"padding": "y" * 64})
    assert oversized_in.ok is False and oversized_in.failure_class == "resource_limit"
    oversized_out = invoker.invoke(
        BoundCapability(
            capability_id="demo:size",
            version="1.0.0",
            handler=lambda payload: {"blob": "x" * 100},
            capability_class="computation",
            max_output_bytes=16,
        ),
        {"ok": True},
    )
    assert oversized_out.ok is False and oversized_out.failure_class == "resource_limit"


def test_a_slow_handler_is_a_timeout() -> None:
    bound = BoundCapability(
        capability_id="demo:slow",
        version="1.0.0",
        handler=lambda payload: time.sleep(0.05) or payload,
        capability_class="computation",
        max_seconds_per_call=0.01,
    )
    envelope = CapabilityInvoker(authorizer=_authorizer({"capability_classes": ["computation"], "execution_classes": ["in_process_registered"]})).invoke(
        bound, {"n": 1}
    )
    assert envelope.ok is False and envelope.failure_class == "timeout"


def test_disabled_capability_and_builtin_registry() -> None:
    registry = CapabilityRegistry()
    register_builtins(registry)
    listed = registry.list_manifests(enabled=["literature_review"])
    assert {item.manifest.id for item in listed if item.enabled} == {"literature_review"}
    molecular = next(item for item in listed if item.manifest.id == "registered_operations:molecular")
    assert molecular.enabled is False
    selected = select_capabilities(
        ["registered_operations:molecular"],
        registry=registry,
        authorizer=_authorizer({"capability_classes": ["computation"], "execution_classes": ["in_process_registered"]}),
    )
    assert [item.manifest.id for item in selected] == ["registered_operations:molecular"]
    bound = bound_from_manifest(molecular_manifest(), lambda payload: payload, enabled=False)
    envelope = CapabilityInvoker().invoke(bound, {"fixture": "water"})
    assert envelope.failure_class == "refused"


def test_shared_engine_source_check_rejects_domain_flags() -> None:
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "src" / "agents" / "research_graph.py").read_text(encoding="utf-8")
    assert shared_engine_source_violations(source) == []
    assert shared_engine_source_violations("physics_computation=True\nPHYSICS_DOMAINS") == [
        "physics_computation=",
        "PHYSICS_DOMAINS",
    ]
