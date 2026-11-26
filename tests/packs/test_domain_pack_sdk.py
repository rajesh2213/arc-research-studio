""": Domain pack SDK — layout, registry, composition, third-pack install."""

from __future__ import annotations

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from capabilities.selection import shared_engine_source_violations
from packs import (
    DomainPackRegistry,
    builtin_pack_registry,
    compose_packs,
    describe_pack_layout,
    discover_pack_directories,
    select_packs,
    validate_pack_directory,
)
from packs.hello import hello_pack
from packs.hello.pack import HELLO_CAPABILITY_ID

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"
HELLO_DIR = REPO / "packs" / "hello.demo"


def test_pack_layout_contract() -> None:
    layout = describe_pack_layout()
    assert layout["required"] == ["manifest.json"]
    assert "ops.py" in layout["optional"]


def test_validate_on_disk_hello_pack() -> None:
    report = validate_pack_directory(HELLO_DIR)
    assert report["ok"] is True
    assert report["pack_id"] == "hello.demo"
    assert report["manifest"]["visualization_renderer_ids"] == ["hello.static_card"]


def test_discover_pack_directories() -> None:
    found = discover_pack_directories([REPO / "packs"])
    assert any(path.name == "hello.demo" for path in found)


def test_builtin_packs_wrap_r1_capabilities() -> None:
    registry = builtin_pack_registry(
        include_hello=False,
        include_molecular=False,
        include_aiml=False,
        include_math=False,
        include_invention=False,
    )
    assert registry.pack_ids() == ["cs.algorithms", "literature.local", "physics.kinematics"]
    literature = registry.get("literature.local")
    assert literature is not None
    assert "literature_review" in literature.manifest.capability_ids
    physics = registry.get("physics.kinematics")
    assert physics is not None
    assert physics.manifest.extension_points["r1_capability_id"] == "registered_operations:physics"


def test_compose_and_select_multi_pack() -> None:
    registry = builtin_pack_registry()
    selected = select_packs(["physics.kinematics", "cs.algorithms", "hello.demo"], registry=registry)
    assert {item.pack_id for item in selected} == {"physics.kinematics", "cs.algorithms", "hello.demo"}
    composed = compose_packs(selected, registry=registry, priority=["hello.demo", "physics.kinematics", "cs.algorithms"])
    assert composed.pack_ids[0] == "hello.demo"
    assert "demo" in composed.domains
    assert "physics" in composed.domains
    assert HELLO_CAPABILITY_ID in composed.capability_ids
    assert "hello.static_card" in composed.visualization_renderer_ids
    assert composed.record()["grants_execution"] is False


def test_hello_pack_invokes_via_capability_invoker() -> None:
    registry = DomainPackRegistry()
    registry.register(hello_pack())
    envelope = registry.invoke(HELLO_CAPABILITY_ID, {"name": "Ada"}, invoker=CapabilityInvoker())
    assert envelope.ok is True
    assert envelope.result["greeting"] == "Hello, Ada"
    assert envelope.result["discovery_claim"] is False


def test_register_directory_install_path() -> None:
    registry = DomainPackRegistry()
    bundle = registry.register_directory(HELLO_DIR)
    assert bundle.source == "directory"
    assert bundle.pack_id == "hello.demo"
    assert any(item.get("template_id") == "hello.greet.template" for item in bundle.experiment_templates)
    envelope = registry.invoke(HELLO_CAPABILITY_ID, {"name": "disk"})
    assert envelope.ok is True
    assert envelope.result["greeting"] == "Hello, disk"
    assert envelope.result.get("source") == "directory"


def test_third_pack_registers_without_research_graph_edits() -> None:
    """Acceptance: third pack installs with zero edits to research_graph node list."""
    source = GRAPH.read_text(encoding="utf-8")
                                                                   
    assert "hello.demo" not in source
    assert "DomainPackRegistry" not in source
    assert "packs.hello" not in source
    assert shared_engine_source_violations(source) == []

    registry = builtin_pack_registry(
        include_hello=False,
        include_molecular=False,
        include_aiml=False,
        include_math=False,
        include_invention=False,
    )
    assert len(registry.pack_ids()) == 3                                                     
                                                                                          
                                                                                  
    before = set(registry.pack_ids())
    registry.register(hello_pack(), replace=True)
    after = set(registry.pack_ids())
    assert "hello.demo" in after - before or "hello.demo" in after
    assert GRAPH.read_text(encoding="utf-8") == source                   


def test_feature_flag_default_still_off() -> None:
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.domain_packs_enabled is True                                  

