""": Cross-domain composition + breakthrough invention workflow."""

from __future__ import annotations

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from packs.invention.cross_pack import demonstrate_conflict_priority, run_cross_pack_demo
from packs.invention.discovery_gate import may_advertise_discovery
from packs.invention.honesty import inventor_ui_bundle
from packs.invention.pack import CROSS_PACK_ID, INVENTION_ID, invention_workflow_pack
from packs.invention.workflow import run_breakthrough_invention
from packs.planner import plan_pack_composition, resolve_capability_binding
from packs.registry import DomainPackRegistry, builtin_pack_registry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_planner_composes_molecular_and_ml() -> None:
    registry = builtin_pack_registry(include_hello=False)
    plan = plan_pack_composition(
        {
            "idea": "Use molecular SMILES descriptors to train a tiny ML classifier",
            "pack_ids": ["chemistry.molecular", "aiml.lab"],
        },
        registry=registry,
    )
    assert plan["ok"] is True
    assert plan["grants_execution"] is False
    assert plan["discovery_claim"] is False
    composed = plan["composed"]
    assert "chemistry.molecular" in composed["pack_ids"]
    assert "aiml.lab" in composed["pack_ids"]
    assert "molecular" in composed["domains"] or "chemistry" in composed["domains"]
    assert "machine_learning" in composed["domains"] or "artificial_intelligence" in composed["domains"]


def test_conflict_priority_binding() -> None:
    demo = demonstrate_conflict_priority()
    assert demo["ok"] is True
    assert demo["conflicts"]
    assert demo["conflicts"][0]["code"] == "capability_id_conflict"
    assert demo["winner_matches"] is True
    assert demo["binding"]["winning_pack_id"] == "demo.pack_a"
                                        
    from packs.composition import compose_packs
    from packs.registry import DomainPackRegistry

    store = DomainPackRegistry()
                                                                                                
    flipped = demonstrate_conflict_priority(registry=store)
    composed = compose_packs(
        ["demo.pack_a", "demo.pack_b"],
        registry=store,
        priority=["demo.pack_b", "demo.pack_a"],
    )
    binding = resolve_capability_binding(composed, "demo:shared_capability", registry=store)
    assert binding["winning_pack_id"] == "demo.pack_b"
    assert flipped["ok"] is True


def test_discovery_advertising_forbidden_without_independence_fixture() -> None:
    refused = may_advertise_discovery(independence_evidence=None)
    assert refused["allowed"] is False
    assert refused["discovery_claim"] is False
    assert refused["code"] == "discovery_advertising_forbidden"

    still = may_advertise_discovery(
        independence_evidence={
            "independence_mechanism": "same_model_critique",
            "preregistration_fingerprint": "a" * 64,
            "held_out_evaluation_record": True,
            "owner_allows_discovery_advertising": True,
        }
    )
    assert still["allowed"] is False                                           

    allowed = may_advertise_discovery(
        independence_evidence={
            "independence_mechanism": "human_attestation",
            "preregistration_fingerprint": "b" * 64,
            "held_out_evaluation_record": True,
            "owner_allows_discovery_advertising": True,
        }
    )
    assert allowed["allowed"] is True


def test_inventor_ui_keeps_honesty_labels() -> None:
    ui = inventor_ui_bundle()
    assert ui["discovery_advertising_default"] is False
    assert "bold_idea" in ui["stages"]
    assert ui["stages"]["authorized_tests"]["honesty"]
    assert "discovery" in ui["banner"].lower()


def test_breakthrough_loop_preserves_lineage_and_honest_conclusion() -> None:
    result = run_breakthrough_invention(
        {
            "idea": "A bold new logistic classifier for synthetic blobs",
            "pack_ids": ["aiml.lab"],
            "execution_authorized": True,
            "experiment_budget": 1,
            "cost_mode": "economical",
            "ml_idea": "L2 logistic regression",
        }
    )
    assert result["ok"] is True
    assert result["discovery_claim"] is False
    assert result["breakthrough_proven"] is False
    assert result["novelty_claim"] is False
    assert result["discovery_advertising"]["allowed"] is False
    lineage = result["lineage"]
    stages = [node["stage"] for node in lineage["nodes"]]
    assert "bold_idea" in stages
    assert "formalize" in stages
    assert "prior_art" in stages
    assert "competing_hypotheses" in stages
    assert "falsifiers" in stages
    assert "authorized_tests" in stages
    assert "decide" in stages
    assert lineage["decision_history"]
    assert result["conclusion"]["discovery_claim"] is False
    assert result["authorized_tests"]["executed"] is True
    assert result["hypotheses"]
    assert result["falsifiers"]


def test_cross_pack_e2e_molecular_stats_ml() -> None:
    demo = run_cross_pack_demo(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "smiles": "CCO",
        }
    )
    assert demo["ok"] is True
    assert demo["multi_domain_project"] is True
    assert demo["discovery_claim"] is False
    assert demo["breakthrough_proven"] is False
    packs = set(demo["pack_ids"] or [])
    assert "chemistry.molecular" in packs
    assert "aiml.lab" in packs
    invention = demo["invention"]
    assert invention["ok"] is True
    executed_packs = {item["pack_id"] for item in invention["authorized_tests"]["results"]}
    assert "chemistry.molecular" in executed_packs
    assert "aiml.lab" in executed_packs
    assert "statistics.local_descriptive" in executed_packs
    assert invention["conclusion"]["status"] in {
        "insufficient_evidence",
        "partially_supported",
        "contradicted",
        "not_independently_verified",
    }


def test_pack_registers_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "invention:breakthrough_loop" not in source
    assert "invention.breakthrough" not in source

    registry = DomainPackRegistry()
                                                             
    full = builtin_pack_registry(include_hello=False)
    for pack_id in full.pack_ids():
        bundle = full.get(pack_id)
        if bundle is not None:
            registry.register(bundle, replace=True)

    assert "invention.breakthrough" in registry.pack_ids()
    invoker = CapabilityInvoker()
    loop = registry.invoke(
        INVENTION_ID,
        {
            "idea": "difference of squares as a math identity check",
            "pack_ids": ["mathematics.symbolic"],
            "relation_id": "difference_of_squares",
            "execution_authorized": True,
            "experiment_budget": 1,
        },
        invoker=invoker,
    )
    assert loop.ok is True
    assert loop.result["discovery_claim"] is False

    cross = registry.invoke(CROSS_PACK_ID, {"execution_authorized": True, "experiment_budget": 1}, invoker=invoker)
    assert cross.ok is True
    assert cross.result["multi_domain_project"] is True
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_registry_includes_invention_pack() -> None:
    registry = builtin_pack_registry(include_hello=False)
    assert "invention.breakthrough" in registry.pack_ids()
