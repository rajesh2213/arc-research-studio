""": Mathematics pack — C1 widen, SymPy bridge, dims, counterexamples, IV."""

from __future__ import annotations

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from packs.math.catalog import list_relations
from packs.math.check import check_relation
from packs.math.counterexamples import search_counterexamples
from packs.math.dimensions_check import check_dimensions
from packs.math.equations import validate_equation_document
from packs.math.pack import CHECK_ID, INVESTIGATE_ID, mathematics_pack
from packs.math.sympy_bridge import bridge_status, sympy_available
from packs.math.templates import math_relation_l1_specification
from packs.math.workflow import investigate_math_relation
from packs.registry import DomainPackRegistry, builtin_pack_registry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_sympy_bridge_behind_manifest() -> None:
    status = bridge_status(prefer_sympy=True)
    assert status["bridge_id"] == "math.sympy_bridge"
    assert status["uses_string_parser"] is False
    assert status["general_cas"] is False
    assert sympy_available() is True
    assert status["enabled"] is True
    disabled = bridge_status(prefer_sympy=False)
    assert disabled["enabled"] is False


def test_catalog_has_algebra_and_dimension_controls() -> None:
    ids = {item["relation_id"] for item in list_relations()}
    assert ids >= {"binomial_square", "distance_velocity_time", "false_mass_time_sum"}


def test_dimensional_check_and_negative_control() -> None:
    ok = check_dimensions(
        "v * t = d",
        variables=[
            {"name": "v", "dimension": "velocity"},
            {"name": "t", "dimension": "time"},
            {"name": "d", "dimension": "length"},
        ],
    )
    assert ok["ok"] is True
    assert ok["valid"] is True
    assert ok["scientific_correctness_claimed"] is False

    bad = check_dimensions(
        "m + t = m",
        variables=[{"name": "m", "dimension": "mass"}, {"name": "t", "dimension": "time"}],
    )
    assert bad["ok"] is True
    assert bad["valid"] is False
    assert bad["error"] == "incompatible_dimensions"


def test_counterexample_hook_finds_false_equation() -> None:
    found = search_counterexamples(
        "x = x + 1",
        variables=[{"name": "x", "dimension": "dimensionless", "lower": 0.0, "upper": 2.0}],
        sample_count=3,
    )
    assert found["ok"] is True
    assert found["status"] == "counterexample_found"
    assert found["proves_identity"] is False
    assert found["counterexample"]["residual"] >= 1.0 - 1e-9


def test_identity_check_uses_tools_and_seals_equation() -> None:
    result = check_relation(
        {
            "equation": "(x + y)^2 = x^2 + 2*x*y + y^2",
            "prefer_sympy": True,
            "sample_count": 3,
        }
    )
    assert result["ok"] is True
    assert result["passed"] is True
    assert result["discovery_claim"] is False
    assert result["proof_claimed"] is False
    assert "science.expressions.parse_expression" in result["tools_used"]
    assert result["symbolic"]["difference_is_zero"] is True
    assert result["dimensional"]["valid"] is True
    assert result["counterexamples"]["status"] == "no_counterexample_found_within_scope"
    assert result["bridge"]["enabled"] is True
    render = validate_equation_document(result["document"])
    assert render["renderable"] is True
    assert render["renderer_id"] == "math.equation"
    assert result["document"]["representation"] == "equation"


def test_scenario_user_relation_to_predictions_to_checks() -> None:
    result = investigate_math_relation(
        {
            "idea": "Check the binomial square identity (x+y)^2",
            "prefer_sympy": True,
        }
    )
    assert result["ok"] is True
    assert result["discovery_claim"] is False
    assert result["proof_claimed"] is False
    assert result["formalisation"]["ok"] is True
    assert result["check"]["passed"] is True
    assert result["prediction_results"]
    assert any(row.get("held") is True for row in result["prediction_results"])
    assert result["iv_mechanical"]["ok"] is True
    assert result["iv_mechanical"]["outcome"]
    assert "agents.iv_math_method.verify_mathematical_formulation" in result["tools_used"]
    assert result["conclusion"]["status"] == "supported_within_scope"
    assert result["renderer"]["renderable"] is True


def test_physical_relation_and_failed_dimension_investigation() -> None:
    good = investigate_math_relation({"relation_id": "distance_velocity_time"})
    assert good["ok"] is True
    assert good["check"]["dimensional"]["valid"] is True

    bad = investigate_math_relation({"relation_id": "false_mass_time_sum"})
    assert bad["ok"] is True
    assert bad["check"]["passed"] is False
    assert bad["check"]["dimensional"]["valid"] is False
    assert bad["conclusion"]["status"] == "contradicted_or_failed_checks"
    assert bad["discovery_claim"] is False


def test_l1_template() -> None:
    spec = math_relation_l1_specification()
    assert spec["complete"] is True
    assert spec["execution_level"] == "L1"
    assert spec["operation"] == CHECK_ID
    assert spec["specification_fingerprint"]


def test_pack_registers_and_invokes_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "math:check_relation" not in source
    assert "mathematics.symbolic" not in source

    registry = DomainPackRegistry()
    bundle = registry.register(mathematics_pack())
    assert bundle.pack_id == "mathematics.symbolic"
    assert bundle.manifest.version == "1.0.0"
    assert bundle.manifest.extension_points["optional_bridge"]["id"] == "math.sympy_bridge"

    invoker = CapabilityInvoker()
    check = registry.invoke(
        CHECK_ID,
        {"equation": "x^2 - y^2 = (x - y)*(x + y)", "prefer_sympy": True},
        invoker=invoker,
    )
    assert check.ok is True
    assert check.result["passed"] is True

    idea = registry.invoke(
        INVESTIGATE_ID,
        {"idea": "difference of squares identity", "prefer_sympy": True},
        invoker=invoker,
    )
    assert idea.ok is True
    assert idea.result["ok"] is True
    assert idea.result["check"]["passed"] is True
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_registry_includes_math_pack() -> None:
    registry = builtin_pack_registry(include_hello=False, include_molecular=False, include_aiml=False)
    assert "mathematics.symbolic" in registry.pack_ids()
