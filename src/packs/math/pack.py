"""Mathematics domain pack factory ()."""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.math.catalog import list_relations
from packs.math.check import check_relation
from packs.math.counterexamples import search_counterexamples
from packs.math.dimensions_check import check_dimensions
from packs.math.equations import RENDERER_ID
from packs.math.formalize import formalize_math_idea
from packs.math.sympy_bridge import BRIDGE_ID, bridge_status
from packs.math.templates import pack_experiment_templates
from packs.math.workflow import investigate_math_relation
from packs.registry import PackBundle
from science.bounded_capabilities import SYMBOLIC_ID, symbolic_manifest

CHECK_ID = "math:check_relation"
INVESTIGATE_ID = "math:investigate_relation"
FORMALIZE_ID = "math:formalize"
DIMENSIONS_ID = "math:dimensions"
COUNTEREX_ID = "math:counterexamples"
CATALOG_ID = "math:catalog"


def _capability(
    *,
    capability_id: str,
    title: str,
    summary: str,
    task_types: list[str],
) -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": capability_id,
            "version": "1.0.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "math_pack_request",
                    "description": "Equation / idea / check payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "math_pack_result",
                    "description": "Check, formalisation, or investigation bundle with sealed equation artifact.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [
                {"id": "c1_subset", "description": "Expressions must parse under the documented C1 subset."}
            ],
            "postconditions": [
                {
                    "id": "honesty_labelled",
                    "description": "Results refuse discovery/proof claims; tools used are listed.",
                }
            ],
            "evidence_kinds": ["mathematical", "software"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 0.2,
                "max_input_bytes": 65536,
                "max_output_bytes": 1048576,
            },
            "cost": {
                "max_model_calls": 0,
                "max_input_tokens": None,
                "max_output_tokens": None,
                "external_spend_usd": "0",
            },
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": [
                "C1 expression subset; optional SymPy bridge operates on AST-derived forms only.",
                "Not a general computer-algebra system or theorem prover.",
                "Sampled numeric checks are not universal proofs.",
                "Dimensional consistency is not scientific correctness.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def _check_handler(payload: Any) -> dict[str, Any]:
    return check_relation(payload if isinstance(payload, dict) else {})


def _investigate_handler(payload: Any) -> dict[str, Any]:
    return investigate_math_relation(payload if isinstance(payload, dict) else {})


def _formalize_handler(payload: Any) -> dict[str, Any]:
    return formalize_math_idea(payload if isinstance(payload, dict) else {})


def _dimensions_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    source = body.get("equation") or body.get("expression")
    if not isinstance(source, str):
        return {"ok": False, "error": "equation_or_expression_required", "scientific_correctness_claimed": False}
    return check_dimensions(source, variables=body.get("variables") if isinstance(body.get("variables"), list) else None)


def _counterex_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    equation = body.get("equation")
    if not isinstance(equation, str):
        return {"ok": False, "error": "equation_required", "proves_identity": False}
    return search_counterexamples(
        equation,
        variables=body.get("variables") if isinstance(body.get("variables"), list) else None,
        sample_count=int(body.get("sample_count") or 3),
    )


def _catalog_handler(_payload: Any) -> dict[str, Any]:
    return {
        "kind": "math_catalog",
        "relations": list_relations(),
        "bridge": bridge_status(prefer_sympy=True),
        "sympy_bridge_id": BRIDGE_ID,
        "r1_capability_id": SYMBOLIC_ID,
    }


def mathematics_pack() -> PackBundle:
    c1 = symbolic_manifest()
    check = _capability(
        capability_id=CHECK_ID,
        title="Mathematics relation check",
        summary="Widen C1: dimensional + optional SymPy AST simplify + numeric/counterexample hooks.",
        task_types=["verify_claim", "demo"],
    )
    investigate = _capability(
        capability_id=INVESTIGATE_ID,
        title="Mathematics relation investigation",
        summary="Idea/relation → formalise → predictions → tool checks + IV mechanical verification.",
        task_types=["investigate_idea", "verify_claim", "demo"],
    )
    formalize = _capability(
        capability_id=FORMALIZE_ID,
        title="Mathematics formalisation",
        summary="Turn a user idea or catalog relation into a checkable formulation.",
        task_types=["investigate_idea", "demo"],
    )
    dimensions = _capability(
        capability_id=DIMENSIONS_ID,
        title="Mathematics dimensional check",
        summary="Dimensional consistency for a C1 expression/equation (not scientific correctness).",
        task_types=["verify_claim"],
    )
    counterex = _capability(
        capability_id=COUNTEREX_ID,
        title="Mathematics counterexample search",
        summary="Bounded numeric counterexample search hook for equations.",
        task_types=["verify_claim", "demo"],
    )
    catalog = _capability(
        capability_id=CATALOG_ID,
        title="Mathematics relation catalog",
        summary="List pack relations and SymPy bridge status.",
        task_types=["demo"],
    )
    templates = pack_experiment_templates()
    bridge = bridge_status(prefer_sympy=True)
    manifest = validate_domain_pack_manifest(
        {
            "id": "mathematics.symbolic",
            "version": "1.0.0",
            "title": "Mathematics symbolic/numeric pack",
            "summary": (
                "Widen C1 mathematics with optional SymPy AST bridge, sealed equation artifacts, "
                "dimensional checks, counterexample hooks, and IV-integrated idea investigations."
            ),
            "domains": ["mathematics"],
            "task_types": ["verify_claim", "investigate_idea", "demo"],
            "capability_ids": [
                c1.id,
                check.id,
                investigate.id,
                formalize.id,
                dimensions.id,
                counterex.id,
                catalog.id,
            ],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": [RENDERER_ID],
            "execution_levels_supported": ["L1"],
            "known_limitations": [
                "C1 subset only; SymPy bridge does not accept arbitrary CAS strings.",
                "Not a theorem prover; sampled checks are not universal proofs.",
                "Dimensional consistency is not scientific correctness.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "r1_capability_id": c1.id,
                "pack_operations": [
                    CHECK_ID,
                    INVESTIGATE_ID,
                    FORMALIZE_ID,
                    DIMENSIONS_ID,
                    COUNTEREX_ID,
                    CATALOG_ID,
                ],
                "optional_bridge": {
                    "id": BRIDGE_ID,
                    "available": bridge["available"],
                    "enabled_by_default": True,
                    "uses_string_parser": False,
                    "general_cas": False,
                },
                "scenario": "User-supplied relation → predictions → numeric/symbolic checks",
                "ui_renderer": "ui/src/visualize.tsx#EquationView",
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[c1, check, investigate, formalize, dimensions, counterex, catalog],
        handlers={
            CHECK_ID: _check_handler,
            INVESTIGATE_ID: _investigate_handler,
            FORMALIZE_ID: _formalize_handler,
            DIMENSIONS_ID: _dimensions_handler,
            COUNTEREX_ID: _counterex_handler,
            CATALOG_ID: _catalog_handler,
        },
        experiment_templates=templates,
        source="builtin",
    )
