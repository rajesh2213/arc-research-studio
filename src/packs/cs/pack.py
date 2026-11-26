"""CS algorithms domain pack factory ()."""

from __future__ import annotations

from typing import Any

from capabilities.builtins import algorithm_manifest
from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.cs.harness import run_algorithm_benchmarks
from packs.cs.idea_workflow import investigate_algorithm_idea
from packs.cs.templates import pack_experiment_templates
from packs.registry import PackBundle

BENCHMARK_CAPABILITY_ID = "cs:algorithm_benchmark"
IDEA_CAPABILITY_ID = "cs:investigate_algorithm_idea"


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
            "version": "1.1.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "cs_pack_request",
                    "description": "Benchmark or idea-investigation payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "cs_pack_result",
                    "description": "Benchmark report or idea investigation bundle.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [
                {"id": "registered_baselines", "description": "Only pack baseline implementations run."}
            ],
            "postconditions": [
                {"id": "counts_recorded", "description": "Comparison counts are recorded when benchmarks run."}
            ],
            "evidence_kinds": ["software", "mathematical"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 0.5,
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
                "Fixed registered sorting baselines only; no user code execution.",
                "Wall-clock timings are observational and do not prove asymptotic complexity.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def _benchmark_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    return run_algorithm_benchmarks(body)


def _idea_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    idea = body.get("idea") if isinstance(body.get("idea"), str) else body.get("question")
    if not isinstance(idea, str):
        return {"ok": False, "error": "idea string required", "discovery_claim": False}
    return investigate_algorithm_idea(
        idea,
        sizes=body.get("sizes") if isinstance(body.get("sizes"), list) else None,
        family=str(body.get("family") or "reversed"),
        connector_hits=body.get("connector_hits") if isinstance(body.get("connector_hits"), list) else None,
        include_animation=bool(body.get("include_animation", True)),
    )


def cs_algorithms_pack() -> PackBundle:
    sorting = algorithm_manifest()
    benchmark = _capability(
        capability_id=BENCHMARK_CAPABILITY_ID,
        title="CS algorithm benchmark harness",
        summary="Timed/count benchmarks over registered sorting baselines with optional step animation.",
        task_types=["benchmark", "verify_claim"],
    )
    idea = _capability(
        capability_id=IDEA_CAPABILITY_ID,
        title="CS algorithm idea investigation",
        summary="Idea → local prior art → complexity notes → benchmarks → qualified conclusion.",
        task_types=["investigate_idea", "benchmark", "demo"],
    )
    templates = pack_experiment_templates()
    manifest = validate_domain_pack_manifest(
        {
            "id": "cs.algorithms",
            "version": "1.1.0",
            "title": "CS algorithms research pack",
            "summary": (
                "Interactive CS algorithm research: baseline library, complexity notes, "
                "L1 comparison templates, benchmark harness, step animation, and idea-mode workflow."
            ),
            "domains": ["computer_science"],
            "task_types": ["verify_claim", "benchmark", "investigate_idea", "demo"],
            "capability_ids": [sorting.id, benchmark.id, idea.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": ["cs.comparison_bars", "cs.sort_step_replay"],
            "execution_levels_supported": ["L1"],
            "known_limitations": [
                "Registered sorting baselines only; not a general algorithm search or code sandbox.",
                "Prior art defaults to pack-local catalog unless connector hits are supplied (owner decision for live).",
                "Timings are observational; comparison counts are primary evidence.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "r1_capability_id": sorting.id,
                "registered_operations": [
                    "count_sorting_comparisons",
                    "count_heap_sort_comparisons",
                ],
                "pack_operations": [BENCHMARK_CAPABILITY_ID, IDEA_CAPABILITY_ID],
                "scenario": "Scenario 4 — New CS algorithm",
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[sorting, benchmark, idea],
        handlers={
            BENCHMARK_CAPABILITY_ID: _benchmark_handler,
            IDEA_CAPABILITY_ID: _idea_handler,
        },
        experiment_templates=templates,
        source="builtin",
    )
