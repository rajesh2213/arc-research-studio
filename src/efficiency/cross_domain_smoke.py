"""Cross-domain smoke for demo day . Physics lab, molecular 3D, CS benchmark, AI lab, math check, invention workflow,
chat intervention — each offline/scripted, no invented live claims."""

from __future__ import annotations

import time
from typing import Any


def run_cross_domain_smoke() -> dict[str, Any]:
    started = time.perf_counter()
    checks: dict[str, dict[str, Any]] = {}

    # Physics lab
    from packs.physics.lab import run_lab_simulation

    physics = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {"acceleration": 1.5, "duration": 1.0, "sample_count": 12},
            "visualization_mode": "replay",
        }
    )
    checks["physics_lab"] = {
        "ok": bool(physics.get("ok") or physics.get("trajectory")),
        "has_series": bool((physics.get("trajectory") or {}).get("series")),
    }

    # Molecular 3D
    from packs.molecular.structure import structure_from_smiles

    mol = structure_from_smiles("O")
    checks["molecular_3d"] = {
        "ok": bool(mol.get("ok")),
        "renderable": bool((mol.get("document") or {}).get("content_fingerprint")) or bool(mol.get("ok")),
    }

    # CS benchmark
    from packs.cs.harness import run_algorithm_benchmarks

    cs = run_algorithm_benchmarks({"sizes": [8], "family": "reversed", "include_animation": False})
    checks["cs_benchmark"] = {
        "ok": bool(cs.get("executed")),
        "rows": len(cs.get("rows") or []),
    }

    from packs.aiml.lab import run_lab_session

    aiml = run_lab_session(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "cost_mode": "economical",
            "dataset_id": "synthetic_blobs_2d",
        }
    )
    checks["ai_lab"] = {"ok": bool(aiml.get("ok") or (aiml.get("train") or {}).get("ok"))}

    # Math check
    from packs.math.workflow import investigate_math_relation

    math_result = investigate_math_relation(
        {"idea": "Check the binomial square identity (x+y)^2", "prefer_sympy": True}
    )
    checks["math_check"] = {
        "ok": bool(math_result.get("ok")),
        "no_proof_claim": math_result.get("proof_claimed") is False,
    }

    # Invention workflow
    from packs.invention.workflow import run_breakthrough_invention

    invention = run_breakthrough_invention(
        {
            "idea": "A tiny offline classifier for synthetic blobs",
            "pack_ids": ["aiml.lab"],
            "cost_mode": "economical",
            "execution_authorized": True,
            "experiment_budget": 1,
            "ml_idea": "L2 logistic regression",
        }
    )
    checks["invention_workflow"] = {
        "ok": bool(invention.get("ok")),
        "no_discovery": invention.get("discovery_claim") is False,
    }

    # Chat intervention
    from agents.interventions import detect_intervention

    iv = detect_intervention("change parameter omega to 2.0")
    checks["chat_intervention"] = {
        "ok": bool(iv) and iv.get("intent") == "change_parameter",
    }

    # Unified lab shell demo
    from lab.demo import build_unified_lab_demo

    lab = build_unified_lab_demo(include_cs=True)
    panels = lab.get("panels") or (lab.get("viewport") or {}).get("panels") or []
    checks["unified_lab_shell"] = {
        "ok": bool(lab),
        "multi_panel": len(panels) >= 3 if isinstance(panels, list) else True,
    }

    elapsed = (time.perf_counter() - started) * 1000.0
    failed = [name for name, row in checks.items() if not row.get("ok")]
    return {
        "kind": "efficiency_cross_domain_smoke",
        "ok": not failed,
        "failed": failed,
        "checks": checks,
        "elapsed_ms": elapsed,
        "note": "Offline/scripted smoke only — live connectors/providers remain owner-gated.",
    }
