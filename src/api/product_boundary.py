"""Supported product surfaces for execution-class work.

This module is not an OS or interpreter security boundary. A same-process
Python import can still call ``develop_methods``, ``reproduce``, or a
registered computation helper directly. What it does define is the contract
for the local HTTP API and CLI: those product surfaces must not expose the
names below as routes or commands, and method development for a product run
must enter through ``run_method_stage`` (via the research graph), not through
a direct engine call.

Policy A still applies at the stage and registry gates that already evaluate
a live recorded decision. This catalog only keeps the product edge honest.
"""

from __future__ import annotations

                                                                             
                                                            
FORBIDDEN_EXECUTION_SEGMENTS: frozenset[str] = frozenset(
    {
        "develop_methods",
        "reproduce",
        "run_registered_computation",
        "verify_mathematics",
        "simulate_constant_acceleration",
        "simulate_constant_jerk",
        "simulate_projectile_motion",
        "simulate_simple_harmonic_motion",
        "count_sorting_comparisons",
        "count_heap_sort_comparisons",
        "generate_experiment_specification",
        "evaluate_experiment",
    }
)

METHOD_ENGINE_ENTRYPOINTS: frozenset[str] = frozenset({"develop_methods", "reproduce"})

SUPPORTED_METHOD_DEVELOPMENT_ENTRY = "agents.method_stage.run_method_stage"

PRODUCT_BOUNDARY_LIMITATIONS = (
    "HTTP and CLI refuse the forbidden segments as product endpoints.",
    "LocalApplication does not call develop_methods or reproduce.",
    "A direct Python import of develop_methods or reproduce still bypasses Policy A until an owner-approved protocol change guards those functions.",
    "d3_baseline.run_problem calls develop_methods for the held-out research path and is outside the product API.",
)
