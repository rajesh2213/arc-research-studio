""": CS algorithms research pack — harness, idea path, Scenario 4."""

from __future__ import annotations

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from observability.recorder import MemoryEventSink, RunEventRecorder
from packs.cs.animation import insertion_sort_steps
from packs.cs.baselines import list_baselines
from packs.cs.complexity import complexity_notes
from packs.cs.harness import run_algorithm_benchmarks
from packs.cs.idea_workflow import investigate_algorithm_idea
from packs.cs.pack import BENCHMARK_CAPABILITY_ID, IDEA_CAPABILITY_ID, cs_algorithms_pack
from packs.cs.templates import algorithm_comparison_l1_specification
from packs.registry import DomainPackRegistry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_baseline_library_and_complexity_notes() -> None:
    baselines = list_baselines()
    assert {item["baseline_id"] for item in baselines} >= {"insertion_sort", "merge_sort", "heap_sort"}
    notes = complexity_notes()
    assert all(item["available"] for item in notes)
    assert any("Wall-clock" in line or "wall" in line.lower() for item in notes for line in item["honesty"])


def test_benchmark_harness_real_counts_not_prose() -> None:
    sink = MemoryEventSink()
    recorder = RunEventRecorder(sink, "run-csbench00001")
    report = run_algorithm_benchmarks(
        {"sizes": [8, 16], "family": "reversed", "include_animation": True, "request_id": "bench-test01"},
        events=recorder,
    )
    assert report["executed"] is True
    assert report["prose_only"] is False
    assert report["discovery_claim"] is False
    rows = [row for row in report["rows"] if row.get("executed")]
    assert len(rows) >= 6                         
    assert all(isinstance(row.get("comparison_count"), int) and row["comparison_count"] >= 0 for row in rows)
    assert all(isinstance(row.get("elapsed_ms"), float) for row in rows)
                                                                                             
    insertion_8 = next(row for row in rows if row["baseline_id"] == "insertion_sort" and row["n"] == 8)
    merge_8 = next(row for row in rows if row["baseline_id"] == "merge_sort" and row["n"] == 8)
    assert insertion_8["comparison_count"] > merge_8["comparison_count"]
    assert any(item.get("available") for item in report["animations"])
    kinds = {payload["kind"] for _, payload in sink.events}
    assert "experiment_progress" in kinds
    outcomes = {payload["outcome"] for _, payload in sink.events if payload["kind"] == "experiment_progress"}
    assert "started" in outcomes and "completed" in outcomes


def test_step_animation_for_small_inputs() -> None:
    anim = insertion_sort_steps([3, 2, 1, 0])
    assert anim["available"] is True
    assert anim["comparison_count"] == 6                                      
    assert anim["renderer_id"] == "cs.sort_step_replay"
    assert anim["frames"]
    refused = insertion_sort_steps(list(range(20)))
    assert refused["available"] is False


def test_l1_experiment_template() -> None:
    spec = algorithm_comparison_l1_specification(sizes=[8, 16])
    assert spec["complete"] is True
    assert spec["execution_level"] == "L1"
    assert spec["operation"] == BENCHMARK_CAPABILITY_ID
    assert spec["specification_fingerprint"]


def test_idea_mode_scenario_4_merge_sort() -> None:
    result = investigate_algorithm_idea(
        "I propose using merge sort instead of insertion sort on reversed arrays",
        sizes=[8, 16],
        family="reversed",
        include_animation=True,
    )
    assert result["ok"] is True
    assert result["entry_mode"] == "idea"
    assert result["discovery_claim"] is False
    assert result["prior_art"]
    assert any(item.get("baseline_id") == "merge_sort" for item in result["prior_art"])
    assert result["complexity_notes"]
    assert result["benchmarks"]["executed"] is True
    assert result["benchmarks"]["prose_only"] is False
    conclusion = result["conclusion"]
    assert conclusion["discovery_claim"] is False
    assert conclusion["status"] in {
        "rediscovery_or_baseline_match",
        "known_unregistered",
        "benchmarks_only",
        "insufficient_prior_art",
    }
    assert conclusion["status"] == "rediscovery_or_baseline_match"


def test_pack_registers_and_invokes_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "cs:algorithm_benchmark" not in source
    assert "investigate_algorithm_idea" not in source

    registry = DomainPackRegistry()
    bundle = registry.register(cs_algorithms_pack())
    assert bundle.pack_id == "cs.algorithms"
    assert bundle.manifest.version == "1.1.0"
    assert BENCHMARK_CAPABILITY_ID in bundle.handlers
    assert IDEA_CAPABILITY_ID in bundle.handlers

    invoker = CapabilityInvoker()
    bench = registry.invoke(BENCHMARK_CAPABILITY_ID, {"sizes": [8], "family": "sorted"}, invoker=invoker)
    assert bench.ok is True
    assert bench.result["executed"] is True

    idea = registry.invoke(
        IDEA_CAPABILITY_ID,
        {"idea": "heap sort for in-place sorting", "sizes": [8], "include_animation": False},
        invoker=invoker,
    )
    assert idea.ok is True
    assert idea.result["ok"] is True
    assert idea.result["benchmarks"]["executed"] is True
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_algorithm_pack_is_cs_pack() -> None:
    from packs.builtin.algorithm import algorithm_pack

    pack = algorithm_pack()
    assert pack.pack_id == "cs.algorithms"
    assert "cs.algorithm_comparison.l1" in pack.manifest.experiment_template_ids
