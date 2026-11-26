"""— research-ops event kinds on the recorder."""

from __future__ import annotations

from pathlib import Path

from observability.events import OUTCOMES
from observability.recorder import RunEventRecorder
from persistence.workspace_store import open_workspace_store
from config.workspace import init_workspace


def test_live_ops_event_kinds_are_registered() -> None:
    for kind in (
        "search",
        "source_retrieve",
        "evidence_extract",
        "hypothesis",
        "experiment_queue",
        "experiment_progress",
        "token_burn",
    ):
        assert kind in OUTCOMES


def test_recorder_emits_search_and_token_burn(tmp_path: Path) -> None:
    store = open_workspace_store(init_workspace(tmp_path / "ws").root)
    try:
        service = store.persistence()
        service.begin_run(
            run_id="run-liveops00000001",
            question="Compare LoRA",
            configuration=service.run_configuration({}),
            stage="gather",
        )
        recorder = store.events("run-liveops00000001")
        assert isinstance(recorder, RunEventRecorder)
        recorder.search("completed", query="LoRA", hit_count=2, tool="search_papers")
        recorder.source_retrieve("completed", query="LoRA", source_count=2, tool="retrieve_evidence")
        recorder.evidence_extract("completed", span_count=2, tool="retrieve_evidence")
        recorder.hypothesis_event("proposed", hypothesis_id="hypothesis-001", subquestion="Compare LoRA")
        recorder.experiment_queue("blocked", reason="experiment_budget_zero", count=1)
        recorder.token_burn({"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
        kinds = [row["event_type"] for row in store.repository.list_events("run-liveops00000001")]
        assert "search" in kinds
        assert "source_retrieve" in kinds
        assert "evidence_extract" in kinds
        assert "hypothesis" in kinds
        assert "experiment_queue" in kinds
        assert "token_burn" in kinds
    finally:
        store.close()


def test_live_op_from_tool_maps_search_papers(tmp_path: Path) -> None:
    store = open_workspace_store(init_workspace(tmp_path / "ws").root)
    try:
        service = store.persistence()
        service.begin_run(
            run_id="run-liveops00000002",
            question="q",
            configuration=service.run_configuration({}),
            stage="gather",
        )
        recorder = store.events("run-liveops00000002")
        recorder.live_op_from_tool(
            "search_papers",
            outcome="succeeded",
            arguments={"query": "adapters"},
            result={"hits": [{"id": "1"}, {"id": "2"}]},
        )
        rows = [row for row in store.repository.list_events("run-liveops00000002") if row["event_type"] == "search"]
        assert len(rows) == 1
        assert rows[0]["status"] == "completed"
        assert rows[0]["payload"]["metadata"]["hit_count"] == 2
    finally:
        store.close()
