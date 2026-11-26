"""Lineage store coverage for revise_hypothesis branch operations."""

from __future__ import annotations

from pathlib import Path

from contracts.interventions import INTERVENTION_INTENTS, stages_invalidated_by, stages_preserved_by
from lineage.store import LineageStore


def test_intervention_intents_cover_branch_ops() -> None:
    required = {
        "revise_hypothesis",
        "change_parameter",
        "focus_source",
        "request_experiment",
        "challenge_claim",
        "spawn_branch",
        "cancel_subtree",
        "answer_clarification",
        "replace_step",
        "skip_step",
        "insert_step",
        "reroute_to_registered_op",
        "downgrade_to_l1",
        "raise_budget",
        "revise_tail",
    }
    assert required <= INTERVENTION_INTENTS
    assert INTERVENTION_INTENTS <= required


def test_scenario6_revise_hypothesis_preserves_upstream(tmp_path: Path) -> None:
    store = LineageStore(tmp_path)
    run_id = "run-scenario6aaaaaa"
    store.seed_mid_run(
        run_id=run_id,
        completed_stages=["intake", "plan", "gather", "evidence", "hypothesis", "synthesis", "report"],
        label="mid-run investigate adapters",
    )

    result = store.apply_intervention(
        intent="revise_hypothesis",
        run_id=run_id,
        note="try a different hypothesis: adapters beat full fine-tunes under memory caps",
        payload={"hypothesis": "adapters beat full fine-tunes under memory caps"},
    )

    intervention = result["intervention"]
    assert intervention["kind"] == "intervention_applied"
    assert intervention["intent"] == "revise_hypothesis"
    assert "evidence" in intervention["preserved_stages"]
    assert "gather" in intervention["preserved_stages"]
    assert "hypothesis" in intervention["invalidated_stages"]
    assert "synthesis" in intervention["invalidated_stages"]
    assert "report" in intervention["invalidated_stages"]
    assert result["branch"] is not None
    assert result["branch"]["parent_id"] == result["parent_branch"]["branch_id"]
    assert result["branch"]["supersedes"] == result["parent_branch"]["branch_id"]
    assert "preserved" in intervention["explanation"].lower() or "invalidated" in intervention["explanation"].lower()

    # Child branch reuses valid upstream nodes only.
    child_id = result["branch"]["branch_id"]
    child_nodes = [n for n in result["lineage"]["nodes"] if n["branch_id"] == child_id]
    child_stages = {n["stage"] for n in child_nodes}
    assert "evidence" in child_stages
    assert "hypothesis" not in child_stages


def test_spawn_branch_does_not_invalidate_parent(tmp_path: Path) -> None:
    store = LineageStore(tmp_path)
    run_id = "run-branchparent0001"
    store.seed_mid_run(run_id=run_id, completed_stages=["intake", "plan", "gather", "evidence", "hypothesis"])
    before = store.snapshot()
    valid_before = [n for n in before["nodes"] if n["status"] == "valid"]
    result = store.apply_intervention(intent="spawn_branch", run_id=run_id, note="explore alternate method")
    after = result["lineage"]
    valid_after_parent = [
        n for n in after["nodes"] if n["branch_id"] == result["parent_branch"]["branch_id"] and n["status"] == "valid"
    ]
    assert len(valid_after_parent) == len(valid_before)
    assert result["branch"]["parent_id"] == result["parent_branch"]["branch_id"]


def test_stage_helpers_match_revise_hypothesis() -> None:
    assert "hypothesis" in stages_invalidated_by("revise_hypothesis")
    assert "evidence" in stages_preserved_by("revise_hypothesis")
    assert stages_invalidated_by("request_experiment") == []
