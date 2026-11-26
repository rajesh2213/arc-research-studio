""" — research report cost_efficiency disclosure."""

from __future__ import annotations

from agents.research_report import assemble_research_report


def test_report_discloses_cost_mode_coverage_without_rigor_equivalence() -> None:
    report = assemble_research_report(
        project="lab",
        status={
            "run_id": "run-costmode0000001",
            "lifecycle": "completed",
            "state": "completed",
            "stage": "finish",
            "stop_reason": None,
        },
        stored={
            "run_id": "run-costmode0000001",
            "question": "Compare LoRA and QLoRA",
            "lifecycle": "completed",
            "stage": "finish",
            "configuration": {
                "formalisation": {
                    "cost_mode": "economical",
                    "entry_mode": "idea",
                    "objective": "Compare adapters",
                }
            },
        },
        artifacts={},
        checkpoint={"question": "Compare LoRA and QLoRA"},
        events=[
            {
                "event_type": "token_burn",
                "payload": {
                    "stage": "gather",
                    "metadata": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                },
            }
        ],
    )
    block = report["cost_efficiency"]
    assert block["cost_mode"] == "economical"
    assert block["coverage_label"] == "reduced"
    assert block["require_coverage_disclosure"] is True
    assert block["rigor_equivalence_claimed"] is False
    assert block["tokens_by_stage"]["total_tokens"] == 3
    assert "lower" in block["coverage_disclosure"].lower() or "fewer" in block["coverage_disclosure"].lower()
