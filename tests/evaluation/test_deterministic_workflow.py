"""Scripted workflow cases. No API key and no corpus-quality claim."""

from evaluation.deterministic_workflow import run_deterministic_workflow_cases


def test_scripted_workflow_cases_cover_the_control_boundaries() -> None:
    report = run_deterministic_workflow_cases()

    assert report["live_model"] is False
    assert report["status"] == "completed"
    assert report["case_failures"] == []
    by_name = {row["case"]: row for row in report["cases"]}
    assert set(by_name) == {
        "answerable_with_evidence",
        "multi_paper",
        "insufficient_evidence",
        "empty_retrieval",
        "tool_failure",
        "invalid_evidence_reference",
        "synthesis_schema_failure",
        "maximum_gather_rounds",
    }
    assert by_name["answerable_with_evidence"]["schema_valid"] is True
    assert by_name["answerable_with_evidence"]["abstained"] is False
    assert by_name["insufficient_evidence"]["abstained"] is True
    assert by_name["empty_retrieval"]["error"] is None and by_name["empty_retrieval"]["abstained"] is True
    assert by_name["tool_failure"]["error"] == "Evidence gathering failed"
    assert by_name["tool_failure"]["leaked_exception"] is False
    assert by_name["invalid_evidence_reference"]["error"] == "Invalid evidence reference"
    assert by_name["synthesis_schema_failure"]["schema_valid"] is False
    assert by_name["maximum_gather_rounds"]["rounds"] == 2
    assert by_name["answerable_with_evidence"]["claim_groundedness"] is None
    assert "sk-" not in str(report)
