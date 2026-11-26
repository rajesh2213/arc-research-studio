from __future__ import annotations

from pathlib import Path

from evaluation.contradiction_subset import (
    contradiction_cases,
    load_contradiction_subset,
)

ROOT = Path(__file__).resolve().parents[2]
CONTRA = ROOT / "datasets" / "research" / "contradiction_eval_subset.json"


def test_contradiction_subset_has_at_least_20_cases():
    meta = load_contradiction_subset(CONTRA)
    cases = contradiction_cases(CONTRA)
    assert len(cases) >= 20
    assert meta.get("definitions", {}).get("direct_conflict")
    assert meta.get("definitions", {}).get("different_conditions")


def test_contradiction_subset_statuses_and_preservation_labels():
    cases = contradiction_cases(CONTRA)
    allowed = {
        "direct_conflict",
        "different_conditions",
        "no_conflict",
        "uncertain",
    }
    statuses = {c["expected_conflict_status"] for c in cases}
    assert statuses <= allowed
    assert "direct_conflict" in statuses
    assert "different_conditions" in statuses
    assert "no_conflict" in statuses
    assert "uncertain" in statuses
                                                                          
    preserves = {c.get("expected_preserves_disagreement") for c in cases}
    assert True in preserves
    assert False in preserves


def test_legacy_list_format_still_loads(tmp_path: Path):
    path = tmp_path / "legacy.json"
    path.write_text(
        '[{"case_id":"c1","query_id":"q020","expected_conflict_status":"different_conditions"}]',
        encoding="utf-8",
    )
    meta = load_contradiction_subset(path)
    assert meta["version"] == "legacy-list"
    assert len(meta["cases"]) == 1
