"""D2.5: every record behind a cross-algorithm comparison is persisted, referenced, and reproduced.

A comparison entry names its record by result id, request id, a fingerprint of the
whole record, and a fingerprint of its inputs. Reproduction resolves each reference
in the run's stored artifacts, rechecks the stored and manifest fingerprints, audits
and reruns each record, and rebuilds the comparison from those records; the counts
copied into the report are never used. Insertion and merge counts share one
``count_sorting_comparisons`` record, so a comparison references two records.

Hand values (n = 8, m = 8, r = 3): heap 27, insertion 12, merge 15. These are
software-contract checks, not runtime measurements or empirical evidence.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pytest

import science.operation_contract as operation_contract
from persistence.manifest import build_run_manifest
from persistence.repository import computation_content_fingerprint
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    LEGACY_REPORT,
    REPRODUCED_COMPARISON,
    UNSUPPORTED_REPRODUCTION,
    verify_cross_algorithm_reproduction,
)
from science.independent_validation import canonical_fingerprint
from test_heap_sort_comparisons import _HEAP, _SORT, _heap_hypothesis, _heap_plan, _sorting_record
from test_sorting_comparisons import _RUN, _computation_plan, _graph_service, _outputs, _run


def _persisted(monkeypatch: pytest.MonkeyPatch, heap: bool = True) -> tuple[Any, dict[str, Any]]:
    service = _graph_service()
    outputs = _outputs(_heap_hypothesis(), _heap_plan()) if heap else _outputs(None, _computation_plan())
    result, _ = _run(monkeypatch, outputs, persistence=service, run_id=_RUN)
    assert result["error"] is None and result["status"] == "completed"
    return service, result["research_report"]


def _stored(service: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    return service.repository.get_manifest(_RUN), service.repository.list_artifacts(_RUN)


def _resigned(report: dict[str, Any]) -> dict[str, Any]:
    """Re-fingerprint an edited report, so only the artifact checks can catch the edit."""
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    return {**body, "report_fingerprint": canonical_fingerprint(body)}


def _row(artifacts: dict[str, Any], operation: str) -> dict[str, Any]:
    [row] = [item for item in artifacts["computations"] if item["operation"] == operation]
    return row


def _remanifested(manifest: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    body = manifest["manifest"]
    return build_run_manifest(
        run_id=_RUN,
        question=body["question"],
        configuration=body["configuration"],
        refinement_policy=body["refinement_policy"],
        artifacts=artifacts,
    )


def _forged(manifest: dict[str, Any], artifacts: dict[str, Any], report: dict[str, Any], operation: str, edit) -> tuple:
    """Edit one stored record and rewrite every fingerprint that covers it: the row, the manifest,
    the report's reference, and the report fingerprint. Only the audit, rerun, and rebuild remain."""
    artifacts, report = copy.deepcopy(artifacts), copy.deepcopy(report)
    row = _row(artifacts, operation)
    edit(row["payload"])
    row["content_fingerprint"] = computation_content_fingerprint(row["payload"])
    for entry in report["cross_algorithm"]["records"]:
        if entry["operation"] == operation:
            entry["record_fingerprint"] = canonical_fingerprint(row["payload"])
            entry["inputs_fingerprint"] = canonical_fingerprint(row["payload"].get("inputs"))
            entry["simulator_version"] = row["payload"]["provenance"]["simulator_version"]
    return _remanifested(manifest, artifacts), artifacts, _resigned(report)


                                                                                                          


@pytest.mark.parametrize(("heap", "order"), [(True, [_HEAP, _SORT]), (False, [_SORT, _HEAP])])
def test_graph_persists_each_compared_record_and_reproduces_the_comparison(
    monkeypatch: pytest.MonkeyPatch, heap: bool, order: list[str]
) -> None:
    service, report = _persisted(monkeypatch, heap)
    manifest, artifacts = _stored(service)
    section = report["cross_algorithm"]
    assert section["status"] == "compared" and section["measures_runtime"] is False
    assert [entry["operation"] for entry in section["records"]] == order
    covered = set(manifest["manifest"]["result_fingerprints"])
    for entry in section["records"]:
        row = _row(artifacts, entry["operation"])
        payload = row["payload"]
        assert row["result_id"] == entry["result_id"] and payload["request_id"] == entry["request_id"]
        assert canonical_fingerprint(payload) == entry["record_fingerprint"]
        assert canonical_fingerprint(payload["inputs"]) == entry["inputs_fingerprint"] == canonical_fingerprint(section["inputs"])
        assert row["content_fingerprint"] == computation_content_fingerprint(payload) and row["content_fingerprint"] in covered
        assert entry["simulator_version"] == payload["provenance"]["simulator_version"] and entry["audit"] == "matched"
    assert {item["name"] for item in manifest["manifest"]["registered_operations"] if item.get("invoked")} >= {_HEAP, _SORT}

    outcome = service.reproduce_cross_algorithm(_RUN, report)
    assert outcome["status"] == REPRODUCED_COMPARISON and outcome["execution_reproduced"] is True
    assert outcome["differences"] == [] and outcome["missing"] == []
    assert outcome["verified_results"] == [entry["result_id"] for entry in section["records"]]
    [event] = [item for item in service.repository.list_events(_RUN) if item["event_id"] == outcome["event_id"]]
    assert event["event_type"] == "reproduction_rerun" and event["status"] == "matched"
    assert event["fingerprint"] == report["report_fingerprint"]
    assert event["payload"]["operation"] == "cross_algorithm_comparison"


def test_sorted_baseline_evaluation_stays_separate_from_the_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    _, artifacts = _stored(service)
    [evaluation] = artifacts["evaluations"]
    assert evaluation["payload"]["result_id"] == report["results"]["evaluation"]["result_id"]
    assert "baseline" not in report["cross_algorithm"] and "comparisons" not in report["cross_algorithm"]
    assert report["cross_algorithm"]["counts"] == {"heap_sort_comparisons": 27, "insertion_sort_comparisons": 12, "merge_sort_comparisons": 15}


def test_unpersisted_runs_still_report_the_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(_heap_hypothesis(), _heap_plan()))
    assert result["research_report"]["cross_algorithm"]["status"] == "compared"
    assert "cross_algorithm_results" not in result


                                                                            


def test_copied_counts_in_the_report_are_not_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    edited = copy.deepcopy(report)
    edited["cross_algorithm"]["counts"]["insertion_sort_comparisons"] = 13
    edited["cross_algorithm"]["differences"][0]["difference"] = 14
    unsigned = verify_cross_algorithm_reproduction(manifest, edited, artifacts)
    assert (unsigned["status"], unsigned["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["report fingerprint"])
    signed = verify_cross_algorithm_reproduction(manifest, _resigned(edited), artifacts)
    assert (signed["status"], signed["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["comparison"])
    assert signed["execution_reproduced"] is False


def test_tampered_individual_record_fails_even_with_the_report_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    tampered = copy.deepcopy(artifacts)
    row = _row(tampered, _SORT)
    row["payload"]["counts"]["insertion_sort_comparisons"] = 13
    outcome = verify_cross_algorithm_reproduction(manifest, report, tampered)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, [f"content:{row['result_id']}"])


@pytest.mark.parametrize(
    ("operation", "edit", "prefix"),
    [
        (_SORT, lambda p: p["counts"].update(insertion_sort_comparisons=13), "audit"),
        (_HEAP, lambda p: p["counts"].update(heap_extraction_comparisons=18, heap_sort_comparisons=28), "audit"),
        (_SORT, lambda p: p["provenance"].update(cost_model="key_and_index_comparisons"), "audit"),
        (_HEAP, lambda p: p["provenance"].update(counted_comparisons="every comparison"), "audit"),
        (_SORT, lambda p: p["inputs"]["run_length"].update(value=4), "inputs"),
        (_HEAP, lambda p: p.update(request_id="sim-other0001"), "identity"),
        (_SORT, lambda p: p.update(operation=_HEAP), "identity"),
    ],
)
def test_forged_records_with_every_fingerprint_rewritten_are_still_rejected(
    monkeypatch: pytest.MonkeyPatch, operation: str, edit, prefix: str
) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts, forged = _forged(*_stored(service), report, operation, edit)
    outcome = verify_cross_algorithm_reproduction(manifest, forged, artifacts)
    assert outcome["status"] != REPRODUCED_COMPARISON and outcome["execution_reproduced"] is False
    result_id = _row(artifacts, operation)["result_id"]
    assert outcome["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert outcome["differences"][0] in {f"{prefix}:{result_id}", f"identity:{result_id}"}
    if prefix != "identity":
        assert outcome["differences"] == [f"{prefix}:{result_id}"]


def test_a_rewritten_request_fails_the_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    edited = copy.deepcopy(report)
    edited["methods"]["computation_request"]["request_id"] = "sim-other0001"
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(edited), artifacts)
    ids = [entry["result_id"] for entry in report["cross_algorithm"]["records"]]
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, [f"rerun:{item}" for item in ids])


def test_reference_to_another_record_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    edited = copy.deepcopy(report)
    edited["cross_algorithm"]["records"][1]["record_fingerprint"] = canonical_fingerprint(_sorting_record(8, 8, 4))
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(edited), artifacts)
    sort_id = report["cross_algorithm"]["records"][1]["result_id"]
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, [f"record:{sort_id}"])


                                                                                                


def test_missing_records_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    sort_id = _row(artifacts, _SORT)["result_id"]
    without = copy.deepcopy(artifacts)
    without["computations"] = [item for item in without["computations"] if item["operation"] != _SORT]
    against_saved = verify_cross_algorithm_reproduction(manifest, report, without)
    assert against_saved["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert against_saved["differences"] == [f"result:{_row(artifacts, _SORT)['content_fingerprint']}"]
    against_rebuilt = verify_cross_algorithm_reproduction(_remanifested(manifest, without), report, without)
    assert (against_rebuilt["status"], against_rebuilt["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, [f"missing:{sort_id}"])


def test_duplicated_references_and_rows_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    edited = copy.deepcopy(report)
    edited["cross_algorithm"]["records"][1] = copy.deepcopy(edited["cross_algorithm"]["records"][0])
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(edited), artifacts)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["duplicate reference"])
    shared = copy.deepcopy(report)
    shared["cross_algorithm"]["records"][1]["result_id"] = shared["cross_algorithm"]["records"][0]["result_id"]
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(shared), artifacts)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["duplicate reference"])
    relabelled = copy.deepcopy(report)
    relabelled["cross_algorithm"]["records"][1]["operation"] = relabelled["cross_algorithm"]["records"][0]["operation"]
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(relabelled), artifacts)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["duplicate reference"])

    doubled = copy.deepcopy(artifacts)
    doubled["computations"].append(copy.deepcopy(_row(artifacts, _SORT)))
    outcome = verify_cross_algorithm_reproduction(manifest, report, doubled)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, [f"duplicate:{_row(artifacts, _SORT)['result_id']}"])


def test_reordered_entries_no_longer_match_the_planned_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    edited = copy.deepcopy(report)
    edited["cross_algorithm"]["records"].reverse()
    outcome = verify_cross_algorithm_reproduction(manifest, _resigned(edited), artifacts)
    assert (outcome["status"], outcome["differences"]) == (ARTIFACT_INTEGRITY_FAILURE, ["planned computation"])


                                                                                              


def test_a_changed_operation_version_is_not_reproduced(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    heap_id = _row(artifacts, _HEAP)["result_id"]
    newer = dataclasses.replace(operation_contract.CONTRACTS_BY_OPERATION[_HEAP], simulator_version="d2.9")
    monkeypatch.setitem(operation_contract.CONTRACTS_BY_OPERATION, _HEAP, newer)
    outcome = verify_cross_algorithm_reproduction(manifest, report, artifacts)
    assert (outcome["status"], outcome["differences"]) == (UNSUPPORTED_REPRODUCTION, [f"operation_version:{heap_id}"])
    assert outcome["execution_reproduced"] is False


def test_a_record_relabelled_with_another_version_is_not_reproduced(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts, forged = _forged(
        *_stored(service), report, _HEAP, lambda p: p["provenance"].update(simulator_version="d2.3")
    )
    outcome = verify_cross_algorithm_reproduction(manifest, forged, artifacts)
    assert (outcome["status"], outcome["differences"]) == (UNSUPPORTED_REPRODUCTION, [f"operation_version:{_row(artifacts, _HEAP)['result_id']}"])


def test_legacy_reports_without_references_are_reported_as_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    legacy = copy.deepcopy(report)
    for entry in legacy["cross_algorithm"]["records"]:
        for field in ("request_id", "record_fingerprint", "inputs_fingerprint"):
            entry.pop(field)
    outcome = service.reproduce_cross_algorithm(_RUN, _resigned(legacy))
    assert outcome["status"] == LEGACY_REPORT and outcome["execution_reproduced"] is False
    assert outcome["missing"] == [f"artifact_reference:{_HEAP}", f"artifact_reference:{_SORT}"]
    [event] = [item for item in service.repository.list_events(_RUN) if item["event_id"] == outcome["event_id"]]
    assert event["status"] == "differed" and event["fingerprint"] is None


def test_reports_without_a_comparison_are_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    service, report = _persisted(monkeypatch)
    manifest, artifacts = _stored(service)
    for section in (None, {**report["cross_algorithm"], "status": "refused"}):
        outcome = verify_cross_algorithm_reproduction(manifest, _resigned({**report, "cross_algorithm": section}), artifacts)
        assert (outcome["status"], outcome["missing"]) == (UNSUPPORTED_REPRODUCTION, ["cross_algorithm"])


                                                                                             


def test_stored_content_fingerprint_covers_counts_and_a_rerun_sees_changed_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _sorting_record(8, 8, 3)
    changed = copy.deepcopy(record)
    changed["counts"]["merge_sort_comparisons"] = 16
    assert computation_content_fingerprint(record) != computation_content_fingerprint(changed)
    no_counts = {key: value for key, value in record.items() if key != "counts"}
    earlier_fields = ("result_id", "request_id", "operation", "executed", "status", "errors", "samples", "numeric", "symbolic")
    assert computation_content_fingerprint(no_counts) == canonical_fingerprint({key: no_counts.get(key) for key in earlier_fields})

    service, _ = _persisted(monkeypatch)
    request = {"request_id": record["request_id"], "input_size": 8, "reversed_prefix": 8, "run_length": 3}
    assert service.compare_registered_rerun(_RUN, _SORT, request, record)["status"] == "outputs_match"
    assert service.compare_registered_rerun(_RUN, _SORT, request, changed)["status"] == "outputs_differ"
