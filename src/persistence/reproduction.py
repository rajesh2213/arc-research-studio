"""Compare a saved manifest with a proposed reproduction request.

A configuration match does not mean the run was executed again. An output
comparison is recorded only when a caller reruns a registered operation.
"""

from __future__ import annotations

from typing import Any

from persistence.manifest import MANIFEST_SCHEMA_VERSION, RESUMABLE_STAGES, request_fingerprint, validate_manifest
from science.evaluation import evaluation_request_fingerprint
from science.operation_contract import computation_identity_problem
from persistence.models import RESEARCH_RUN_SCHEMA_VERSION, RESEARCH_WORKFLOW_VERSION
from persistence.repository import canonical_fingerprint, computation_content_fingerprint

REPRODUCIBLE_CONFIGURATION = "reproducible_configuration"
CONFIGURATION_MISMATCH = "configuration_mismatch"
INSUFFICIENT_METADATA = "insufficient_metadata"
ARTIFACT_INTEGRITY_FAILURE = "artifact_integrity_failure"
UNSUPPORTED_REPRODUCTION = "unsupported_reproduction"
REPRODUCED_COMPARISON = "reproduced_comparison"
LEGACY_REPORT = "legacy_report"
_REFERENCE_FIELDS = ("result_id", "request_id", "record_fingerprint", "inputs_fingerprint")

_COMPUTATION_FIELDS = (
    "question",
    "workflow_version",
    "research_schema_version",
    "experiment_execution_budget",
    "used_operations",
    "specification_fingerprints",
    "request_fingerprints",
    "refinement_policy",
)


def verify_reproduction(
    saved: dict[str, Any],
    proposed: dict[str, Any],
    *,
    scope: str,
    artifacts: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one structured outcome. Execution is not claimed here."""
    if scope not in {"computation", "full_research", "resume"}:
        return _outcome(UNSUPPORTED_REPRODUCTION, missing=["scope"])
    try:
        validate_manifest(saved)
    except Exception:
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["saved manifest"])
    saved_body = saved["manifest"]
    proposed_body = proposed.get("manifest") if isinstance(proposed.get("manifest"), dict) else proposed
    if not isinstance(proposed_body, dict):
        return _outcome(CONFIGURATION_MISMATCH, differences=["proposed manifest"])
    if (
        saved_body.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or proposed_body.get("schema_version", MANIFEST_SCHEMA_VERSION) != MANIFEST_SCHEMA_VERSION
        or saved_body.get("workflow_version") != RESEARCH_WORKFLOW_VERSION
        or proposed_body.get("workflow_version", RESEARCH_WORKFLOW_VERSION) != RESEARCH_WORKFLOW_VERSION
        or saved_body.get("research_schema_version") != RESEARCH_RUN_SCHEMA_VERSION
        or saved_body.get("checkpoint_schema_version") != 1
    ):
        return _outcome(UNSUPPORTED_REPRODUCTION, differences=["schema or workflow version"])
    stage = proposed_body.get("resumable_stage", saved_body.get("resumable_stage"))
    if scope == "resume" and stage not in RESUMABLE_STAGES:
        return _outcome(UNSUPPORTED_REPRODUCTION, differences=["resumable stage"])
    if artifacts is not None:
        problems = artifact_problems(saved_body, artifacts, checkpoint)
        if problems:
            return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=problems)
    if scope in {"computation", "full_research"}:
        listed = list(saved_body.get("incomplete_request_results") or [])
        incomplete = [f"request_inputs:{item}" for item in listed]
        if artifacts is not None:
            incomplete += [
                f"evaluation_request:{item}"
                for item in evaluations_without_request(saved_body, artifacts)
                if item not in listed
            ]
        missing = incomplete + (_missing_research_metadata(saved_body) if scope == "full_research" else [])
        if missing:
            return _outcome(INSUFFICIENT_METADATA, missing=missing)
    differences = _differences(saved_body, proposed_body)
    if differences:
        return _outcome(CONFIGURATION_MISMATCH, differences=differences)
    return _outcome(REPRODUCIBLE_CONFIGURATION)


def verify_cross_algorithm_reproduction(
    saved: dict[str, Any],
    report: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Rebuild a report's cross-algorithm comparison from the persisted records it references.

    The report fingerprint, the manifest and its artifacts, and each referenced record are
    checked in turn: resolved exactly once, stored fingerprint recomputed and covered by the
    manifest, whole-record fingerprint equal to the reference, operation identity and current
    version, identical inputs, independent audit, and a rerun of the registered operation on the
    report's request. The comparison is then rebuilt from those records and must equal the
    report's. Counts copied into the report are never used. A report whose entries carry no
    references is ``legacy_report``; nothing is inferred for it.
    """
    from science import independent_validation
    from science.operation_contract import CONTRACTS_BY_OPERATION
    from science.physics_workflow import cross_algorithm_section
    from science.registry import run_registered_computation

    if not isinstance(report, dict):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["report"])
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    if report.get("report_fingerprint") != canonical_fingerprint(body):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["report fingerprint"])
    section = report.get("cross_algorithm")
    if not isinstance(section, dict) or section.get("status") != "compared":
        return _outcome(UNSUPPORTED_REPRODUCTION, missing=["cross_algorithm"])
    entries = section.get("records")
    if not isinstance(entries, list) or len(entries) < 2 or not all(isinstance(entry, dict) for entry in entries):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["cross_algorithm records"])
    unbound = [
        f"artifact_reference:{entry.get('operation')}"
        for entry in entries
        if any(not isinstance(entry.get(field), str) for field in _REFERENCE_FIELDS)
    ]
    if unbound:
        return _outcome(LEGACY_REPORT, missing=unbound)
    configuration = verify_reproduction(saved, saved, scope="computation", artifacts=artifacts)
    if configuration["status"] != REPRODUCIBLE_CONFIGURATION:
        return configuration
    if len({entry["result_id"] for entry in entries}) != len(entries) or len({entry.get("operation") for entry in entries}) != len(entries):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["duplicate reference"])
    methods = report.get("methods") if isinstance(report.get("methods"), dict) else {}
    results = report.get("results") if isinstance(report.get("results"), dict) else {}
    planned = results.get("computation") if isinstance(results.get("computation"), dict) else {}
    request = methods.get("computation_request")
    if (
        not isinstance(request, dict)
        or entries[0].get("operation") != methods.get("operation")
        or entries[0]["result_id"] != planned.get("result_id")
    ):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["planned computation"])

    covered = set(saved["manifest"].get("result_fingerprints") or [])
    shared_inputs = canonical_fingerprint(section.get("inputs"))
    rows: dict[object, list[dict[str, Any]]] = {}
    for item in artifacts.get("computations") or []:
        if isinstance(item, dict):
            rows.setdefault(item.get("result_id"), []).append(item)
    records: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    problems: list[str] = []
    versions: list[str] = []
    for entry in entries:
        result_id, operation = entry["result_id"], entry.get("operation")
        contract = CONTRACTS_BY_OPERATION.get(operation) if isinstance(operation, str) else None
        found = rows.get(result_id) or []
        if contract is None or contract.domain != "computer_science":
            problems.append(f"operation:{result_id}")
            continue
        if len(found) != 1:
            problems.append(f"{'duplicate' if found else 'missing'}:{result_id}")
            continue
        row = found[0]
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if row.get("content_fingerprint") != computation_content_fingerprint(payload) or row.get("content_fingerprint") not in covered:
            problems.append(f"content:{result_id}")
            continue
        if canonical_fingerprint(payload) != entry["record_fingerprint"]:
            problems.append(f"record:{result_id}")
            continue
        if (
            computation_identity_problem(payload) is not None
            or row.get("operation") != operation
            or payload.get("operation") != operation
            or payload.get("result_id") != result_id
            or payload.get("request_id") != entry["request_id"]
        ):
            problems.append(f"identity:{result_id}")
            continue
        provenance = payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {}
        if provenance.get("simulator_version") != contract.simulator_version or entry.get("simulator_version") != contract.simulator_version:
            versions.append(f"operation_version:{result_id}")
            continue
        if canonical_fingerprint(payload.get("inputs")) != entry["inputs_fingerprint"] or entry["inputs_fingerprint"] != shared_inputs:
            problems.append(f"inputs:{result_id}")
            continue
        decision = getattr(independent_validation, contract.record_audit)(payload)
        if decision.get("status") != "matched":
            problems.append(f"audit:{result_id}")
            continue
        fresh = run_registered_computation(operation, dict(request)).model_dump(mode="json")
        fresh["operation"] = operation
        if canonical_fingerprint(fresh) != canonical_fingerprint(payload):
            problems.append(f"rerun:{result_id}")
            continue
        records.append((operation, payload, decision))
    if problems:
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=problems + versions)
    if versions:
        return _outcome(UNSUPPORTED_REPRODUCTION, differences=versions)
    rebuilt = cross_algorithm_section(records)
    if rebuilt.get("independent_check") != "matched" or canonical_fingerprint(rebuilt) != canonical_fingerprint(section):
        return _outcome(ARTIFACT_INTEGRITY_FAILURE, differences=["comparison"])
    return {
        **_outcome(REPRODUCED_COMPARISON),
        "execution_reproduced": True,
        "report_fingerprint": report["report_fingerprint"],
        "verified_results": [entry["result_id"] for entry in entries],
    }


def artifact_problems(
    manifest: dict[str, Any],
    artifacts: dict[str, Any],
    checkpoint: dict[str, Any] | None,
) -> list[str]:
    """Names of manifest references that are missing or have another fingerprint."""
    problems: list[str] = []
    stored_specs = {item.get("fingerprint") for item in artifacts.get("specifications") or []}
    for fingerprint in manifest.get("specification_fingerprints") or []:
        if fingerprint not in stored_specs:
            problems.append(f"specification:{fingerprint}")
    stored_results = {item.get("content_fingerprint") for item in artifacts.get("computations") or []}
    stored_results.update(item.get("result_fingerprint") for item in artifacts.get("evaluations") or [])
    for fingerprint in manifest.get("result_fingerprints") or []:
        if fingerprint not in stored_results:
            problems.append(f"result:{fingerprint}")
    if manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION:
        recorded = set(manifest.get("request_fingerprints") or [])
        covered = set(manifest.get("result_fingerprints") or [])
        for item in artifacts.get("computations") or []:
            if item.get("content_fingerprint") not in covered:
                continue
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
            if (
                computation_identity_problem(payload) is not None
                or item.get("operation") != payload.get("operation")
                or item.get("result_id") != payload.get("result_id")
            ):
                problems.append(f"identity:{item.get('result_id')}")
                continue
            fingerprint = request_fingerprint(item.get("payload"))
            if fingerprint is not None and fingerprint not in recorded:
                problems.append(f"request:{item.get('result_id')}")
        for item in artifacts.get("evaluations") or []:
            if item.get("result_fingerprint") not in covered:
                continue
            stored = item.get("request_fingerprint")
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
            fingerprint = evaluation_request_fingerprint(payload)
            if (
                not isinstance(stored, str)
                or stored not in recorded
                or payload.get("request_fingerprint") != stored
                or (fingerprint is not None and fingerprint != stored)
            ):
                problems.append(f"request:{item.get('result_id')}")
    if checkpoint is not None:
        if checkpoint.get("fingerprint") != manifest.get("checkpoint_fingerprint"):
            problems.append("checkpoint fingerprint")
        if checkpoint.get("checkpoint_id") != manifest.get("checkpoint_id"):
            problems.append("checkpoint id")
        if checkpoint.get("run_id") != manifest.get("run_id"):
            problems.append("checkpoint run")
    return problems


def evaluations_without_request(manifest: dict[str, Any], artifacts: dict[str, Any]) -> list[str]:
    """Result ids of covered evaluations that carry no recorded request.

    A deleted request and one never recorded look the same, so neither is
    treated as reproducible. The audit reports the same records as
    ``unverifiable`` with code ``missing_request``.
    """
    covered = set(manifest.get("result_fingerprints") or [])
    return sorted(
        str(item.get("result_id"))
        for item in artifacts.get("evaluations") or []
        if item.get("result_fingerprint") in covered and evaluation_request_fingerprint(item.get("payload")) is None
    )


def classify_computation_outcome(events: list[dict[str, Any]], fingerprint: str) -> str:
    """Distinguish a known result, an intent with no result, and no attempt."""
    intended = False
    completed = False
    for event in events:
        if event.get("fingerprint") != fingerprint and event.get("payload", {}).get("intent_fingerprint") != fingerprint:
            continue
        if event.get("event_type") == "computation_intent":
            intended = True
        if event.get("event_type") == "computation_result" and event.get("status") == "completed":
            completed = True
    if completed:
        return "completed"
    if intended:
        return "uncertain"
    return "not_run"


def output_fingerprint(result: dict[str, Any]) -> str:
    """Fingerprint the canonical computation output used for a rerun comparison."""
    return computation_content_fingerprint(result)


def _differences(saved: dict[str, Any], proposed: dict[str, Any]) -> list[str]:
    differences = []
    for field in _COMPUTATION_FIELDS:
        if field in proposed and proposed.get(field) != saved.get(field):
            differences.append(field)
    if "sampling" in proposed and not _same_optional(saved.get("sampling"), proposed.get("sampling")):
        differences.append("sampling")
    if "seeds" in proposed and not _same_optional(saved.get("seeds"), proposed.get("seeds")):
        differences.append("seeds")
    if "retrieval" in proposed and not _same_optional(saved.get("retrieval"), proposed.get("retrieval")):
        differences.append("retrieval")
    if "model" in proposed and not _same_optional(saved.get("model"), proposed.get("model")):
        differences.append("model")
    return differences


def _same_optional(saved: object, proposed: object) -> bool:
    if isinstance(saved, dict) and saved.get("status") == "unavailable":
        return isinstance(proposed, dict) and proposed.get("status") == "unavailable"
    return saved == proposed


def _missing_research_metadata(manifest: dict[str, Any]) -> list[str]:
    missing = []
    retrieval = manifest.get("retrieval")
    if not isinstance(retrieval, dict) or not _sha256(retrieval.get("corpus_sha256")):
        missing.append("corpus_sha256")
    model = manifest.get("model")
    if not isinstance(model, dict) or model.get("status") == "unavailable" or not model.get("identifier"):
        missing.append("model")
    return missing


def _sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _outcome(
    status: str,
    *,
    differences: list[str] | None = None,
    missing: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "execution_reproduced": False,
        "configuration_agreement_is_not_execution": True,
        "differences": differences or [],
        "missing": missing or [],
    }
