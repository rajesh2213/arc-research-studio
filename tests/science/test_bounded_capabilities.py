"""CP-06: bounded symbolic maths, descriptive statistics, and table/chart artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from capabilities.builtins import register_builtins
from capabilities.invocation import CapabilityInvoker
from capabilities.registry import CapabilityRegistry
from capabilities.selection import select_capabilities, shared_engine_source_violations
from science.bounded_capabilities import (
    STATS_ID,
    SYMBOLIC_ID,
    TABULAR_ID,
    VERSION,
    bound_capability,
    invoke_bounded,
    run_descriptive_statistics,
    run_symbolic_mathematics,
    run_table_and_chart,
    statistics_manifest,
    symbolic_manifest,
    tabular_manifest,
)
from science.scientific_document import read_document, document_bytes


def _c1_request(**overrides: object) -> dict:
    payload: dict = {
        "request_id": "calc-cp06c10001",
        "equation": "v * t = d",
        "operations": ["equivalence", "numeric"],
        "variables": [
            {"name": "v", "dimension": "velocity", "unit": "m/s", "value": 2.0},
            {"name": "t", "dimension": "time", "unit": "s", "value": 3.0},
            {"name": "d", "dimension": "length", "unit": "m", "value": 6.0},
        ],
        "assumptions": ["Speed is constant."],
    }
    payload.update(overrides)
    return payload


def test_symbolic_mathematics_extends_c1_and_seals_an_equation_artifact() -> None:
    first = run_symbolic_mathematics({"request": _c1_request()})
    second = run_symbolic_mathematics({"request": _c1_request()})
    assert first == second
    assert first["status"] == "completed"
    assert first["check"]["passed"] is True
    document = first["document"]
    assert document["representation"] == "equation"
    assert document["evidence_class"] == "computed_representation"
    assert document["provenance"]["capability_id"] == SYMBOLIC_ID
    assert document["provenance"]["capability_version"] == VERSION
    assert "not a general computer-algebra system" in " ".join(document["limitations"]).lower()
    assert read_document(document_bytes(document))["content_fingerprint"] == document["content_fingerprint"]


def test_symbolic_mathematics_records_a_failed_check_without_claiming_discovery() -> None:
    result = run_symbolic_mathematics({"request": _c1_request(equation="v + t = d")})
    assert result["status"] == "failed"
    assert result["check"]["passed"] is False
    assert result["document"]["representation"] == "equation"


def test_descriptive_statistics_check_mean_and_refuse_malformed_input() -> None:
    payload = {"columns": ["x", "y"], "rows": [[1.0, 10], [3.0, 20], [5.0, 30]], "column": "x"}
    result = run_descriptive_statistics(payload)
    assert result["status"] == "completed"
    assert result["check"]["passed"] is True
    assert result["summary"]["count"] == 3
    assert result["summary"]["mean"] == 3.0
    assert result["summary"]["median"] == 3.0
    assert result["document"]["representation"] == "table"
    assert "not a significance test" in " ".join(result["document"]["limitations"]).lower()
    with pytest.raises(Exception) as raised:
        run_descriptive_statistics({"columns": ["x"], "rows": [["a"]], "column": "x"})
    assert getattr(raised.value, "code", None) == "invalid_input"


def test_table_and_chart_artifacts_share_the_series_and_pass_row_count() -> None:
    payload = {"series": [{"label": "a", "value": 1.5}, {"label": "b", "value": 2.5}]}
    result = run_table_and_chart(payload)
    assert result["status"] == "completed"
    assert result["check"]["passed"] is True
    assert result["table"]["representation"] == "table"
    assert result["chart"]["representation"] == "chart"
    assert result["table"]["payload"]["rows"] == [["a", 1.5], ["b", 2.5]]
    assert result["chart"]["payload"]["series"] == [{"label": "a", "value": 1.5}, {"label": "b", "value": 2.5}]
    assert result["artifact_kind"] == "figure"
    with pytest.raises(Exception) as raised:
        run_table_and_chart({"series": []})
    assert getattr(raised.value, "code", None) == "invalid_input"


def test_each_cp06_capability_is_invoked_only_through_the_envelope() -> None:
    cases = [
        (SYMBOLIC_ID, {"request": _c1_request()}),
        (STATS_ID, {"columns": ["v"], "rows": [[2.0], [4.0]], "column": "v"}),
        (TABULAR_ID, {"series": [{"label": "one", "value": 1.0}]}),
    ]
    for capability_id, payload in cases:
        envelope = invoke_bounded(capability_id, payload)
        assert envelope.ok is True
        assert envelope.capability_id == capability_id
        assert envelope.input_fingerprint
        assert envelope.output_fingerprint
        assert envelope.failure_class is None


def test_cp06_manifests_declare_limits_provenance_and_limitations() -> None:
    for factory, expected_id in (
        (symbolic_manifest, SYMBOLIC_ID),
        (statistics_manifest, STATS_ID),
        (tabular_manifest, TABULAR_ID),
    ):
        manifest = factory()
        assert manifest.id == expected_id
        assert manifest.execution.execution_class == "in_process_registered"
        assert manifest.resources.max_seconds_per_call == 5
        assert manifest.resources.max_input_bytes == 65536
        assert manifest.cost.max_model_calls == 0
        assert any("bounded" in item.lower() or "not" in item.lower() for item in manifest.known_limitations)
        assert "capability_version" in manifest.reproducibility.recorded


def test_cp06_capabilities_register_and_select_without_authorizing_execution() -> None:
    registry = CapabilityRegistry()
    register_builtins(registry)
    enabled = {SYMBOLIC_ID, STATS_ID, TABULAR_ID}
    selected = select_capabilities(enabled, registry=registry, task_type="verify_claim")
    assert {item.manifest.id for item in selected} == enabled
    for item in selected:
        assert item.manifest.capability_class == "computation"
                                                                
    assert all(item.manifest.permissions.data_classes == [] for item in selected)
    envelope = CapabilityInvoker().invoke(bound_capability(SYMBOLIC_ID), {"request": _c1_request()})
    assert envelope.ok is True
    assert envelope.capability_id == SYMBOLIC_ID


def test_shared_engine_still_has_no_domain_flags_after_cp06() -> None:
    source = (Path(__file__).resolve().parents[2] / "src" / "agents" / "research_graph.py").read_text(encoding="utf-8")
    assert shared_engine_source_violations(source) == []
