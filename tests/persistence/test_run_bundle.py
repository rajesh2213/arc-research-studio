"""OB-02: export, import, and replay of a reproducible run bundle."""

from __future__ import annotations

from pathlib import Path

from persistence.run_bundle import export_run_bundle, import_run_bundle, replay_run_bundle


def test_export_import_round_trip_and_replay_marks_model_outputs(tmp_path: Path) -> None:
    destination = tmp_path / "run.bundle.zip"
    inventory = export_run_bundle(
        project="demo",
        run={
            "run_id": "run-ob02-0001",
            "question": "Compare LoRA and QLoRA",
            "lifecycle": "completed",
            "configuration_fingerprint": "cfg-abc",
            "api_key": "sk-should-redact",
        },
        events=[
            {"event_type": "stage", "status": "completed", "payload": {"token": "sk-event"}},
            {"event_type": "model", "status": "ok", "payload": {"text": "model said hello"}},
        ],
        artifacts={"items": [{"artifact_id": "a1", "fingerprint": "f1"}]},
        checkpoint={"checkpoint_id": "ckpt-1", "stage": "finish", "lifecycle": "completed"},
        report={
            "kind": "unified_research_report",
            "research_outcome": {"disposition": "inconclusive", "objective_achieved": False},
        },
        configuration={"fingerprint": "cfg-abc", "schema_version": 1},
        destination=destination,
    )
    assert inventory["kind"] == "arc_run_bundle"
    assert inventory["has_checkpoint"] is True
    assert inventory["has_report"] is True
    assert destination.is_file()
    assert len(inventory["archive_sha256"]) == 64

    loaded = import_run_bundle(destination)
    assert loaded["run"]["run_id"] == "run-ob02-0001"
    assert loaded["inventory"]["bundle_fingerprint"] == inventory["bundle_fingerprint"]
    dumped = str(loaded)
    assert "sk-should-redact" not in dumped
    assert "sk-event" not in dumped

    replay = replay_run_bundle(destination)
    assert replay["live_provider_call"] is False
    assert replay["model_outputs"] == "replayed_from_record"
    assert replay["configuration_fingerprint_match"] is True
    assert all(item.get("replayed") is True for item in replay["events"] if isinstance(item, dict))
    assert replay["report"]["replayed"] is True
    assert replay["discovery_claim"] is False


def test_tampered_bundle_fingerprint_is_refused(tmp_path: Path) -> None:
    import json
    import zipfile

    destination = tmp_path / "run.bundle.zip"
    export_run_bundle(
        project="demo",
        run={"run_id": "run-ob02-0002", "configuration_fingerprint": "cfg"},
        events=[],
        destination=destination,
    )
    members: dict[str, bytes] = {}
    with zipfile.ZipFile(destination, "r") as archive:
        for name in archive.namelist():
            members[name] = archive.read(name)
    members["run.json"] = json.dumps({"run_id": "tampered", "configuration_fingerprint": "cfg"}).encode("utf-8")
    with zipfile.ZipFile(destination, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    try:
        import_run_bundle(destination)
        raised = False
    except ValueError as exc:
        raised = "fingerprint" in str(exc).lower()
    assert raised
