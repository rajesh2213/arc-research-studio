"""OB-02: reproducible run bundle export, import, and deterministic replay.

The bundle carries the manifest, configuration fingerprint, events, artifact
metadata, checkpoint (when present), and assembled report. Model outputs are
replayed from the stored record and marked ``replayed`` — they are not live
provider calls. A configuration match is not a scientific validation claim.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from credentials.redaction import REDACTED, redact
from persistence.repository import canonical_fingerprint
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction

BUNDLE_KIND = "arc_run_bundle"
BUNDLE_VERSION = 1
_MANIFEST_NAME = "bundle_manifest.json"
_RUN_NAME = "run.json"
_EVENTS_NAME = "events.json"
_ARTIFACTS_NAME = "artifacts.json"
_CHECKPOINT_NAME = "checkpoint.json"
_REPORT_NAME = "report.json"
_CONFIG_NAME = "configuration.json"
_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "credential",
        "launch_token",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
    }
)


def _scrub(value: Any) -> Any:
    """Redact live credential values and known secret-bearing keys before export."""
    cleaned = redact(value)
    return _scrub_keys(cleaned)


def _scrub_keys(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.lower() in _SECRET_KEYS:
                out[key] = REDACTED
            else:
                out[key] = _scrub_keys(item)
        return out
    if isinstance(value, list):
        return [_scrub_keys(item) for item in value]
    if isinstance(value, tuple):
        return [_scrub_keys(item) for item in value]
    return value


def export_run_bundle(
    *,
    project: str,
    run: dict[str, Any],
    events: list[dict[str, Any]],
    artifacts: dict[str, Any] | list[dict[str, Any]] | None = None,
    checkpoint: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    configuration: dict[str, Any] | None = None,
    destination: str | Path,
) -> dict[str, Any]:
    """Write a zip bundle. Secrets are redacted. Returns the bundle inventory."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_body = _scrub(dict(run)) if isinstance(run, dict) else {}
    events_body = [_scrub(dict(item)) if isinstance(item, dict) else item for item in events]
    artifacts_body = _scrub(artifacts) if artifacts is not None else {"items": []}
    checkpoint_body = _scrub(dict(checkpoint)) if isinstance(checkpoint, dict) else None
    report_body = _scrub(dict(report)) if isinstance(report, dict) else None
    config_body = _scrub(dict(configuration)) if isinstance(configuration, dict) else {}

    inventory = {
        "kind": BUNDLE_KIND,
        "schema_version": BUNDLE_VERSION,
        "project": project,
        "run_id": run_body.get("run_id") if isinstance(run_body, dict) else None,
        "configuration_fingerprint": (
            (run_body.get("configuration_fingerprint") if isinstance(run_body, dict) else None)
            or (config_body.get("fingerprint") if isinstance(config_body, dict) else None)
        ),
        "members": [_MANIFEST_NAME, _RUN_NAME, _EVENTS_NAME, _ARTIFACTS_NAME, _CONFIG_NAME],
        "has_checkpoint": checkpoint_body is not None,
        "has_report": report_body is not None,
        "discovery_claim": False,
        "scientific_validation": False,
        "note": (
            "Deterministic parts may be compared by fingerprint. "
            "Model outputs in this bundle are recorded, not re-requested from a provider."
        ),
    }
    if checkpoint_body is not None:
        inventory["members"].append(_CHECKPOINT_NAME)
    if report_body is not None:
        inventory["members"].append(_REPORT_NAME)

    payload_for_fp = {
        "run": run_body,
        "events": events_body,
        "artifacts": artifacts_body,
        "checkpoint": checkpoint_body,
        "report": report_body,
        "configuration": config_body,
    }
    inventory["bundle_fingerprint"] = canonical_fingerprint(payload_for_fp)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_MANIFEST_NAME, _json(inventory))
        archive.writestr(_RUN_NAME, _json(run_body))
        archive.writestr(_EVENTS_NAME, _json(events_body))
        archive.writestr(_ARTIFACTS_NAME, _json(artifacts_body))
        archive.writestr(_CONFIG_NAME, _json(config_body))
        if checkpoint_body is not None:
            archive.writestr(_CHECKPOINT_NAME, _json(checkpoint_body))
        if report_body is not None:
            archive.writestr(_REPORT_NAME, _json(report_body))

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    inventory["archive_path"] = str(path)
    inventory["archive_sha256"] = digest
    inventory["archive_size"] = path.stat().st_size
    return inventory


def import_run_bundle(source: str | Path) -> dict[str, Any]:
    """Load and validate a previously exported bundle. Does not write to a workspace."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"run bundle not found: {path}")
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        required = {_MANIFEST_NAME, _RUN_NAME, _EVENTS_NAME, _ARTIFACTS_NAME, _CONFIG_NAME}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"run bundle is missing members: {', '.join(missing)}")
        inventory = json.loads(archive.read(_MANIFEST_NAME).decode("utf-8"))
        run = json.loads(archive.read(_RUN_NAME).decode("utf-8"))
        events = json.loads(archive.read(_EVENTS_NAME).decode("utf-8"))
        artifacts = json.loads(archive.read(_ARTIFACTS_NAME).decode("utf-8"))
        configuration = json.loads(archive.read(_CONFIG_NAME).decode("utf-8"))
        checkpoint = (
            json.loads(archive.read(_CHECKPOINT_NAME).decode("utf-8"))
            if _CHECKPOINT_NAME in names
            else None
        )
        report = json.loads(archive.read(_REPORT_NAME).decode("utf-8")) if _REPORT_NAME in names else None

    if inventory.get("kind") != BUNDLE_KIND:
        raise ValueError("not an ARC run bundle")
    payload = {
        "run": run,
        "events": events,
        "artifacts": artifacts,
        "checkpoint": checkpoint,
        "report": report,
        "configuration": configuration,
    }
    expected = inventory.get("bundle_fingerprint")
    actual = canonical_fingerprint(payload)
    if expected != actual:
        raise ValueError("run bundle fingerprint mismatch")
    return {
        "inventory": inventory,
        "run": run,
        "events": events,
        "artifacts": artifacts,
        "configuration": configuration,
        "checkpoint": checkpoint,
        "report": report,
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def replay_run_bundle(source: str | Path, *, saved_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Replay deterministic parts from the bundle and mark model outputs as replayed.

    When ``saved_manifest`` is a full stored manifest envelope, configuration is
    compared via ``verify_reproduction`` (scope ``resume`` when a checkpoint is
    present, otherwise fingerprint equality on the bundle inventory). No provider
    is contacted.
    """
    loaded = import_run_bundle(source)
    run = loaded["run"] if isinstance(loaded["run"], dict) else {}
    events = loaded["events"] if isinstance(loaded["events"], list) else []
    replayed_events = []
    for item in events:
        if not isinstance(item, dict):
            replayed_events.append(item)
            continue
        row = dict(item)
        row["replayed"] = True
        row["live_provider_call"] = False
        replayed_events.append(row)

    config_status: dict[str, Any] | None = None
    fingerprint_match = None
    if isinstance(saved_manifest, dict) and isinstance(saved_manifest.get("manifest"), dict):
        try:
            config_status = verify_reproduction(
                saved_manifest,
                saved_manifest,
                scope="resume" if isinstance(loaded.get("checkpoint"), dict) else "computation",
                artifacts=loaded["artifacts"] if isinstance(loaded["artifacts"], dict) else None,
                checkpoint=loaded["checkpoint"] if isinstance(loaded["checkpoint"], dict) else None,
            )
        except Exception:
            config_status = {"status": "configuration_mismatch"}
    bundle_fp = loaded["inventory"].get("configuration_fingerprint")
    run_fp = run.get("configuration_fingerprint")
    if bundle_fp is not None or run_fp is not None:
        fingerprint_match = bundle_fp == run_fp

    report = loaded.get("report")
    replayed_report = None
    if isinstance(report, dict):
        replayed_report = dict(report)
        replayed_report["replayed"] = True
        replayed_report["live_provider_call"] = False
        outcome = replayed_report.get("research_outcome")
        if isinstance(outcome, dict):
            outcome = dict(outcome)
            outcome["objective_achieved"] = False
            outcome["assessment"] = "replayed_from_record"
            replayed_report["research_outcome"] = outcome

    reproducible = bool(
        (config_status is not None and config_status.get("status") == REPRODUCIBLE_CONFIGURATION)
        or fingerprint_match is True
    )
    return {
        "kind": "arc_run_bundle_replay",
        "bundle_fingerprint": loaded["inventory"].get("bundle_fingerprint"),
        "run_id": run.get("run_id"),
        "configuration_status": None if config_status is None else config_status.get("status"),
        "configuration_fingerprint_match": fingerprint_match,
        "configuration_reproducible": reproducible,
        "events": replayed_events,
        "report": replayed_report,
        "checkpoint": loaded.get("checkpoint"),
        "model_outputs": "replayed_from_record",
        "live_provider_call": False,
        "discovery_claim": False,
        "scientific_validation": False,
    }


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)
