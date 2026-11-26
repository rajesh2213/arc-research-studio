"""One in-process molecular fixture: gas-phase water, composition only.

The geometry is a declared conventional model (O-H 0.9572 angstrom, H-O-H
104.52 degrees), not a measurement made by this run. The composition check
sums conventional atomic weights H=1.008 and O=15.999 and compares the total
with 18.015 dalton. Coordinates are stored in angstroms and are not converted.

This is a synthetic fixture. It is not empirical validity, not a protein
model, and not a discovery. No package is imported to compute it, and it does
not spend the experiment execution budget or start another process.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal
from typing import Any

from persistence.repository import canonical_fingerprint
from science.scientific_document import document_bytes, seal_document, stored_kind

FIXTURE_ID = "water"
CAPABILITY_ID = "registered_operations:molecular"
CAPABILITY_VERSION = "1.0.0"
PRODUCER = "molecular_fixture"
BOND_LENGTH_ANGSTROM = Decimal("0.9572")
BOND_ANGLE_DEGREES = Decimal("104.52")
ATOMIC_WEIGHTS = {"H": Decimal("1.008"), "O": Decimal("15.999")}
EXPECTED_MASS = Decimal("18.015")
MAX_REQUEST_BYTES = 4096


class FixtureInputError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


_LIMITATIONS = (
    "This is a synthetic water fixture inside a declared geometric model.",
    "The composition check is not empirical validity and is not a molecular discovery.",
    "Rendering the structure does not show that a prediction is correct.",
)


def molecular_manifest() -> Any:
    """Declarative manifest. Validating it grants nothing and runs nothing."""
    from capabilities.manifest import validate_capability_manifest

    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": CAPABILITY_ID,
            "version": CAPABILITY_VERSION,
            "title": "Water composition fixture",
            "summary": "Checks the declared water fixture and stores its angstrom structure.",
            "capability_class": "computation",
            "task_types": ["verify_claim"],
            "inputs": [
                {
                    "name": "fixture",
                    "artifact_type": "molecular_fixture_request",
                    "description": "The only accepted value is the water fixture identifier.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "structure",
                    "artifact_type": "molecular_structure",
                    "description": "Atoms, bonds, angstrom coordinates and the composition check.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": "structure",
                }
            ],
            "preconditions": [{"id": "fixture_water", "description": "The request names the water fixture."}],
            "postconditions": [{"id": "composition_checked", "description": "The declared mass matches 18.015 dalton."}],
            "evidence_kinds": ["mathematical"],
            "execution": {"execution_class": "in_process_registered", "side_effects": ["writes_artifacts"]},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 1,
                "estimated_seconds_per_call": None,
                "max_input_bytes": 4096,
                "max_output_bytes": 65536,
            },
            "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": list(_LIMITATIONS),
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def water_document() -> dict[str, Any]:
    """The sealed water document. Authorization is checked by the caller."""
    request = {"fixture": FIXTURE_ID}
    angle = math.radians(float(BOND_ANGLE_DEGREES))
    length = float(BOND_LENGTH_ANGSTROM)
    atoms = [
        {"index": 0, "element": "O", "x": 0.0, "y": 0.0, "z": 0.0},
        {"index": 1, "element": "H", "x": _round(length), "y": 0.0, "z": 0.0},
        {"index": 2, "element": "H", "x": _round(length * math.cos(angle)), "y": _round(length * math.sin(angle)), "z": 0.0},
    ]
    observed = ATOMIC_WEIGHTS["O"] + ATOMIC_WEIGHTS["H"] + ATOMIC_WEIGHTS["H"]
    return seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "molecular_structure",
            "title": "Water fixture",
            "evidence_class": "synthetic_fixture",
            "coordinate_system": "right_handed_cartesian",
            "units": {"length": "angstrom"},
            "limitations": list(_LIMITATIONS),
            "provenance": {
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "input_fingerprint": canonical_fingerprint(request),
                "producer": PRODUCER,
            },
            "payload": {
                "formula": "H2O",
                "atoms": atoms,
                "bonds": [{"a": 0, "b": 1, "order": 1}, {"a": 0, "b": 2, "order": 1}],
                "checks": [
                    {
                        "name": "molecular_weight",
                        "method": "sum of conventional atomic weights H=1.008 and O=15.999",
                        "expected": str(EXPECTED_MASS),
                        "observed": str(observed),
                        "unit": "dalton",
                        "passed": observed == EXPECTED_MASS,
                    }
                ],
            },
        }
    )


def accept_fixture(request: Any) -> dict[str, Any]:
    """Accept only the water fixture request, then build its document."""
    try:
        encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FixtureInputError("invalid_fixture", "the fixture request is not a JSON object") from exc
    if len(encoded) > MAX_REQUEST_BYTES:
        raise FixtureInputError("too_large", "the fixture request exceeds its size limit")
    if request != {"fixture": FIXTURE_ID}:
        raise FixtureInputError("invalid_fixture", "the only accepted fixture is water")
    return run_water_fixture()


def run_water_fixture() -> dict[str, Any]:
    """Produce the fixture only after a live in-process authorization decision."""
    from science.registry import require_registered_operation

    require_registered_operation()
    document = water_document()
    if document["payload"]["checks"][0]["passed"] is not True:
        raise RuntimeError("the water fixture failed its composition check")
    return document


def store_document(artifacts: Any, run_id: str, document: dict[str, Any]) -> Any:
    raw = document_bytes(document)
    return artifacts.put(
        run_id,
        raw,
        media_type="application/json",
        kind=stored_kind(document["representation"]),
        producer=document["provenance"]["producer"],
        producer_version=document["provenance"]["capability_version"],
        stage="fixture",
        fingerprint=document["content_fingerprint"],
        provenance=[
            {
                "type": "capability",
                "id": document["provenance"]["capability_id"],
                "fingerprint": document["provenance"]["input_fingerprint"],
            }
        ],
    )


def molecular_runner(store: Any):
    """Attach the fixture to one finished run when this domain is enabled."""

    def run(
        outcome: dict[str, Any],
        *,
        run_id: str,
        question: Any,
        authorizer: Any,
        journal: Any,
        explicit: Any,
    ) -> None:
        from science.registry import ComputationUnauthorized, registered_computation_authorization

        from capabilities.invocation import CapabilityInvoker, bound_from_manifest

        record: dict[str, Any] = {"capability_id": CAPABILITY_ID, "status": "refused", "evidence_class": "synthetic_fixture"}
        try:
            with registered_computation_authorization(
                authorizer,
                journal,
                explicit,
                question=question,
                run_id=run_id,
                requester=PRODUCER,
            ):
                envelope = CapabilityInvoker().invoke(
                    bound_from_manifest(molecular_manifest(), accept_fixture),
                    {"fixture": FIXTURE_ID},
                )
            if not envelope.ok:
                record["reason"] = envelope.failure_class or "refused"
                record["envelope"] = envelope.as_body()
            else:
                document = envelope.result
                stored = store_document(store.artifacts, run_id, document)
                record = {
                    "capability_id": CAPABILITY_ID,
                    "status": "stored",
                    "evidence_class": "synthetic_fixture",
                    "artifact_id": stored.artifact_id,
                    "digest": stored.digest,
                    "envelope": envelope.as_body(),
                }
        except ComputationUnauthorized as exc:
            record["reason"] = exc.reason
        outcome.setdefault("domain_fixtures", []).append(record)

    return run


def _round(value: float) -> float:
    return float(format(value, ".6f"))
