"""Record the current held-out readiness of the D3 evaluation protocol.

Reads experiments/evaluation/protocols/d3_e5_heldout_v1.json and passes only the evidence that exists: none.
Writes experiments/evaluation/results/d3_e5_readiness.json. Creates no preregistration, held-out set, attestation
or verification; runs no evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.discovery_protocol import INTEGRITY, assess_readiness, load_protocol

PROTOCOL = ROOT / "experiments" / "evaluation" / "protocols" / "d3_e5_heldout_v1.json"
OUT = ROOT / "experiments" / "evaluation" / "results" / "d3_e5_readiness.json"


def main() -> int:
    protocol = load_protocol(PROTOCOL)
    readiness = assess_readiness(protocol)
    record = {
        "protocol": f"{protocol.protocol_id} {protocol.protocol_version} ({protocol.status})",
        "evidence_supplied": {"preregistration": None, "held_out": None, "reference_verifications": [], "attestations": []},
        "readiness": readiness.model_dump(mode="json"),
        "unresolved": protocol.unresolved(),
        "integrity": INTEGRITY,
    }
    OUT.write_bytes((json.dumps(record, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8"))
    print(readiness.status)
    for gate, items in readiness.blockers.items():
        for text in items:
            print(f"  {gate}: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
