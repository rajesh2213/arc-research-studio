"""Optional dynamics-style replay frames ().

These are teaching/replay artifacts derived from a sealed structure (small
rigid-body yaw steps). They are **not** molecular dynamics or QM trajectories
unless a future pack explicitly says so.
"""

from __future__ import annotations

import math
from typing import Any


def structure_replay_frames(document: dict[str, Any], *, frame_count: int = 8) -> dict[str, Any]:
    """Build labelled replay frames by rotating the sealed structure about z."""
    if not isinstance(document, dict) or document.get("representation") != "molecular_structure":
        return {
            "ok": False,
            "kind": "molecular_dynamics_replay",
            "is_md": False,
            "frames": [],
            "error": "sealed_molecular_structure_required",
        }
    atoms = list((document.get("payload") or {}).get("atoms") or [])
    if not atoms:
        return {"ok": False, "kind": "molecular_dynamics_replay", "is_md": False, "frames": [], "error": "no_atoms"}
    n = max(2, min(int(frame_count), 24))
    frames: list[dict[str, Any]] = []
    for i in range(n):
        yaw = (2 * math.pi) * i / n
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        rotated = []
        for atom in atoms:
            x, y, z = float(atom["x"]), float(atom["y"]), float(atom["z"])
            rotated.append(
                {
                    "index": atom["index"],
                    "element": atom["element"],
                    "x": round(x * cos_y - y * sin_y, 6),
                    "y": round(x * sin_y + y * cos_y, 6),
                    "z": z,
                }
            )
        frames.append({"frame": i, "yaw": yaw, "atoms": rotated})
    return {
        "ok": True,
        "kind": "molecular_dynamics_replay",
        "is_md": False,
        "is_qm": False,
        "visualization_mode": "replay",
        "label": "rigid_rotation_replay_not_md",
        "honesty": [
            "Frames are a rigid rotation of a sealed structure for inspection/replay UX.",
            "This is not molecular dynamics, not thermostatted sampling, and not a physical trajectory.",
        ],
        "source_fingerprint": document.get("content_fingerprint"),
        "frame_count": len(frames),
        "frames": frames,
        "renderer_id": "molecular.structure_3d",
    }
