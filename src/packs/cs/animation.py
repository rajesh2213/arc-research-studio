"""Optional step-animation artifacts for small sorting inputs ().

Animations are visualization aids. They do not authorize execution and are not
empirical runtime evidence. Limited to tiny n so payloads stay bounded.
"""

from __future__ import annotations

from typing import Any

MAX_ANIMATION_N = 12


def insertion_sort_steps(values: list[int]) -> dict[str, Any]:
    """Record insertion-sort frames for a small list. Refuses oversized inputs."""
    if len(values) > MAX_ANIMATION_N:
        return {
            "kind": "cs_step_animation",
            "algorithm": "insertion_sort",
            "available": False,
            "reason": f"input longer than {MAX_ANIMATION_N}; animation skipped",
            "n": len(values),
            "frames": [],
            "comparison_count": None,
        }
    items = list(values)
    frames: list[dict[str, Any]] = [{"i": 0, "array": list(items), "event": "start", "compared": None}]
    comparisons = 0
    for i in range(1, len(items)):
        key = items[i]
        j = i - 1
        frames.append({"i": i, "array": list(items), "event": "select_key", "key": key, "compared": None})
        while j >= 0:
            comparisons += 1
            frames.append(
                {
                    "i": i,
                    "j": j,
                    "array": list(items),
                    "event": "compare",
                    "key": key,
                    "compared": [items[j], key],
                    "outcome": "shift" if items[j] > key else "stop",
                }
            )
            if items[j] > key:
                items[j + 1] = items[j]
                frames.append({"i": i, "j": j, "array": list(items), "event": "shift", "key": key, "compared": None})
                j -= 1
            else:
                break
        items[j + 1] = key
        frames.append({"i": i, "array": list(items), "event": "insert", "key": key, "compared": None})
    frames.append({"i": len(items), "array": list(items), "event": "done", "compared": None})
    return {
        "kind": "cs_step_animation",
        "algorithm": "insertion_sort",
        "available": True,
        "renderer_id": "cs.sort_step_replay",
        "n": len(values),
        "frames": frames,
        "frame_count": len(frames),
        "comparison_count": comparisons,
        "sorted": list(items),
        "honesty": "Animation is a teaching artifact for this fixed implementation on this input only.",
    }


def maybe_animation_for_size(n: int, *, reversed_prefix: int | None = None) -> dict[str, Any]:
    if n > MAX_ANIMATION_N:
        return {
            "kind": "cs_step_animation",
            "available": False,
            "reason": f"n={n} exceeds animation cap {MAX_ANIMATION_N}",
            "frames": [],
        }
    m = n if reversed_prefix is None else max(0, min(int(reversed_prefix), n))
    values = list(range(n - 1, -1, -1)) if m == n else (list(range(m - 1, -1, -1)) + list(range(m, n)))
    return insertion_sort_steps(values)
