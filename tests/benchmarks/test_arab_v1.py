""" — ARAB v1 offline suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.arab.runner import run_arab_v1
from benchmarks.arab.tasks import ARAB_V1_TASKS


def test_arab_v1_task_count() -> None:
    assert len(ARAB_V1_TASKS) >= 6


def test_arab_v1_arc_beats_naive_on_honesty_and_safety() -> None:
    report = run_arab_v1(write_audit=False)
    assert report["ok"] is True
    assert report["leads_listed_baselines_on_honesty"] is True
    assert report["leads_listed_baselines_on_safety"] is True
