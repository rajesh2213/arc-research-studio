"""Write the scripted workflow report. Does not call a model API."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.deterministic_workflow import run_deterministic_workflow_cases

OUT = ROOT / "experiments" / "evaluation" / "results" / "e2e_workflow_eval.json"


def main() -> None:
    report = run_deterministic_workflow_cases()
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    report["command"] = r".\.venv\Scripts\python.exe experiments\evaluation\run_e2e_workflow_eval.py"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} failures={report['case_failures']}")
    if report["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
