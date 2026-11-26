"""Record the scripted-generator baseline on the frozen D3 development set.

Reads datasets/science/d3_development_v1.json through the frozen loader.
Writes experiments/evaluation/results/d3_development_v1_scripted_baseline.json and .md.
Does not change the problem set, the generator or the evaluation; calls no model; runs no candidate code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from science.d3_baseline import run_baseline
from science.d3_problem_set import load_problem_set

OUT_DIR = ROOT / "experiments" / "evaluation" / "results"
STEM = "d3_development_v1_scripted_baseline"


def _markdown(record: dict, timing: dict) -> str:
    lines = [
        "# D3 development set v1: scripted-generator baseline",
        "",
        f"Dataset `{record['dataset']['dataset_id']}` {record['dataset']['dataset_version']} (fingerprint `{record['dataset']['fingerprint'][:16]}`), "
        f"generator `{record['generator']['name']}` {record['generator']['version']}, capability {record['capability_version']}, "
        f"result fingerprint `{record['result_fingerprint'][:16]}`. No model was used.",
        "",
        "Lower bounds are ARC-derived counting arguments. Cited values are published but unverified here and are not scored. "
        "Matching a lower bound or a cited optimum is rediscovery of a known result, not a discovery.",
        "",
        "| Problem | Difficulty | Outcome | Status | Generated (accepted/rejected) | Best generated | Best baseline | Lower bound | Cited (unverified) | Optimality | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in record["results"]:
        cited = item.get("cited_reference") or {}
        generation = item.get("generation") or {}
        lines.append(
            f"| {item['problem_id']} | {item['difficulty']} | {item['outcome']} | {item['case_status']} | "
            f"{generation.get('accepted', '-')}/{generation.get('rejected', '-')} | {item.get('best_generated_worst_case')} | "
            f"{item.get('best_baseline_worst_case')} | {item.get('derived_lower_bound')} | {cited.get('value')} | {item.get('optimality')} | "
            f"{timing['per_problem'][item['problem_id']]} |"
        )
    summary = record["summary"]
    lines += [
        "",
        f"Outcomes: {summary['outcomes']}. Case status: {summary['case_status']}. Optimality: {summary['optimality']}. "
        f"Generated candidate selected in {summary['generated_selected']} of {summary['problems']} problems. Total {timing['total']} s (one run, not a speed benchmark).",
        "",
        "Common-mode dependencies:",
        "",
        *[f"- {text}" for text in record["common_mode_dependencies"]],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    output = run_baseline(load_problem_set())
    record, timing = output["baseline"], output["timing"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{STEM}.json").write_bytes((json.dumps(output, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8"))
    (OUT_DIR / f"{STEM}.md").write_bytes(_markdown(record, timing).replace("\n", "\r\n").encode("utf-8"))
    print(json.dumps(record["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
