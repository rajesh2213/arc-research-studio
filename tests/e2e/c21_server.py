"""C2.1 — Isolated LocalServer harness for packaged Research Studio browser E2E.

Starts ARC with a lab-profile workspace, scripted planning provider, and packaged
``src/api/ui_dist`` assets. Writes a JSON env file for Playwright.

Does not touch user workspaces under ``arc-projects/``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(__file__).resolve().parent / ".runtime"
ENV_PATH = RUNTIME / "c21.env.json"
PID_PATH = RUNTIME / "c21.pid"

                                                                             
_PLAN_DECISION: dict[str, Any] = {
    "decision": "multi_agent_proposed",
    "rationale": "Complementary retrieval strategies benefit from parallel seats.",
    "clarification_questions": [],
    "plan": {
        "coordination_pattern": "independent_exploration",
        "summary": "Compare retrieval strategies under a constrained inference budget.",
        "seat_intents": [
            {
                "role": "researcher",
                "title": "Dense retrieval explorer",
                "mandate": "Evaluate dense retrieval quality on technical QA.",
                "task_title": "Dense retrieval",
                "task_instructions": "Measure answer quality vs latency.",
            },
            {
                "role": "analyst",
                "title": "Sparse retrieval explorer",
                "mandate": "Evaluate sparse/BM25 retrieval under the same budget.",
                "task_title": "Sparse retrieval",
                "task_instructions": "Measure answer quality vs latency.",
            },
        ],
    },
}


def _multi_scripts(n: int = 12) -> list[dict[str, Any]]:
    return [dict(_PLAN_DECISION) for _ in range(n)]


def start_server(*, port: int = 0) -> dict[str, Any]:
    from api.application import LocalApplication
    from api.http import LocalServer
    from config.lab_profile import LAB_MODEL, LAB_PROVIDER

    RUNTIME.mkdir(parents=True, exist_ok=True)
    projects = RUNTIME / "projects"
    projects.mkdir(parents=True, exist_ok=True)
    ui_root = ROOT / "src" / "api" / "ui_dist"
    if not (ui_root / "index.html").is_file():
        raise SystemExit(f"packaged UI missing at {ui_root}; run ui build + sync first")

    app = LocalApplication(
        projects,
        scripts={(LAB_PROVIDER, LAB_MODEL): _multi_scripts()},
    )
    # Idempotent recreate: wipe only this harness project dir.
    project_name = "c21studio"
    project_dir = projects / project_name
    if project_dir.exists():
        import shutil

        shutil.rmtree(project_dir)
    app.create_project({"name": project_name, "profile": "lab"})

    store = app.program_store(project_name)
    program = store.create_program(
        title="C2.1 E2E Program",
        objective="Isolated Research Studio browser verification",
        coordination_mode="independent_exploration",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = program["program_id"]

    from programs.architect import ArchitectStore
    from programs.attempts import AttemptStore
    from programs.seats import SeatStore

    attempts = AttemptStore(store, workspace=project_name)
    seats = SeatStore(store, workspace=project_name, attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        store, workspace=project_name, seats=seats, attempts=attempts
    )
    architect.enable(program_id, mandate="Coordinate C2.1 verification research.")

    server = LocalServer(app, port=port, ui_root=ui_root)
    server.serve_in_thread()
    bound = server.server_address[1]
    env = {
        "base_url": f"http://127.0.0.1:{bound}",
        "launch_token": server.launch_token,
        "project": project_name,
        "program_id": program_id,
        "ui_root": str(ui_root),
        "projects_root": str(projects),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ENV_PATH.write_text(json.dumps(env, indent=2), encoding="utf-8")
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
                                  
    start_server._server = server  # type: ignore[attr-defined]
    start_server._app = app  # type: ignore[attr-defined]
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C2.1 packaged UI E2E server")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--write-env-only", action="store_true")
    args = parser.parse_args(argv)

    env = start_server(port=args.port)
    print(json.dumps(env), flush=True)
    print(f"ARC_LAUNCH_TOKEN={env['launch_token']}", flush=True)
    print(f"arc api listening on {env['base_url']}", flush=True)

    if args.write_env_only:
        server = getattr(start_server, "_server", None)
        if server is not None:
            server.stop()
        return 0

    stop = {"flag": False}

    def _stop(*_args: object) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    while not stop["flag"]:
        time.sleep(0.25)
    server = getattr(start_server, "_server", None)
    if server is not None:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
