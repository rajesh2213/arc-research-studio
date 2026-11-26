# SPDX-License-Identifier: Apache-2.0
"""``arc`` console script.

The launch token is read from the process environment or, at a terminal, from
a prompt. It is not accepted as an argument, a query string, or a workspace
file. ``arc ui`` starts the same ``python -m api`` process that serves the
built interface. There is no command for protected execution functions.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

VERSION = "0.1.0"
_DEFAULT = "http://127.0.0.1:8765"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        print(_HELP)
        return 0
    if args[0] in {"version", "--version"}:
        print(VERSION)
        return 0
    if args[0] == "ui":
        return _ui(args[1:])
    if args[0] == "doctor":
        return _doctor(args[1:])
    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        print("stopped following the run; the run itself was not cancelled")
        return 130
    except UsageError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ApiClientError as exc:
        print(exc.message, file=sys.stderr)
        return 1


class UsageError(Exception):
    pass


class ApiClientError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _dispatch(args: list[str]) -> int:
    as_json = "--json" in args
    args = [item for item in args if item != "--json"]
    if not args:
        raise UsageError("a command is required")
    command, rest = args[0], args[1:]
    from api.product_boundary import FORBIDDEN_EXECUTION_SEGMENTS

    if command in FORBIDDEN_EXECUTION_SEGMENTS:
        raise UsageError(
            "that name is not a CLI command; method development and registry "
            "operations are not exposed here (use a project run through the API)"
        )
    if command == "workspaces" and rest[:1] == ["list"]:
        return _show(_request("GET", "/projects"), as_json, _workspace_lines)
    if command == "workspaces" and rest[:1] == ["create"] and len(rest) == 2:
        return _show(_request("POST", "/projects", {"name": rest[1]}), as_json, lambda body: body.get("name", ""))
    if command == "workspaces" and rest[:1] == ["show"] and len(rest) == 2:
        return _show(_request("GET", f"/projects/{rest[1]}/settings"), as_json, _settings_lines)
    if command == "workspaces" and rest[:1] == ["upgrade"]:
        return _workspaces_upgrade(rest[1:], as_json=as_json)
    if command == "run" and rest[:1] == ["submit"] and len(rest) >= 2:
        return _run_submit(rest[1], rest[2:], as_json=as_json)
    if command == "runs" and rest[:1] == ["list"] and len(rest) >= 2:
        history = "--history" in rest
        path = f"/projects/{rest[1]}/runs" + ("?scope=history" if history else "")
        return _show(_request("GET", path), as_json, lambda body: "\n".join(_run_line(item) for item in body.get("runs") or []) or "No runs.")
    if command == "runs" and rest[:1] == ["status"] and len(rest) == 3:
        return _show(_request("GET", f"/projects/{rest[1]}/runs/{rest[2]}"), as_json, _run_line)
    if command == "runs" and rest[:1] == ["follow"] and len(rest) == 3:
        return _follow(rest[1], rest[2])
    if command == "runs" and rest[:1] == ["cancel"] and len(rest) == 3:
        return _show(_request("POST", f"/projects/{rest[1]}/runs/{rest[2]}/cancel", {}), as_json, _run_line)
    if command == "runs" and rest[:1] == ["resume"] and len(rest) == 3:
        return _show(_request("POST", f"/projects/{rest[1]}/runs/{rest[2]}/resume", {}), as_json, _run_line)
    if command == "report" and len(rest) == 2:
        return _report(rest[0], rest[1], as_json, None)
    if command == "report" and len(rest) == 4 and rest[2] == "--export":
        return _report(rest[0], rest[1], as_json, rest[3])
    if command == "providers" and len(rest) == 1:
        return _show(_request("GET", f"/projects/{rest[0]}/providers"), as_json, _provider_lines)
    if command == "providers" and len(rest) == 3 and rest[1] == "test":
        return _show(_request("POST", f"/projects/{rest[0]}/providers/{rest[2]}/test", {}), as_json, lambda body: body["provider"]["detail"])
    if command == "capabilities" and len(rest) == 1:
        return _show(_request("GET", f"/projects/{rest[0]}/capabilities"), as_json, lambda body: "\n".join(body.get("enabled") or []) or "No capabilities are enabled.")
    raise UsageError("unknown command; run arc --help")


def _report(project: str, run_id: str, as_json: bool, export: str | None) -> int:
    body = _request("GET", f"/projects/{project}/runs/{run_id}/report")
    report = body.get("report") if isinstance(body, dict) else {}
    markdown = ""
    if isinstance(report, dict):
        markdown = str((report.get("export") or {}).get("markdown") or "")
    if export:
        Path(export).write_text(markdown, encoding="utf-8")
        print(export)
        return 0
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(markdown or "No report text was stored.")
    return 0


def _follow(project: str, run_id: str) -> int:
    seen: set[str] = set()
    while True:
        body = _request("GET", f"/projects/{project}/runs/{run_id}/events")
        for item in body.get("events") or []:
            event_id = str(item.get("event_id") or "")
            if event_id in seen:
                continue
            seen.add(event_id)
            print(f"{item.get('sequence')} {item.get('event_type')} {item.get('stage') or ''} {item.get('status') or ''}".strip())
        status = _request("GET", f"/projects/{project}/runs/{run_id}")
        if status.get("lifecycle") in {"completed", "limited", "failed", "rejected"}:
            print(_run_line(status))
            return 0
        _sleep()


def _sleep() -> None:
    import time

    time.sleep(0.3)


def _ui(args: list[str]) -> int:
    if args and args[0] in {"-h", "--help"}:
        print("arc ui [PROJECTS_DIRECTORY] [PORT]\nStarts the local API and opens the browser. The launch token is printed once by that process.")
        return 0
    directory = args[0] if args else "arc-projects"
    port = args[1] if len(args) > 1 else "8765"
    if not port.isdigit():
        print("port is invalid", file=sys.stderr)
        return 2
    process = subprocess.Popen(
        [sys.executable, "-m", "api", directory, port],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = ""
    try:
        assert process.stdout is not None
        for line in process.stdout:
            if line.startswith("ARC_LAUNCH_TOKEN="):
                print(line, end="")
                continue
            print(line, end="")
            if line.startswith("arc api listening on "):
                url = line.split("arc api listening on ", 1)[1].strip()
                webbrowser.open(url if url.endswith("/") else url + "/")
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        return 130


def _interface_index() -> Path | None:
    """Locate the shipped or checkout interface without importing the API server."""
    env = os.environ.get("ARC_UI_ROOT", "").strip()
    if env:
        candidate = Path(env) / "index.html"
        if candidate.is_file():
            return candidate
    packaged = Path(__file__).resolve().parents[1] / "api" / "ui_dist" / "index.html"
    if packaged.is_file():
        return packaged
    checkout = Path(__file__).resolve().parents[2] / "ui" / "dist" / "index.html"
    if checkout.is_file():
        return checkout
    return None


def _workspaces_upgrade(args: list[str], *, as_json: bool) -> int:
    """Explicit store upgrade. Does not use the HTTP API and never runs on ``arc ui``."""
    confirm = "--yes" in args
    paths = [item for item in args if item != "--yes"]
    if len(paths) != 1:
        raise UsageError("workspaces upgrade needs a single workspace directory path")
    workspace_path = Path(paths[0])
    from persistence.errors import (
        StoreCorrupt,
        StorePathInvalid,
        StoreSchemaUnsupported,
        StoreUpgradeRequired,
    )
    from persistence.workspace_upgrade import (
        UpgradeConfirmationRequired,
        inspect_workspace_upgrade,
        upgrade_workspace,
    )

    from config.workspace import WorkspaceError

    try:
        inspection = inspect_workspace_upgrade(workspace_path)
    except (StoreCorrupt, StorePathInvalid, StoreSchemaUnsupported, StoreUpgradeRequired, WorkspaceError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not inspection.upgrade_required:
        if as_json:
            print(json.dumps(inspection.as_dict(), indent=2, sort_keys=True))
        else:
            print(f"workspace: {inspection.workspace}")
            print(f"database: {inspection.database}")
            print(f"current schema: {inspection.current_version}")
            print(f"target schema: {inspection.target_version}")
            print(inspection.message)
        return 0

    if not as_json:
        print(f"workspace: {inspection.workspace}")
        print(f"database: {inspection.database}")
        print(f"current schema: {inspection.current_version}")
        print(f"target schema: {inspection.target_version}")
        print(inspection.message)
        print("A SQLite backup will be written beside the database before migration.")
    if not confirm:
        if sys.stdin.isatty():
            answer = input("Type YES to upgrade this workspace store: ").strip()
            confirm = answer == "YES"
        if not confirm:
            print(
                "upgrade refused without confirmation; re-run with --yes for non-interactive use",
                file=sys.stderr,
            )
            return 2

    try:
        result = upgrade_workspace(workspace_path, confirmed=True)
    except UpgradeConfirmationRequired as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (StoreCorrupt, StorePathInvalid, StoreSchemaUnsupported, StoreUpgradeRequired) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    else:
        print(result.message)
        if result.backup_path:
            print(f"backup: {result.backup_path}")
            print(f"backup sha256: {result.backup_sha256}")
        print(f"resulting schema: {result.resulting_version}")
    return 0


def _doctor(args: list[str]) -> int:
    """Offline readiness checks first; optional live workspace probe when NAME is given."""
    offline_only = "--offline" in args
    projects_flag = ""
    if "--projects" in args:
        projects_flag = _option(args, "--projects")
    name_args = [
        item
        for item in args
        if item not in {"--offline", "--projects"} and item != projects_flag
    ]
    name = name_args[0] if name_args else ""

    py = sys.version_info
    py_ok = py.major == 3 and py.minor == 10
    bundle = _interface_index()
    print(f"ARC {VERSION}")
    print(f"Python {sys.version.split()[0]} on {sys.platform}")
    print(
        "python support: ok (requires >=3.10,<3.11)"
        if py_ok
        else f"python support: unsupported ({py.major}.{py.minor}; requires >=3.10,<3.11)"
    )
    if bundle is not None:
        print(f"interface bundle present: {bundle}")
    else:
        print("interface bundle missing (build ui and sync to src/api/ui_dist or set ARC_UI_ROOT)")
    print("optional tool docker: present" if shutil.which("docker") else "optional tool docker: not found")
    print("default bind: 127.0.0.1 (loopback); non-loopback requires explicit --bind opt-in")
    print("experiment budget stays at zero unless a workspace raises it with owner evidence")
    print("unavailable execution classes: supervised_worker, container, generated_code")
    print("protected execution commands are not part of this CLI")
    print("credentials: referenced by name in workspace config; secret values stay outside the workspace")

    active_projects: Path | None = None
    if projects_flag:
        root = Path(projects_flag)
        if not root.is_dir():
            print(f"projects directory missing: {root}")
            return 1
        active_projects = root.resolve()
        print(f"projects directory: {active_projects}")
        workspaces = [
            path.name
            for path in sorted(root.iterdir())
            if path.is_dir() and (path / "arc-workspace.json").is_file()
        ]
        print(f"workspaces found: {len(workspaces)}")
        for item in workspaces[:20]:
            print(f"  - {item}")
        if len(workspaces) > 20:
            print(f"  … {len(workspaces) - 20} more")

                                                                                   
    from cli.projects_roots import diagnose_projects_roots

    dual = diagnose_projects_roots(checkout=Path.cwd(), active_root=active_projects)
    if dual is not None:
        for line in dual.lines:
            print(line)

    if offline_only or not name:
        if not py_ok or bundle is None:
            return 1
        return 0

    try:
        body = _request("GET", f"/projects/{name}/settings")
        listing = _request("GET", "/credentials")
    except (UsageError, ApiClientError) as exc:
        print(str(exc))
        return 1
    print(_provider_lines(body))
    print(f"credential store: {listing.get('backend')}")
    configured = [
        item
        for item in listing.get("credentials") or []
        if isinstance(item, dict) and item.get("configured")
    ]
    print(f"configured credentials: {len(configured)} (names only; values are not printed)")
    if not py_ok or bundle is None:
        return 1
    return 0


def _request(method: str, path: str, body: dict | None = None) -> dict:
    token = os.environ.get("ARC_LAUNCH_TOKEN", "").strip()
    if not token and sys.stdin.isatty():
        import getpass

        token = getpass.getpass("Launch token: ").strip()
    if not token:
        raise UsageError("the launch token is not set in this process")
    base = os.environ.get("ARC_API", _DEFAULT).rstrip("/")
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base + path, data=data, method=method)
    request.add_header("Authorization", f"Bearer {token}")
    request.add_header("Accept", "application/json")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        message = "the request was refused"
        try:
            parsed = json.loads(detail)
            message = str((parsed.get("error") or {}).get("message") or message)
        except json.JSONDecodeError:
            message = "the request was refused"
        if token and token in message:
            message = "the request was refused"
        raise ApiClientError(message) from None
    except urllib.error.URLError:
        raise ApiClientError("the local ARC process is not responding") from None
    parsed = json.loads(text) if text else {}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _option(args: list[str], name: str) -> str:
    if name not in args:
        return ""
    index = args.index(name)
    if index + 1 >= len(args):
        raise UsageError(f"{name} needs a value")
    return args[index + 1]


def _options(args: list[str], name: str) -> list[str]:
    values: list[str] = []
    index = 0
    while index < len(args):
        if args[index] != name:
            index += 1
            continue
        if index + 1 >= len(args):
            raise UsageError(f"{name} needs a value")
        values.append(args[index + 1])
        index += 2
    return values


def _run_submit(project: str, args: list[str], *, as_json: bool) -> int:
    """Submit idea- or gap-driven research through the same /runs API."""
    question = _option(args, "--question")
    if not question:
        raise UsageError("run submit needs --question")
    problem: dict[str, object] = {"question": question}
    entry_mode = _option(args, "--entry-mode")
    if entry_mode:
        if entry_mode not in {"idea", "gap", "hybrid"}:
            raise UsageError("--entry-mode must be idea, gap, or hybrid")
        problem["entry_mode"] = entry_mode
    for field, flag in (("objective", "--objective"), ("scope", "--scope"), ("domain", "--domain")):
        value = _option(args, flag)
        if value:
            problem[field] = value
    assumptions = _options(args, "--assumption")
    if assumptions:
        problem["assumptions"] = assumptions
    constraints = _options(args, "--constraint")
    if constraints:
        problem["constraints"] = constraints
    equations = _options(args, "--equation")
    predictions = _options(args, "--prediction")
    failures = _options(args, "--failure-condition")
    if equations or predictions or failures:
        problem["idea"] = {
            "equations": equations,
            "predictions": predictions,
            "failure_conditions": failures,
        }
    limitation = _option(args, "--gap-limitation")
    sources: list[dict[str, str]] = []
    for doi in _options(args, "--doi"):
        sources.append({"kind": "doi", "value": doi})
    for arxiv_id in _options(args, "--arxiv"):
        sources.append({"kind": "arxiv", "value": arxiv_id})
    for url in _options(args, "--gap-url"):
        sources.append({"kind": "url", "value": url})
    for paper in _options(args, "--gap-paper"):
        sources.append({"kind": "paper_id", "value": paper})
    if limitation or sources:
        gap: dict[str, object] = {"sources": sources}
        if limitation:
            gap["claimed_limitation"] = limitation
        problem["gap"] = gap
    return _show(_request("POST", f"/projects/{project}/runs", {"problem": problem}), as_json, _run_line)


def _show(body: dict, as_json: bool, render) -> int:
    if as_json:
        print(json.dumps(body, indent=2, sort_keys=True))
    else:
        text = render(body)
        if text:
            print(text)
    return 0


def _workspace_lines(body: dict) -> str:
    projects = body.get("projects") or []
    if not projects:
        return "No workspaces."
    return "\n".join(str(item.get("name")) for item in projects)


def _run_line(item: dict) -> str:
    return " ".join(
        str(item.get(key) or "")
        for key in ("run_id", "lifecycle", "state", "stop_reason")
    ).strip()


def _provider_lines(body: dict) -> str:
    rows = body.get("providers") or []
    if not rows:
        return "No providers are configured."
    return "\n".join(f"{item.get('name')} {item.get('status')} {item.get('detail')}" for item in rows)


def _settings_lines(body: dict) -> str:
    return _provider_lines(body) + "\n" + str(body.get("execution", {}).get("note") or "")


_HELP = """\
ARC local commands

  arc version
  arc ui [PROJECTS_DIRECTORY] [PORT]
  arc workspaces list
  arc workspaces create NAME
  arc workspaces show NAME
  arc workspaces upgrade PATH [--yes]
  arc run submit NAME --question TEXT [--entry-mode idea|gap|hybrid]
      [--objective TEXT] [--scope TEXT] [--domain TEXT]
      [--assumption TEXT]... [--constraint TEXT]...
      [--equation TEXT]... [--prediction TEXT]... [--failure-condition TEXT]...
      [--gap-limitation TEXT] [--doi TEXT]... [--arxiv TEXT]... [--gap-url TEXT]... [--gap-paper TEXT]...
  arc runs list NAME [--history]
  arc runs status NAME RUN
  arc runs follow NAME RUN
  arc runs cancel NAME RUN
  arc runs resume NAME RUN
  arc report NAME RUN [--export FILE]
  arc providers NAME
  arc providers NAME test PROVIDER
  arc capabilities NAME
  arc doctor [--offline] [--projects DIR] [NAME]

Add --json for machine-readable output on the read and action commands.
Set ARC_API to the local base URL. The launch token is ARC_LAUNCH_TOKEN in
this process, or a prompt when a terminal is attached. It is not an argument.

``doctor`` always prints offline readiness (Python version, packaged UI,
bind defaults). Pass ``--projects DIR`` to inventory workspaces without
starting the API. Pass a workspace NAME (with ARC_API + token) to probe
providers and credential *names* only.

``workspaces upgrade`` is local filesystem only: it inspects
``<workspace>/.arc/research.sqlite``, refuses without confirmation, and never
runs during ``arc ui``. Use ``--yes`` for non-interactive confirmation.

There is no command for develop_methods, reproduce, or a registered
computation. Those names are refused. Method development for a product run
enters through the research graph's run_method_stage path only.
"""


if __name__ == "__main__":
    raise SystemExit(main())
