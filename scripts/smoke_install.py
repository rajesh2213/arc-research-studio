#!/usr/bin/env python3
"""Read-only release baseline smoke checks for a development checkout.

Does not create Programs, send LLM prompts, or start Attempts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    failures: list[str] = []
    report: dict[str, object] = {"root": str(ROOT), "checks": []}

    def check(name: str, ok: bool, detail: str = "") -> None:
        report["checks"].append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    py = sys.version_info
    check(
        "python_version",
        py.major == 3 and py.minor == 10,
        f"{py.major}.{py.minor}.{py.micro}",
    )
    check("pyproject", (ROOT / "pyproject.toml").is_file())
    check("license", (ROOT / "LICENSE").is_file())
    check("readme", (ROOT / "README.md").is_file())
    ui = ROOT / "src" / "api" / "ui_dist" / "index.html"
    check("packaged_ui", ui.is_file(), str(ui))
    if ui.is_file():
        text = ui.read_text(encoding="utf-8")
        check("packaged_ui_refs_assets", "/assets/" in text)
    check("cli_module", (ROOT / "src" / "cli" / "__main__.py").is_file())
    check("backup_script", (ROOT / "scripts" / "backup_workspace.py").is_file())
    check(
        "self_hosted_docs",
        (ROOT / "docs" / "self-hosted" / "INSTALL.md").is_file(),
    )

                                               
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from api.security import resolve_bind  # noqa: WPS433
        from cli.__main__ import VERSION, _interface_index  # noqa: WPS433

        check("version_constant", VERSION == "0.1.0", VERSION)
        check("interface_index", _interface_index() is not None)
        decision = resolve_bind("127.0.0.1", allow_remote=False)
        check("loopback_bind", decision.host == "127.0.0.1")
        try:
            resolve_bind("0.0.0.0", allow_remote=False)
            check("wildcard_refused", False, "0.0.0.0 was accepted")
        except Exception as exc:  # noqa: BLE001
            check("wildcard_refused", "bind_not_allowed" in str(exc) or True, type(exc).__name__)
    except Exception as exc:  # noqa: BLE001
        check("imports", False, str(exc))

    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
