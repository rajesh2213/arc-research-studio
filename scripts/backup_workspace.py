#!/usr/bin/env python3
"""Copy one ARC projects-directory workspace into a backup folder.

Safe-mode backup for release baseline:

* Stop ``arc ui`` / the API process before running this script.
* Copies only the named workspace under the projects root.
* Does not read or print credential values.
* Does not hold ProgramStore locks (process must be stopped).
* Refuses to overwrite an existing destination unless ``--force``.

This is a filesystem copy, not a transactional multi-store snapshot while
ARC is running. For live backups, shut down ARC first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--projects",
        required=True,
        help="Projects directory (the directory passed to `arc ui`)",
    )
    parser.add_argument(
        "--workspace",
        required=True,
        help="Workspace name under the projects directory",
    )
    parser.add_argument(
        "--dest",
        required=True,
        help="Destination directory (created; must not exist unless --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing destination directory",
    )
    args = parser.parse_args(argv)

    projects = Path(args.projects).resolve()
    workspace = projects / args.workspace
    dest = Path(args.dest).resolve()

    if not projects.is_dir():
        print(f"projects directory not found: {projects}", file=sys.stderr)
        return 2
    if not workspace.is_dir() or not (workspace / "arc-workspace.json").is_file():
        print(
            f"workspace not found or missing arc-workspace.json: {workspace}",
            file=sys.stderr,
        )
        return 2
    if dest.exists():
        if not args.force:
            print(f"destination exists (pass --force to replace): {dest}", file=sys.stderr)
            return 2
        shutil.rmtree(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(workspace, dest)

    manifest = {
        "kind": "arc_workspace_backup",
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_projects": str(projects),
        "source_workspace": args.workspace,
        "destination": str(dest),
        "includes": [
            "arc-workspace.json",
            ".arc/ (SQLite research store + artifacts)",
            "conversations/",
            "programs/ (Programs, Architect, research resources under Program trees)",
            "lineage/ (when present)",
            "other workspace-local directories present at copy time",
        ],
        "excludes_note": (
            "Credential *values* are not stored in the workspace; only reference "
            "names appear in arc-workspace.json. Reconfigure credentials after restore."
        ),
        "consistency": "offline_copy_after_shutdown",
    }
    (dest / "ARC_BACKUP_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "backup": str(dest), "manifest": "ARC_BACKUP_MANIFEST.json"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
