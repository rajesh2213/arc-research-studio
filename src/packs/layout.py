"""Canonical on-disk pack layout ().

Expected directory shape::

    packs/<pack_id>/
      manifest.json          # DomainPackManifest
      ops.py                 # optional handlers (or ops/ package)
      templates/             # optional experiment template JSON files
      viz_renderers.json     # optional list of renderer ids
      tests/                 # pack acceptance tests (optional at runtime)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contracts.domain_pack import DomainPackManifest, validate_domain_pack_manifest

PACK_LAYOUT_FILES = (
    "manifest.json",
    "ops.py",
    "templates",
    "viz_renderers.json",
    "tests",
)


def describe_pack_layout() -> dict[str, Any]:
    return {
        "kind": "domain_pack_layout",
        "required": ["manifest.json"],
        "optional": ["ops.py", "ops/", "templates/", "viz_renderers.json", "tests/"],
        "manifest_kind": "domain_pack_manifest",
        "notes": [
            "Packs register through DomainPackRegistry; research_graph node list stays unchanged.",
            "Handlers bind via CapabilityInvoker; listing a pack grants nothing.",
        ],
    }


def validate_pack_directory(path: str | Path) -> dict[str, Any]:
    """Validate a pack directory. Returns a structured report; does not import ops."""
    root = Path(path)
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    if not root.is_dir():
        return {
            "ok": False,
            "path": str(root),
            "errors": [{"code": "missing_directory", "message": f"{root} is not a directory"}],
            "warnings": [],
            "manifest": None,
        }
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        errors.append({"code": "missing_manifest", "message": "manifest.json is required"})
        return {"ok": False, "path": str(root), "errors": errors, "warnings": warnings, "manifest": None}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = validate_domain_pack_manifest(raw)
    except Exception as exc:  # noqa: BLE001 — surface validation text to pack authors
        errors.append({"code": "invalid_manifest", "message": str(exc)})
        return {"ok": False, "path": str(root), "errors": errors, "warnings": warnings, "manifest": None}

    if not (root / "ops.py").is_file() and not (root / "ops").is_dir():
        warnings.append({"code": "no_ops", "message": "ops.py / ops/ absent; pack is manifest-only until handlers bind"})
    if not (root / "templates").is_dir():
        warnings.append({"code": "no_templates", "message": "templates/ absent"})
    viz = root / "viz_renderers.json"
    if viz.is_file():
        try:
            data = json.loads(viz.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
                errors.append({"code": "invalid_viz_renderers", "message": "viz_renderers.json must be a JSON string array"})
        except json.JSONDecodeError as exc:
            errors.append({"code": "invalid_viz_renderers", "message": str(exc)})
    elif manifest.visualization_renderer_ids:
        warnings.append(
            {
                "code": "viz_ids_without_file",
                "message": "manifest declares visualization_renderer_ids but viz_renderers.json is missing",
            }
        )
    return {
        "ok": not errors,
        "path": str(root),
        "errors": errors,
        "warnings": warnings,
        "manifest": manifest.record(),
        "pack_id": manifest.id,
    }


def load_manifest_file(path: str | Path) -> DomainPackManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_domain_pack_manifest(raw)


def load_templates_dir(path: str | Path) -> list[dict[str, Any]]:
    root = Path(path)
    if not root.is_dir():
        return []
    templates: list[dict[str, Any]] = []
    for file in sorted(root.glob("*.json")):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            templates.append(data)
    return templates


def load_viz_renderer_ids(path: str | Path) -> list[str]:
    file = Path(path)
    if not file.is_file():
        return []
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        return [str(item) for item in data if isinstance(item, str) and item.strip()]
    return []
