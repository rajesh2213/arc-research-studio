#!/usr/bin/env python3
""" packaging consistency assertions for checkout and built archives.

Validates legal files, UI asset parity, and that distribution artifacts do not
contain workspaces, credentials, .env, or temporary logs.

Usage (from repo root):
  python scripts/assert_packaging.py
  python scripts/assert_packaging.py --sdist path/to/arc_research-0.1.0.tar.gz --wheel path/to/arc_research-0.1.0-py3-none-any.whl
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_RE = re.compile(r"""(?:src|href)=["'](/assets/[^"']+)["']""")
                                                               
                                                                                
FORBIDDEN_ARCHIVE_PATH_RES = (
    re.compile(r"(^|/)\.env$"),                                    
    re.compile(r"(^|/)\.env/"),
    re.compile(r"(^|/)arc-projects/"),
    re.compile(r"(^|/)ui/arc-projects/"),
    re.compile(r"(^|/)credentials\.json$"),
    re.compile(r"credential_store"),
    re.compile(r"\.arc_ui_"),
    re.compile(r"\.pytest-deps/"),
    re.compile(r"(^|/)tmp_[^/]*\.json$"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)


def check_checkout(errors: list[str]) -> None:
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt", "README.md", "pyproject.toml"):
        path = ROOT / name
        if not path.is_file():
            _fail(errors, f"missing required file: {name}")

    ui_dist = ROOT / "src" / "api" / "ui_dist"
    ui_build = ROOT / "ui" / "dist"
    index = ui_dist / "index.html"
    if not index.is_file():
        _fail(errors, f"missing packaged UI entry: {index.relative_to(ROOT)}")
        return

    html = index.read_text(encoding="utf-8")
    refs = ASSET_RE.findall(html)
    if not refs:
        _fail(errors, "packaged index.html references no /assets/* files")
    referenced = {ref.lstrip("/") for ref in refs}
    for rel in referenced:
        asset = ui_dist / rel
        if not asset.is_file():
            _fail(errors, f"packaged index references missing asset: {rel}")

                                                                           
    assets_dir = ui_dist / "assets"
    if assets_dir.is_dir():
        for path in sorted(assets_dir.iterdir()):
            if not path.is_file():
                continue
            if path.name.startswith("index-") and path.suffix in {".js", ".css"}:
                rel = f"assets/{path.name}"
                if rel not in referenced:
                    _fail(errors, f"stale unreferenced ui_dist asset: {rel}")

    if not ui_build.is_dir():
        _fail(errors, "ui/dist missing — run frontend production build before packaging")
        return

    dist_index = ui_build / "index.html"
    if not dist_index.is_file():
        _fail(errors, "ui/dist/index.html missing")
        return

                                                                        
    for path in sorted(ui_build.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ui_build)
        other = ui_dist / rel
        if not other.is_file():
            _fail(errors, f"ui_dist missing file present in ui/dist: {rel.as_posix()}")
            continue
        if _sha256(path) != _sha256(other):
            _fail(errors, f"hash mismatch ui/dist vs ui_dist: {rel.as_posix()}")

    for path in sorted(ui_dist.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ui_dist)
        other = ui_build / rel
        if not other.is_file():
            _fail(errors, f"ui/dist missing file present in ui_dist: {rel.as_posix()}")

                                                  
    for rel in (
        Path("src/api/ui_dist/index.html"),
        Path("src/prompts"),
    ):
        if not (ROOT / rel).exists():
            _fail(errors, f"missing runtime package data path: {rel.as_posix()}")


def _archive_names(archive: Path) -> list[str]:
    name = archive.name.lower()
    if name.endswith(".whl") or name.endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            return list(handle.namelist())
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive, "r:gz") as handle:
            return [member.name for member in handle.getmembers() if member.isfile()]
    raise ValueError(f"unsupported archive: {archive}")


def _read_archive_text(archive: Path, member: str) -> str:
    name = archive.name.lower()
    if name.endswith(".whl") or name.endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            return handle.read(member).decode("utf-8")
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive, "r:gz") as handle:
            extracted = handle.extractfile(member)
            if extracted is None:
                raise KeyError(member)
            return extracted.read().decode("utf-8")
    raise ValueError(f"unsupported archive: {archive}")


def check_archive(archive: Path, *, wheel: bool, errors: list[str]) -> None:
    try:
        names = _archive_names(archive)
    except (OSError, ValueError) as exc:
        _fail(errors, f"cannot read archive {archive}: {exc}")
        return

    normalized = [item.replace("\\", "/") for item in names]

    ui_index_names = [n for n in normalized if n.endswith("ui_dist/index.html")]
    if not ui_index_names:
        _fail(errors, f"{'wheel' if wheel else 'sdist'} missing packaged UI index.html: {archive.name}")

    if wheel:
        # Wheel: licensing often under *.dist-info/licenses/
        has_license = any(
            n.endswith(".dist-info/LICENSE")
            or n.endswith(".dist-info/licenses/LICENSE")
            or n.endswith("/LICENSE")
            for n in normalized
        )
        has_notice = any(
            n.endswith(".dist-info/NOTICE")
            or n.endswith(".dist-info/licenses/NOTICE")
            or n.split("/")[-1] == "NOTICE"
            for n in normalized
        )
        has_tpn = any(n.endswith("THIRD_PARTY_NOTICES.txt") for n in normalized)
        if not has_license:
            _fail(errors, f"wheel missing LICENSE: {archive.name}")
        if not has_notice:
            _fail(errors, f"wheel missing NOTICE: {archive.name}")
        if not has_tpn:
            _fail(errors, f"wheel missing THIRD_PARTY_NOTICES.txt: {archive.name}")
    else:
        has_tpn = any(n.endswith("THIRD_PARTY_NOTICES.txt") for n in normalized)
        has_license = any(n.endswith("LICENSE") for n in normalized)
        has_notice = any(n.endswith("NOTICE") for n in normalized)
        if not has_tpn:
            _fail(errors, f"sdist missing THIRD_PARTY_NOTICES.txt: {archive.name}")
        if not has_license:
            _fail(errors, f"sdist missing LICENSE: {archive.name}")
        if not has_notice:
            _fail(errors, f"sdist missing NOTICE: {archive.name}")

                                                                                    
    try:
        html = _read_archive_text(archive, ui_index_names[0]) if ui_index_names else ""
    except (OSError, KeyError, ValueError) as exc:
        _fail(errors, f"cannot read ui_dist/index.html from {archive.name}: {exc}")
        html = ""
    refs = {ref.lstrip("/") for ref in ASSET_RE.findall(html)} if html else set()
    for name in normalized:
        if "/ui_dist/assets/" not in name:
            continue
        leaf = name.rsplit("/", 1)[-1]
        if leaf.startswith("index-") and leaf.endswith((".js", ".css")):
            rel = f"assets/{leaf}"
            if refs and rel not in refs:
                _fail(errors, f"{archive.name} contains stale unreferenced UI asset: {leaf}")

    for name in normalized:
        for pattern in FORBIDDEN_ARCHIVE_PATH_RES:
            if pattern.search(name):
                _fail(errors, f"archive {archive.name} contains forbidden path: {name}")
                break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", type=Path, action="append", default=[])
    parser.add_argument("--wheel", type=Path, action="append", default=[])
    parser.add_argument("--skip-checkout", action="store_true")
    args = parser.parse_args(argv)

    errors: list[str] = []
    if not args.skip_checkout:
        check_checkout(errors)
    for path in args.sdist:
        check_archive(path, wheel=False, errors=errors)
    for path in args.wheel:
        check_archive(path, wheel=True, errors=errors)

    if errors:
        print("assert_packaging: FAIL")
        for item in errors:
            print(f"  - {item}")
        return 1
    print("assert_packaging: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
