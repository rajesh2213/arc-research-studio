"""Projects-root diagnostics for ``arc doctor`` ().

Does not change default projects-root resolution. Warns only when two
distinct directory trees both look like ARC projects roots.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_ROOT_NAME = "arc-projects"
UI_NESTED_ROOT = Path("ui") / "arc-projects"


@dataclass(frozen=True)
class ProjectsRootWarning:
    """Human-readable dual-root warning lines (no workspace contents)."""

    active_root: Path
    alternate_root: Path
    active_workspace_count: int
    alternate_workspace_count: int
    lines: tuple[str, ...]


def _workspace_names(root: Path) -> list[str] | None:
    """Return workspace directory names, or None if the root is unreadable."""
    try:
        if not root.is_dir():
            return None
        names: list[str] = []
        for path in sorted(root.iterdir()):
            try:
                if path.is_dir() and (path / "arc-workspace.json").is_file():
                    names.append(path.name)
            except OSError:
                continue
        return names
    except OSError:
        return None


def _same_directory(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def candidate_roots(checkout: Path) -> tuple[Path, Path]:
    """Return (repo-root arc-projects, ui/arc-projects) candidates."""
    return (checkout / DEFAULT_ROOT_NAME, checkout / UI_NESTED_ROOT)


def diagnose_projects_roots(
    *,
    checkout: Path,
    active_root: Path | None = None,
) -> ProjectsRootWarning | None:
    """Warn when both candidate roots exist as distinct directories with data.

    ``active_root`` is the projects directory the operator intends to use
    (from ``--projects`` or the ``arc ui`` default). When omitted, the
    checkout-relative default ``arc-projects`` is treated as active if it
    exists, otherwise ``ui/arc-projects``.
    """
    primary, nested = candidate_roots(checkout)
    primary_names = _workspace_names(primary)
    nested_names = _workspace_names(nested)

    primary_ok = primary_names is not None
    nested_ok = nested_names is not None
    if not primary_ok and not nested_ok:
        return None
    if primary_ok and nested_ok and _same_directory(primary, nested):
        return None
    if not (primary_ok and nested_ok):
        return None

                                     
    if active_root is not None:
        try:
            active = active_root.resolve()
        except OSError:
            active = active_root
    else:
        active = primary.resolve() if primary_ok else nested.resolve()

    try:
        primary_res = primary.resolve()
        nested_res = nested.resolve()
    except OSError:
        return ProjectsRootWarning(
            active_root=active,
            alternate_root=nested if primary_ok else primary,
            active_workspace_count=0,
            alternate_workspace_count=0,
            lines=(
                "warning: both arc-projects and ui/arc-projects appear present,",
                "but one path could not be resolved for comparison.",
                "remediation: pass an explicit projects directory to arc ui /",
                "  arc doctor --projects DIR and avoid the alternate path.",
            ),
        )

    if active == primary_res:
        alternate = nested_res
        active_count = len(primary_names or [])
        alternate_count = len(nested_names or [])
        active_label = str(primary_res)
        alternate_label = str(nested_res)
    elif active == nested_res:
        alternate = primary_res
        active_count = len(nested_names or [])
        alternate_count = len(primary_names or [])
        active_label = str(nested_res)
        alternate_label = str(primary_res)
    else:
                                                                            
        alternate = nested_res if active != nested_res else primary_res
        active_count = len(_workspace_names(Path(active)) or [])
        alternate_count = len(nested_names or [])
        active_label = str(active)
        alternate_label = str(alternate)

                                                                           
                                                          
    lines = (
        "warning: two ARC projects roots exist with different paths",
        f"  active (this command): {active_label}",
        f"    workspaces with arc-workspace.json: {active_count}",
        f"  alternate (not used by this command): {alternate_label}",
        f"    workspaces with arc-workspace.json: {alternate_count}",
        "  risk: Settings/corpus configured in one root will not appear when",
        "  you launch the other. Do not merge or delete roots automatically.",
        "  remediation: always pass the same directory to arc ui and",
        "  arc doctor --projects, e.g. `arc ui ui/arc-projects 8765`.",
    )
    return ProjectsRootWarning(
        active_root=Path(active_label),
        alternate_root=Path(alternate_label),
        active_workspace_count=active_count,
        alternate_workspace_count=alternate_count,
        lines=lines,
    )
