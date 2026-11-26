"""Domain pack SDK ().

Packs extend ARC via manifests + CapabilityInvoker handlers — they do not add
nodes to ``research_graph``. Enabling a pack never invents owner authorization.
"""

from packs.composition import ComposedPackSet, compose_packs, select_packs
from packs.cs import cs_algorithms_pack, investigate_algorithm_idea, run_algorithm_benchmarks
from packs.invention import invention_workflow_pack, run_breakthrough_invention, run_cross_pack_demo
from packs.molecular import investigate_molecule, molecular_chemistry_pack
from packs.physics import (
    LabSession,
    investigate_physics_theory,
    physics_lab_pack,
    resim_with_parameters,
    run_lab_simulation,
)
from packs.planner import plan_pack_composition
from packs.registry import DomainPackRegistry, PackBundle, builtin_pack_registry, discover_pack_directories
from packs.layout import PACK_LAYOUT_FILES, describe_pack_layout, validate_pack_directory

__all__ = [
    "ComposedPackSet",
    "DomainPackRegistry",
    "LabSession",
    "PACK_LAYOUT_FILES",
    "PackBundle",
    "builtin_pack_registry",
    "compose_packs",
    "cs_algorithms_pack",
    "describe_pack_layout",
    "discover_pack_directories",
    "invention_workflow_pack",
    "investigate_algorithm_idea",
    "investigate_molecule",
    "investigate_physics_theory",
    "molecular_chemistry_pack",
    "physics_lab_pack",
    "plan_pack_composition",
    "resim_with_parameters",
    "run_algorithm_benchmarks",
    "run_breakthrough_invention",
    "run_cross_pack_demo",
    "run_lab_simulation",
    "select_packs",
    "validate_pack_directory",
]
