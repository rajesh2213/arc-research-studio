"""Builtin domain packs wrapping Release-1 capability manifests ().

These packs do not change research_graph. They reshape literature / physics /
algorithm builtins into DomainPackManifest bundles for discovery and composition.
"""

from packs.builtin.algorithm import algorithm_pack
from packs.builtin.literature import literature_pack
from packs.builtin.physics import physics_pack

__all__ = ["algorithm_pack", "literature_pack", "physics_pack"]
