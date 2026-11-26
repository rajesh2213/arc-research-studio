"""Physics domain pack —  interactive lab via ``packs.physics``."""

from __future__ import annotations

from packs.physics.pack import physics_lab_pack
from packs.registry import PackBundle


def physics_pack() -> PackBundle:
    """Release-1 compatible entry: delegates to the  physics lab pack."""
    return physics_lab_pack()
