"""Computer-science / algorithms domain pack —  expansion via ``packs.cs``."""

from __future__ import annotations

from packs.cs.pack import cs_algorithms_pack
from packs.registry import PackBundle


def algorithm_pack() -> PackBundle:
    """Release-1 compatible entry: delegates to the  CS research pack."""
    return cs_algorithms_pack()
