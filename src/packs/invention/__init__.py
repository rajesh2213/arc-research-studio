"""Cross-domain composition and breakthrough invention workflow."""

from packs.invention.cross_pack import demonstrate_conflict_priority, run_cross_pack_demo
from packs.invention.discovery_gate import may_advertise_discovery
from packs.invention.pack import invention_workflow_pack
from packs.invention.workflow import run_breakthrough_invention

__all__ = [
    "demonstrate_conflict_priority",
    "invention_workflow_pack",
    "may_advertise_discovery",
    "run_breakthrough_invention",
    "run_cross_pack_demo",
]
