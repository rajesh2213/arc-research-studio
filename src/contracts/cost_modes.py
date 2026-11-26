"""Cost-mode profiles ().

Profiles declare intended depth. They do not authorize spend, providers, or
experiments. Product defaults remain Release-1-safe until owner decisions land.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.enums import COST_MODES, CostMode
from contracts.versions import COST_MODE_SCHEMA_VERSION


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class CostModeProfile(_Model):
    """Declarative depth controls for a cost mode."""

    schema_version: int = COST_MODE_SCHEMA_VERSION
    mode: CostMode
    title: str
    max_live_connector_queries: int = Field(ge=0)
    prefer_cheap_models: bool
    allow_strong_reasoner: bool
    max_refinement_rounds: int = Field(ge=0)
    require_coverage_disclosure: bool = True
    notes: str

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


COST_MODE_PROFILES: dict[CostMode, CostModeProfile] = {
    "economical": CostModeProfile(
        mode="economical",
        title="Economical",
        max_live_connector_queries=3,
        prefer_cheap_models=True,
        allow_strong_reasoner=False,
        max_refinement_rounds=0,
        require_coverage_disclosure=True,
        notes="Reduced source depth and model strength; report must disclose lower coverage. Never claim high-rigor equivalence.",
    ),
    "balanced": CostModeProfile(
        mode="balanced",
        title="Balanced",
        max_live_connector_queries=10,
        prefer_cheap_models=True,
        allow_strong_reasoner=True,
        max_refinement_rounds=1,
        require_coverage_disclosure=True,
        notes="Default product depth once live features are owner-enabled.",
    ),
    "high_rigor": CostModeProfile(
        mode="high_rigor",
        title="High rigor",
        max_live_connector_queries=30,
        prefer_cheap_models=False,
        allow_strong_reasoner=True,
        max_refinement_rounds=3,
        require_coverage_disclosure=True,
        notes="Deeper retrieval and stronger models; higher cost must remain visible.",
    ),
}


def get_cost_mode_profile(mode: CostMode) -> CostModeProfile:
    if mode not in COST_MODES:
        raise ValueError(f"unknown cost mode: {mode!r}")
    return COST_MODE_PROFILES[mode]


DEFAULT_COST_MODE: CostMode = "balanced"
