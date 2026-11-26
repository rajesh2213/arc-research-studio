"""Apply cost-mode profiles to runnable research limits ()."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from contracts.cost_modes import COST_MODE_PROFILES, DEFAULT_COST_MODE, get_cost_mode_profile
from contracts.enums import COST_MODES, CostMode


@dataclass(frozen=True)
class CostModePolicy:
    """Runtime limits derived from a cost mode — never claims rigor equivalence."""

    mode: CostMode
    title: str
    max_live_connector_queries: int
    max_gather_queries: int
    max_subquestions: int
    max_refinement_rounds: int
    max_candidates: int
    prefer_cheap_models: bool
    allow_strong_reasoner: bool
    coverage_label: str
    coverage_disclosure: str
    require_coverage_disclosure: bool = True

    def record(self) -> dict[str, Any]:
        return asdict(self)

    def graph_overrides(self) -> dict[str, Any]:
        """Keyword overrides safe to merge into ``build_research_graph`` / entry options."""
        return {
            "max_refinement_rounds": max(1, self.max_refinement_rounds),
            "max_subquestions": self.max_subquestions,
            "max_candidates": self.max_candidates,
            "cost_mode_policy": self.record(),
        }


_GATHER_CAPS: dict[CostMode, int] = {"economical": 2, "balanced": 6, "high_rigor": 16}
_SUBQ_CAPS: dict[CostMode, int] = {"economical": 2, "balanced": 4, "high_rigor": 6}
_CANDIDATE_CAPS: dict[CostMode, int] = {"economical": 1, "balanced": 1, "high_rigor": 3}
_COVERAGE: dict[CostMode, tuple[str, str]] = {
    "economical": (
        "reduced",
        "Economical mode uses fewer sources, cheaper models, and earlier stopping. "
        "Coverage is intentionally lower than balanced/high_rigor — do not treat results as rigor-equivalent.",
    ),
    "balanced": (
        "standard",
        "Balanced mode is the default product depth. It is not equivalent to high_rigor coverage.",
    ),
    "high_rigor": (
        "extended",
        "High-rigor mode increases retrieval depth, model strength, and refinement. Higher token cost must remain visible.",
    ),
}


def normalize_cost_mode(value: str | None) -> CostMode:
    if value in COST_MODES:
        return value  # type: ignore[return-value]
    return DEFAULT_COST_MODE


def resolve_cost_mode_policy(mode: str | None = None) -> CostModePolicy:
    resolved = normalize_cost_mode(mode)
    profile = get_cost_mode_profile(resolved)
                                                                                  
                                                                             
    rounds = max(1, profile.max_refinement_rounds)
    label, disclosure = _COVERAGE[resolved]
    return CostModePolicy(
        mode=resolved,
        title=profile.title,
        max_live_connector_queries=profile.max_live_connector_queries,
        max_gather_queries=_GATHER_CAPS[resolved],
        max_subquestions=_SUBQ_CAPS[resolved],
        max_refinement_rounds=rounds,
        max_candidates=_CANDIDATE_CAPS[resolved],
        prefer_cheap_models=profile.prefer_cheap_models,
        allow_strong_reasoner=profile.allow_strong_reasoner,
        coverage_label=label,
        coverage_disclosure=disclosure,
        require_coverage_disclosure=profile.require_coverage_disclosure,
    )


def coverage_rank(label: str) -> int:
    order = {"reduced": 0, "standard": 1, "extended": 2}
    return order.get(label, -1)


                                                              
COST_MODE_CONTRACTS = COST_MODE_PROFILES
