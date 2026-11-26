"""LiveFrame: per-step live observation payload for SSE / lab cockpit.

Emitted by ExperimentSession during step progress. UI selects a renderer from
``view_kind``. Frames never claim discovery; ``honesty_badge`` is mandatory.

Heartbeat frames (``event="job_heartbeat"``) are partial progress for a sandbox
``job_id``. They do not execute the job.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LIVE_FRAME_SCHEMA_VERSION = 1

LiveViewKind = Literal[
    "plot_2d",
    "scene_3d",
    "status",
    "reasoning",
    "metrics",
    "table",
    "log",
]

LIVE_VIEW_KINDS = frozenset(
    {
        "plot_2d",
        "scene_3d",
        "status",
        "reasoning",
        "metrics",
        "table",
        "log",
    }
)

HonestyBadge = Literal[
    "registered_formula",
    "synthetic_fixture",
    "simulation",
    "software_lab",
    "literature",
    "process",
    "l3_generated",
    "generated_sandbox_proposed",
    "generated_sandbox_run",
    "policy_refused",
    "catalog_registered",
    "evaluated_design_only",
    "human_gate",
    "refused",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class LiveFrame(_Model):
    schema_version: int = LIVE_FRAME_SCHEMA_VERSION
    kind: Literal["live_frame"] = "live_frame"
    session_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    domain: str = Field(min_length=1, max_length=64)
    view_kind: LiveViewKind
    payload: dict[str, Any] = Field(default_factory=dict)
    honesty_badge: HonestyBadge
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    ts: str
    partial: bool = False
    event: str = Field(default="step_progress", max_length=64)
    job_id: str | None = Field(default=None, max_length=64)

    @field_validator("view_kind")
    @classmethod
    def _view(cls, value: str) -> str:
        if value not in LIVE_VIEW_KINDS:
            raise ValueError(f"unknown view_kind: {value}")
        return value

    @field_validator("job_id")
    @classmethod
    def _job_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("job_id must be non-empty when set")
        return text

    @model_validator(mode="after")
    def _heartbeat(self) -> LiveFrame:
        if self.event == "job_heartbeat":
            if self.partial is not True:
                raise ValueError("job_heartbeat frames must be partial")
            if not self.job_id:
                raise ValueError("job_heartbeat frames require job_id")
        return self

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def make_live_frame(
    *,
    session_id: str,
    step_id: str,
    domain: str,
    view_kind: LiveViewKind,
    honesty_badge: HonestyBadge,
    payload: dict[str, Any] | None = None,
    progress_pct: float = 0.0,
    partial: bool = False,
    event: str = "step_progress",
    job_id: str | None = None,
    ts: str | None = None,
) -> LiveFrame:
    return LiveFrame(
        session_id=session_id,
        step_id=step_id,
        domain=domain,
        view_kind=view_kind,
        payload=payload or {},
        honesty_badge=honesty_badge,
        progress_pct=progress_pct,
        ts=ts or datetime.now(timezone.utc).isoformat(),
        partial=partial,
        event=event,
        job_id=job_id,
    )


def make_heartbeat_frame(
    *,
    session_id: str,
    step_id: str,
    domain: str,
    job_id: str,
    honesty_badge: HonestyBadge,
    progress_pct: float,
    payload: dict[str, Any] | None = None,
    view_kind: LiveViewKind = "status",
    ts: str | None = None,
) -> LiveFrame:
    """Partial sandbox-job progress. Does not start or execute the job."""
    return make_live_frame(
        session_id=session_id,
        step_id=step_id,
        domain=domain,
        view_kind=view_kind,
        honesty_badge=honesty_badge,
        payload=payload,
        progress_pct=progress_pct,
        partial=True,
        event="job_heartbeat",
        job_id=job_id,
        ts=ts,
    )
