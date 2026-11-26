"""Sandbox job contracts for invent-and-run.

These types name a future isolated job. Importing or validating them does not
start a container, spawn a worker, or execute model-written code.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SANDBOX_JOB_SCHEMA_VERSION = 1

SandboxJobPhase = Literal["queued", "running", "succeeded", "failed", "killed"]

SANDBOX_JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "killed"})

                                                                            
# they are not a license to run.
BLAST_RADIUS_WALL_S = (1, 7_200)
BLAST_RADIUS_CPUS = (0.1, 4.0)
BLAST_RADIUS_MEMORY_MB = (64, 8_192)
BLAST_RADIUS_EGRESS = frozenset({"none", "allowlist"})
BLAST_RADIUS_SPEND_USD = (0.0, 25.0)

_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_LANGUAGE = re.compile(r"^[a-z][a-z0-9_+-]{0,31}$")
_ENTRYPOINT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}$")
_FINGERPRINT = re.compile(r"^[a-f0-9]{64}$")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class SandboxJobError(ValueError):
    """A sandbox job or invented artifact document is malformed."""


class InventedArtifact(_Model):
    """Identity of model-proposed files. Contents are not stored or run here."""

    schema_version: int = SANDBOX_JOB_SCHEMA_VERSION
    kind: Literal["invented_artifact"] = "invented_artifact"
    artifact_id: str = Field(min_length=1, max_length=64)
    language: str = Field(min_length=1, max_length=32)
    entrypoint: str = Field(min_length=1, max_length=200)
    files_fingerprint: str = Field(min_length=64, max_length=64)

    @field_validator("artifact_id")
    @classmethod
    def _artifact_id(cls, value: str) -> str:
        text = value.strip()
        if _TOKEN.fullmatch(text) is None:
            raise ValueError("artifact_id is invalid")
        return text

    @field_validator("language")
    @classmethod
    def _language(cls, value: str) -> str:
        text = value.strip()
        if _LANGUAGE.fullmatch(text) is None:
            raise ValueError("language is invalid")
        return text

    @field_validator("entrypoint")
    @classmethod
    def _entrypoint(cls, value: str) -> str:
        text = value.strip()
        if ".." in text or "\\" in text or text.startswith("/") or _ENTRYPOINT.fullmatch(text) is None:
            raise ValueError("entrypoint must be a relative path")
        return text

    @field_validator("files_fingerprint")
    @classmethod
    def _fingerprint(cls, value: str) -> str:
        text = value.strip().lower()
        if _FINGERPRINT.fullmatch(text) is None:
            raise ValueError("files_fingerprint must be a sha256 hex digest")
        return text

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SandboxJobSpec(_Model):
    """Request to run an invented artifact inside a capped sandbox. Not a runner."""

    schema_version: int = SANDBOX_JOB_SCHEMA_VERSION
    kind: Literal["sandbox_job_spec"] = "sandbox_job_spec"
    job_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    artifact: InventedArtifact
    max_wall_s: int = Field(ge=BLAST_RADIUS_WALL_S[0], le=BLAST_RADIUS_WALL_S[1])
    max_cpus: float = Field(ge=BLAST_RADIUS_CPUS[0], le=BLAST_RADIUS_CPUS[1])
    max_memory_mb: int = Field(ge=BLAST_RADIUS_MEMORY_MB[0], le=BLAST_RADIUS_MEMORY_MB[1])
    max_egress: Literal["none", "allowlist"]
    max_spend_usd: float = Field(ge=BLAST_RADIUS_SPEND_USD[0], le=BLAST_RADIUS_SPEND_USD[1])

    @field_validator("artifact", mode="before")
    @classmethod
    def _artifact(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return InventedArtifact.model_validate(value)
        return value

    @field_validator("job_id", "step_id")
    @classmethod
    def _token(cls, value: str) -> str:
        text = value.strip()
        if _TOKEN.fullmatch(text) is None:
            raise ValueError("id is invalid")
        return text

    @field_validator("run_id")
    @classmethod
    def _run_id(cls, value: str) -> str:
        text = value.strip()
        if re.fullmatch(r"run-[a-z0-9]{8,32}", text) is None:
            raise ValueError("run_id is invalid")
        return text

    @field_validator("max_cpus", mode="before")
    @classmethod
    def _cpus(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("max_cpus is invalid")
        return float(value)

    @field_validator("max_egress")
    @classmethod
    def _egress(cls, value: str) -> str:
        if value not in BLAST_RADIUS_EGRESS:
            raise ValueError("max_egress is invalid")
        return value

    @model_validator(mode="after")
    def _no_host_exec(self) -> SandboxJobSpec:
        if self.max_egress not in BLAST_RADIUS_EGRESS:
            raise ValueError("max_egress is invalid")
        return self

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SandboxJobStatus(_Model):
    """Lifecycle record for a sandbox job. Setting status does not run the job."""

    schema_version: int = SANDBOX_JOB_SCHEMA_VERSION
    kind: Literal["sandbox_job_status"] = "sandbox_job_status"
    job_id: str = Field(min_length=1, max_length=64)
    status: SandboxJobPhase
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    message: str = Field(default="", max_length=400)

    @field_validator("job_id")
    @classmethod
    def _job_id(cls, value: str) -> str:
        text = value.strip()
        if _TOKEN.fullmatch(text) is None:
            raise ValueError("job_id is invalid")
        return text

    @field_validator("status")
    @classmethod
    def _status(cls, value: str) -> str:
        if value not in SANDBOX_JOB_STATUSES:
            raise ValueError(f"unknown sandbox job status: {value}")
        return value

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def validate_invented_artifact(data: Any) -> InventedArtifact:
    try:
        return InventedArtifact.model_validate(data)
    except Exception as exc:  # noqa: BLE001 — normalize pydantic errors
        raise SandboxJobError(str(exc)) from exc


def validate_sandbox_job_spec(data: Any) -> SandboxJobSpec:
    try:
        return SandboxJobSpec.model_validate(data)
    except Exception as exc:  # noqa: BLE001 — normalize pydantic errors
        raise SandboxJobError(str(exc)) from exc


def validate_sandbox_job_status(data: Any) -> SandboxJobStatus:
    try:
        return SandboxJobStatus.model_validate(data)
    except Exception as exc:  # noqa: BLE001 — normalize pydantic errors
        raise SandboxJobError(str(exc)) from exc
