"""Universal-engine feature flags and product defaults.

L2 local scientific is open by default. L3 / generated_code / secure_execution
follow container isolation and owner decisions D85/D86. L4 remote stays false. Live paid spend
ceiling defaults to D81-01 (USD $25).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from contracts.enums import COST_MODES, ENTRY_MODES, CostMode, EntryMode
from contracts.owner_decisions import LIVE_PROVIDER_SPEND_CEILING_USD
from contracts.versions import FEATURE_FLAGS_SCHEMA_VERSION

PROPOSED_WORKSPACE_SECTION = "universal_engine"
SIDECAR_FILENAME = "arc-universal-engine.json"


class FeatureFlagError(ValueError):
    """Invalid universal-engine feature flag document."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = [dict(item) for item in errors]
        lines = [f"  {item['field']}: {item['message']}" for item in self.errors]
        super().__init__("Universal-engine feature flags are invalid:\n" + "\n".join(lines))


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class UniversalEngineFlags(_Model):
    """Product default flag document for the universal engine."""

    schema_version: int = FEATURE_FLAGS_SCHEMA_VERSION
    kind: str = "universal_engine_flags"

    entry_modes_enabled: bool = True
    default_entry_mode: EntryMode = "idea"
    default_cost_mode: CostMode = "balanced"
    chat_workspace_enabled: bool = True
    interventions_enabled: bool = True
    evidence_store_enabled: bool = True

    live_scholarly_connectors_enabled: bool = True
    live_web_search_enabled: bool = True
    live_provider_path_enabled: bool = True
    live_provider_spend_ceiling_usd: float = Field(default=LIVE_PROVIDER_SPEND_CEILING_USD, ge=0.0)

    l1_experiment_execution_enabled: bool = True
    l2_local_scientific_execution_enabled: bool = True
    l3_isolated_execution_enabled: bool = True
    l4_remote_execution_enabled: bool = False
    secure_execution_enabled: bool = True
    generated_code_execution_enabled: bool = True
    max_experiment_budget: int = Field(default=1, ge=0, le=1_000_000)

    interactive_lab_enabled: bool = True
    domain_packs_enabled: bool = True

    invent_and_run_enabled: bool = False

    independent_verification_claims_enabled: bool = True

    known_limitations: list[str] = Field(
        default_factory=lambda: [
            "D81-02 opens L2 local scientific.",
            "container isolation accepted; D85-01/D86-01 open L3/generated_code/secure_execution (container-mapped only).",
            "L4 remote/HPC remains denied. Generated code never runs in-process on L1/L2.",
            f"Live paid providers capped at USD ${LIVE_PROVIDER_SPEND_CEILING_USD:.2f} (D81-01) unless workspace raises with owner evidence.",
            "Independence advertising still requires second_provider or human_attestation evidence.",
            "Discovery advertising is claim-scoped; product-wide breakthrough ads are forbidden.",
            "arc-workspace.json does not yet carry this section; fingerprints remain Release-1 stable.",
            "invent_and_run_enabled defaults off; invent-lab profile may enable sandbox invent-and-run (fake/Docker; no host exec).",
        ]
    )

    @field_validator("default_entry_mode")
    @classmethod
    def _entry(cls, value: EntryMode) -> EntryMode:
        if value not in ENTRY_MODES:
            raise ValueError("invalid default_entry_mode")
        return value

    @field_validator("default_cost_mode")
    @classmethod
    def _cost(cls, value: CostMode) -> CostMode:
        if value not in COST_MODES:
            raise ValueError("invalid default_cost_mode")
        return value

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def proposed_workspace_section(self) -> dict[str, Any]:
        return {PROPOSED_WORKSPACE_SECTION: self.record()}


DEFAULT_UNIVERSAL_ENGINE_FLAGS = UniversalEngineFlags()


def validate_universal_engine_flags(data: Any) -> UniversalEngineFlags:
    if not isinstance(data, dict):
        raise FeatureFlagError([{"field": "(root)", "code": "type", "message": "flags must be a JSON object"}])
    try:
        return UniversalEngineFlags.model_validate(data)
    except ValidationError as exc:
        errors = []
        for item in exc.errors(include_url=False, include_input=False, include_context=False):
            loc = ".".join(str(part) for part in item["loc"]) or "(root)"
            message = item["msg"]
            if item["type"] == "extra_forbidden":
                message = "unknown field; remove it or correct the spelling"
            elif message.startswith("Value error, "):
                message = message[len("Value error, ") :]
            errors.append({"field": loc, "code": item["type"], "message": message})
        raise FeatureFlagError(errors) from None


def release1_safe_violations(flags: UniversalEngineFlags) -> list[dict[str, str]]:
    """Residual hard denials after container isolation + D85/D86: L4 remote stays false."""
    violations: list[dict[str, str]] = []
    if flags.l4_remote_execution_enabled is True:
        violations.append(
            {
                "field": "l4_remote_execution_enabled",
                "code": "release1_unsafe_default",
                "message": "l4_remote_execution_enabled must be false (L4 not in D85/D86 scope)",
            }
        )
    return violations


def assert_release1_safe_defaults(flags: UniversalEngineFlags | None = None) -> UniversalEngineFlags:
    checked = flags if flags is not None else DEFAULT_UNIVERSAL_ENGINE_FLAGS
    violations = release1_safe_violations(checked)
    if violations:
        raise FeatureFlagError(violations)
    return checked


def load_flags_from_mapping(data: dict[str, Any] | None) -> UniversalEngineFlags:
    if data is None:
        return DEFAULT_UNIVERSAL_ENGINE_FLAGS
    if PROPOSED_WORKSPACE_SECTION in data and isinstance(data[PROPOSED_WORKSPACE_SECTION], dict):
        return validate_universal_engine_flags(data[PROPOSED_WORKSPACE_SECTION])
    if data.get("kind") == "universal_engine_flags" or "schema_version" in data:
        return validate_universal_engine_flags(data)
    return DEFAULT_UNIVERSAL_ENGINE_FLAGS


def load_flags_sidecar(workspace_root: str | Path) -> UniversalEngineFlags:
    path = Path(workspace_root) / SIDECAR_FILENAME
    if not path.is_file():
        return DEFAULT_UNIVERSAL_ENGINE_FLAGS
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FeatureFlagError(
            [{"field": "(file)", "code": "type", "message": f"{SIDECAR_FILENAME} must contain a JSON object"}]
        )
    return load_flags_from_mapping(raw)


def save_flags_sidecar(workspace_root: str | Path, flags: UniversalEngineFlags | dict[str, Any]) -> Path:
    """Persist workspace invent/universal-engine flags. Does not execute code."""
    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)
    if isinstance(flags, UniversalEngineFlags):
        body = flags.record()
    else:
        body = validate_universal_engine_flags(flags).record()
    body.setdefault("kind", "universal_engine_flags")
    path = root / SIDECAR_FILENAME
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
