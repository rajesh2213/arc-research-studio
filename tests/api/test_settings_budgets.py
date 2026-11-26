"""Unit tests for settings_budgets validation (no HTTP wiring required)."""

from __future__ import annotations

import importlib.util
import sys
from decimal import Decimal
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_SPEC = importlib.util.spec_from_file_location(
    "arc_settings_budgets",
    _SRC / "api" / "settings_budgets.py",
)
assert _SPEC and _SPEC.loader
_settings_budgets = importlib.util.module_from_spec(_SPEC)
sys.modules["arc_settings_budgets"] = _settings_budgets
_SPEC.loader.exec_module(_settings_budgets)

public_budget_settings = _settings_budgets.public_budget_settings
replace_budgets = _settings_budgets.replace_budgets

from config.workspace import WorkspaceConfig, WorkspaceConfigError


def _config(**budgets: object) -> WorkspaceConfig:
    base = WorkspaceConfig()
    record = base.model_dump(mode="json")
    record["budgets"] = {**record["budgets"], **budgets}
    return WorkspaceConfig.model_validate(record)


def test_replace_budgets_applies_max_spend() -> None:
    config = _config(max_concurrent_runs=1)
    updated = replace_budgets(config, {"max_spend_usd": 25.0})
    assert updated.budgets.max_spend_usd == 25.0
    assert updated.budgets.max_concurrent_runs == 1


def test_replace_budgets_rejects_concurrency_without_ack() -> None:
    config = _config(max_concurrent_runs=1)
    with pytest.raises(WorkspaceConfigError) as exc:
        replace_budgets(config, {"max_concurrent_runs": 3})
    assert any(item.get("field") == "acknowledge_concurrency" for item in exc.value.errors)


def test_replace_budgets_allows_concurrency_with_ack() -> None:
    config = _config(max_concurrent_runs=1)
    updated = replace_budgets(
        config,
        {"max_concurrent_runs": 2, "acknowledge_concurrency": True},
    )
    assert updated.budgets.max_concurrent_runs == 2


def test_public_budget_settings_labels_pricing_estimate_override() -> None:
    config = _config()
    record = config.model_dump(mode="json")
    record["pricing"] = {
        "prices": {
            "lab": {
                "local-7b": {
                    "currency": "USD",
                    "tokens_per_unit": 1_000_000,
                    "input_price": "0.50",
                    "output_price": "1.50",
                    "request_price": "0",
                }
            }
        },
        "allow_unpriced": [],
    }
    config = WorkspaceConfig.model_validate(record)
    public = public_budget_settings(config)
    assert public["pricing"]["read_only"] is True
    assert public["spend"]["actual_metered_cost"] is None
    assert public["spend"]["spend_basis"] == "estimate_from_user_prices"
    assert public["pricing"]["prices"]["lab"]["local-7b"]["label"] == "estimate_override"


def test_public_budget_settings_accepts_metered_only_when_provided() -> None:
    config = _config()
    public = public_budget_settings(config, metered_spend_usd=Decimal("1.23"))
    assert public["spend"]["spend_basis"] == "actual_metered"
    assert public["spend"]["actual_metered_cost"] == "1.23"