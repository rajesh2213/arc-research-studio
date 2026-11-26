"""LT-02 — scholarly search connector behind grants with fixtures."""

from __future__ import annotations

from dataclasses import dataclass

from agents.scholarly_search import search_scholarly


@dataclass
class _Decision:
    allowed: bool
    reason: str = "granted"


class _Auth:
    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed
        self.calls: list[tuple[str, str]] = []

    def check_literature_source(self, source: str, action: str) -> _Decision:
        self.calls.append((source, action))
        return _Decision(self.allowed, "granted" if self.allowed else "no_grant")


def test_refuses_without_grant() -> None:
    result = search_scholarly(query="LoRA", authorizer=_Auth(False))
    assert result["status"] == "refused"
    assert result["network_used"] is False
    assert result["results"] == []


def test_fixture_search_and_cache() -> None:
    auth = _Auth(True)
    cache: dict = {}
    fixtures = {"lora adapters": [{"title": "LoRA", "year": 2021}]}
    first = search_scholarly(
        query="LoRA adapters",
        authorizer=auth,
        recorded_responses=fixtures,
        cache=cache,
    )
    assert first["status"] == "ok"
    assert first["cached"] is False
    assert first["network_used"] is False
    second = search_scholarly(
        query="LoRA adapters",
        authorizer=auth,
        recorded_responses=fixtures,
        cache=cache,
    )
    assert second["cached"] is True
    assert auth.calls == [("external_scholarly", "search"), ("external_scholarly", "search")]


def test_live_network_flag_still_refuses() -> None:
    result = search_scholarly(query="q", authorizer=_Auth(True), allow_network=True)
    assert result["status"] == "refused"
    assert result["code"] == "live_network_disabled_in_connector"
