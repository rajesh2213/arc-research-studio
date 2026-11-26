""" — NL chat formalisation and plain-language plan."""

from __future__ import annotations

from agents.chat_research import explain_research_plan, interpret_chat_message


def test_idea_message_can_start_run() -> None:
    result = interpret_chat_message("Compare LoRA and QLoRA adapter methods")
    assert result["entry_mode"] == "idea"
    assert result["can_start_run"] is True
    assert result["abstentions"] == []
    assert "idea-driven" in result["reply"].lower()
    assert "discovery" in result["reply"].lower() or "novelty" in result["reply"].lower()
    assert result["problem"].question.startswith("Compare LoRA")


def test_gap_message_extracts_doi() -> None:
    result = interpret_chat_message(
        "Limitation: LoRA does not address quantization memory. See DOI 10.48550/arXiv.2106.09685"
    )
    assert result["entry_mode"] == "gap"
    assert result["can_start_run"] is True
    gap = result["problem"].gap
    assert gap is not None
    assert gap.claimed_limitation
    assert any(item.kind == "doi" for item in gap.sources)
    assert "gap-driven" in result["reply"].lower()


def test_explain_mentions_no_fake_experiments() -> None:
    result = interpret_chat_message("Study low-rank adapters")
    text = explain_research_plan(result["problem"], result["formalisation"], [])
    assert "live experiments" in text.lower() or "experiments" in text.lower()
