"""C1 — Chat-to-Architect intent, objective, proposal, refinement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from conversations.store import ConversationStore
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.chat_architect import (
    INTENT_CLARIFICATION_REQUIRED,
    INTENT_CONVERSATION,
    INTENT_PLAN_REFINEMENT,
    INTENT_RESEARCH_EXPLORATION,
    INTENT_RESEARCH_PLAN_REQUEST,
    INTENT_UNSUPPORTED_ACTION,
    ChatArchitectService,
    assess_chat_intent,
    present_architect_proposal,
    resolve_research_objective,
)
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from providers import ScriptedModelProvider


def _multi_decision(**overrides: Any) -> dict[str, Any]:
    body = {
        "decision": "multi_agent_proposed",
        "rationale": "Complementary workstreams benefit from parallel seats.",
        "clarification_questions": [],
        "plan": {
            "coordination_pattern": "independent_exploration",
            "summary": "Two explorers cover distinct angles.",
            "seat_intents": [
                {
                    "role": "researcher",
                    "title": "Explorer A",
                    "mandate": "Investigate mechanism A.",
                    "task_title": "Explore A",
                    "task_instructions": "Gather evidence for A.",
                },
                {
                    "role": "analyst",
                    "title": "Explorer B",
                    "mandate": "Investigate mechanism B.",
                    "task_title": "Explore B",
                    "task_instructions": "Gather evidence for B.",
                },
            ],
        },
    }
    body.update(overrides)
    return body


def _stack(tmp_path: Path, *, decisions: list | None = None):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    program = programs.create_program(
        title="C1",
        objective="Coordinate research",
        coordination_mode="independent_exploration",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = program["program_id"]
    architect.enable(program_id, mandate="Coordinate research.")
    provider = ScriptedModelProvider(decisions or [_multi_decision(), _multi_decision()])
    conversations = ConversationStore(root)
    service = ChatArchitectService(
        programs,
        architect=architect,
        provider=provider,
        conversations=conversations,
    )
    return {
        "programs": programs,
        "architect": architect,
        "provider": provider,
        "conversations": conversations,
        "service": service,
        "program_id": program_id,
        "root": root,
    }


                                                                                 


def test_ordinary_question_stays_conversation() -> None:
    intent = assess_chat_intent("What is retrieval-augmented generation?")
    assert intent["intent"] == INTENT_CONVERSATION


def test_exploration_does_not_request_plan() -> None:
    intent = assess_chat_intent(
        "I am thinking about researching memory-efficient transformers."
    )
    assert intent["intent"] == INTENT_RESEARCH_EXPLORATION


def test_explicit_plan_request() -> None:
    intent = assess_chat_intent(
        "Create a research plan for evaluating memory-efficient transformers on consumer GPUs."
    )
    assert intent["intent"] == INTENT_RESEARCH_PLAN_REQUEST


def test_ambiguous_plan_request_asks_clarification() -> None:
    intent = assess_chat_intent("Create a research plan.")
    assert intent["intent"] == INTENT_CLARIFICATION_REQUIRED
    assert "clarification_question" in intent


def test_unsupported_execution_request() -> None:
    intent = assess_chat_intent("Run the experiment now.")
    assert intent["intent"] == INTENT_UNSUPPORTED_ACTION


def test_refine_without_prior_plan_needs_clarification() -> None:
    intent = assess_chat_intent("Refine the previous research proposal to focus on latency.")
    assert intent["intent"] == INTENT_CLARIFICATION_REQUIRED


def test_refine_with_prior_plan() -> None:
    intent = assess_chat_intent(
        "Refine the plan to focus on inference latency.",
        has_prior_plan=True,
        explicit_plan_id="aplan-abc1234567890ab",
    )
    assert intent["intent"] == INTENT_PLAN_REFINEMENT


                                                                                 


def test_objective_preserves_original_and_normalized() -> None:
    text = "Create a research plan for evaluating memory-efficient transformers."
    obj = resolve_research_objective(text, conversation_id="conv-1", message_id="msg-1")
    assert obj["original_objective"] == text
    assert "memory-efficient transformers" in obj["normalized_objective"]
    assert obj["fields"]["research_objective"]["origin"] == "user_stated"
    assert obj["ready_for_planning"] is True
    assert obj["provenance"]["conversation_id"] == "conv-1"


def test_objective_missing_substance() -> None:
    obj = resolve_research_objective("Create a research plan")
    assert obj["ready_for_planning"] is False
    assert "research_objective" in obj["missing"]


                                                                                 


def test_plan_request_invokes_architect_and_persists(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    thread = ctx["conversations"].create(title="C1")
    result = ctx["service"].handle_turn(
        ctx["program_id"],
        text=(
            "Create a research plan for evaluating memory-efficient transformers "
            "under consumer GPU constraints."
        ),
        conversation_id=thread["conversation_id"],
        idempotency_key="c1-plan-1",
    )
    assert result["intent"]["intent"] == INTENT_RESEARCH_PLAN_REQUEST
    assert result["plan_id"]
    assert result["approved"] is False
    assert result["armed"] is False
    assert result["verified"] is False
    assert result["plan_status"] == "proposed"
    plan = ctx["architect"].get_plan(ctx["program_id"], result["plan_id"])
    assert plan["status"] == "proposed"
    assert plan["approved_at"] is None
    assert "Plan id:" in result["reply"]
    assert "Explorer A" in result["reply"]
                               
    stored = ctx["conversations"].get(thread["conversation_id"])
    assert stored["resource_refs"]["architect_plan_id"] == result["plan_id"]
    assert stored["program_id"] == ctx["program_id"] or stored["resource_refs"].get(
        "program_id"
    )


def test_idempotent_retry_does_not_duplicate_proposal(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    text = (
        "Create a research plan for comparing quantized baselines on edge devices "
        "with fixed latency budgets."
    )
    a = ctx["service"].handle_turn(
        ctx["program_id"], text=text, idempotency_key="idem-c1-2"
    )
    b = ctx["service"].handle_turn(
        ctx["program_id"], text=text, idempotency_key="idem-c1-2"
    )
    assert a["operation_id"] == b["operation_id"]
    assert a["plan_id"] == b["plan_id"]
    plans = ctx["architect"].list_plans(ctx["program_id"])
    assert len(plans) == 1


def test_ordinary_turn_does_not_create_plan(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    result = ctx["service"].handle_turn(
        ctx["program_id"],
        text="Explain how Bayesian optimization works.",
        idempotency_key="c1-chat-1",
    )
    assert result["intent"]["intent"] == INTENT_CONVERSATION
    assert result["plan_id"] is None
    assert ctx["architect"].list_plans(ctx["program_id"]) == []


def test_unsupported_does_not_execute(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    result = ctx["service"].handle_turn(
        ctx["program_id"],
        text="Approve the plan and run the experiment now.",
        idempotency_key="c1-block-1",
    )
    assert result["intent"]["intent"] == INTENT_UNSUPPORTED_ACTION
    assert result["status"] == "blocked"
    assert ctx["architect"].list_plans(ctx["program_id"]) == []


def test_clarification_preserves_context_without_plan(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    result = ctx["service"].handle_turn(
        ctx["program_id"],
        text="Help me develop this into a research project.",
        idempotency_key="c1-clarify-1",
    )
                                                                                      
    assert result["plan_id"] is None
    assert result["intent"]["intent"] in {
        INTENT_CLARIFICATION_REQUIRED,
        INTENT_RESEARCH_EXPLORATION,
        INTENT_RESEARCH_PLAN_REQUEST,
    }
    if result["intent"]["intent"] == INTENT_RESEARCH_PLAN_REQUEST:
                                                                                          
        assert result["status"] in {"clarification_required", "proposed"}


def test_presentation_does_not_invent_seats() -> None:
    summary = present_architect_proposal(
        {
            "decision": "multi_agent_proposed",
            "rationale": "Because.",
            "plan": {
                "plan_id": "aplan-aaaaaaaaaaaaaaaa",
                "summary": "Study X",
                "status": "proposed",
                "coordination_pattern": "independent_exploration",
                "seat_intents": [{"title": "Only Seat", "mandate": "Do the thing."}],
            },
        }
    )
    assert "Only Seat" in summary
    assert "Fabricated Seat" not in summary
    assert "not approved" in summary.lower()


def test_refinement_creates_new_proposal(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    first = ctx["service"].handle_turn(
        ctx["program_id"],
        text=(
            "Create a research plan for evaluating memory-efficient transformers "
            "on server-class GPUs."
        ),
        idempotency_key="c1-ref-base",
    )
    assert first["plan_id"]
    second = ctx["service"].handle_turn(
        ctx["program_id"],
        text="Refine the plan to focus more on inference latency on consumer GPUs.",
        plan_id=first["plan_id"],
        idempotency_key="c1-ref-next",
    )
    assert second["intent"]["intent"] == INTENT_PLAN_REFINEMENT
    assert second["plan_id"]
    assert second["plan_id"] != first["plan_id"]
    assert second["revision_of"] == first["plan_id"]
                               
    old = ctx["architect"].get_plan(ctx["program_id"], first["plan_id"])
    assert old["status"] == "proposed"
    assert old["plan_id"] == first["plan_id"]


def test_refinement_of_approved_plan_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    first = ctx["service"].handle_turn(
        ctx["program_id"],
        text=(
            "Create a research plan for evaluating sparse attention mechanisms "
            "across long-context benchmarks."
        ),
        idempotency_key="c1-approved-base",
    )
                                                   
    ctx["architect"].approve_plan(
        ctx["program_id"], first["plan_id"], approved_by="operator"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["service"].handle_turn(
            ctx["program_id"],
            text="Refine the plan to remove training large models.",
            plan_id=first["plan_id"],
            idempotency_key="c1-approved-refine",
        )
    assert exc.value.code == "unsupported_plan_refinement_state"


def test_missing_provider_fails_closed(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["service"].bind_provider(None)
    with pytest.raises(ProgramError) as exc:
        ctx["service"].handle_turn(
            ctx["program_id"],
            text=(
                "Create a research plan for evaluating retrieval quality under "
                "noisy corpora."
            ),
            idempotency_key="c1-noprov",
        )
    assert exc.value.code == "missing_planning_provider"


def test_cross_program_plan_inaccessible(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = ctx["programs"].create_program(
        title="Other",
        objective="Other",
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2, "max_rounds": 2},
    )
    first = ctx["service"].handle_turn(
        ctx["program_id"],
        text=(
            "Create a research plan for evaluating distillation methods for "
            "small language models."
        ),
        idempotency_key="c1-iso-1",
    )
    with pytest.raises(ProgramError):
        ctx["architect"].get_plan(other["program_id"], first["plan_id"])
