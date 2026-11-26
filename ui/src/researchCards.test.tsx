import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import {
  ArchitectProposalCard,
  ClarificationCard,
  classifyMessage,
  CoordinatorExecutionResultsCard,
  MessageBody,
  shouldSkipDuplicateExecutionResultsMessage,
} from "./researchCards"
import type { ConversationMessage } from "./types"

function msg(partial: Partial<ConversationMessage> & { text: string }): ConversationMessage {
  return {
    message_id: "msg-1",
    role: "assistant",
    created_at: "2026-01-01T00:00:00Z",
    metadata: {},
    ...partial,
  }
}

describe("C1 message cards", () => {
  it("classifies architect proposal metadata", () => {
    expect(
      classifyMessage(
        msg({
          text: "Proposed plan",
          metadata: {
            c1: true,
            intent: "research_plan_request",
            plan_id: "aplan-aaaaaaaaaaaaaaaa",
            plan_status: "proposed",
          },
        }),
      ),
    ).toBe("architect")
  })

  it("labels executed plan status as operational not success", () => {
    render(
      <ArchitectProposalCard
        project="lab"
        message={msg({
          text: "Plan armed.",
          metadata: {
            c1: true,
            plan_id: "aplan-aaaaaaaaaaaaaaaa",
            plan_status: "executed",
          },
        })}
      />,
    )
    const badge = screen.getByTestId("plan-lifecycle-badge")
    expect(badge.textContent).toMatch(/operational/)
    expect(badge.className).toContain("warn")
    expect(badge.className).not.toContain("ok")
  })

  it("classifies execution-results coordinator metadata", () => {
    expect(
      classifyMessage(
        msg({
          text: "Draft refreshed",
          metadata: { draft_phase: "execution_results", operation_id: "aop-1111111111111111" },
        }),
      ),
    ).toBe("execution_results")
  })

  it("dedupes duplicate execution-results messages by operation_id", () => {
    const messages = [
      msg({
        message_id: "m1",
        text: "a",
        metadata: { draft_phase: "execution_results", operation_id: "aop-aaaaaaaaaaaaaaaa" },
      }),
      msg({
        message_id: "m2",
        text: "b",
        metadata: { draft_phase: "execution_results", operation_id: "aop-aaaaaaaaaaaaaaaa" },
      }),
    ]
    expect(shouldSkipDuplicateExecutionResultsMessage(messages, 1)).toBe(true)
  })

  it("renders execution-results card with honest copy", () => {
    render(
      <CoordinatorExecutionResultsCard
        message={msg({
          text: "No successful seat Attempt",
          metadata: {
            draft_phase: "execution_results",
            fleet_outcome: "no_successful_seat_result",
            synthesis: {
              summary: "No scientific success is claimed.",
              uncertainty: "verified:false",
            },
          },
        })}
      />,
    )
    const card = screen.getByTestId("c1-execution-results-card")
    expect(card.textContent).toMatch(/verified:false/i)
    expect(card.textContent).not.toMatch(/\bVerified claim\b/)
  })

  it("renders grounded proposal card without inventing verification", () => {
    render(
      <ArchitectProposalCard
        project="lab"
        conversationId="conv-aaaaaaaaaaaaaaaa"
        message={msg({
          text: "Here is a proposed Architect plan.",
          metadata: {
            c1: true,
            intent: "research_plan_request",
            plan_id: "aplan-aaaaaaaaaaaaaaaa",
            plan_status: "proposed",
            program_id: "prog-bbbbbbbbbbbbbbbb",
            objective: {
              normalized_objective: "Compare LoRA and QLoRA on a fixed benchmark",
              original_objective: "create a research plan for Compare LoRA and QLoRA on a fixed benchmark",
            },
            revision_of: null,
            approved: false,
            armed: false,
            verified: false,
          },
        })}
      />,
    )
    expect(screen.getByTestId("c1-proposal-card")).toBeTruthy()
    expect(screen.getByText("Compare LoRA and QLoRA on a fixed benchmark")).toBeTruthy()
    expect(screen.getByText("proposed")).toBeTruthy()
    expect(screen.getByTestId("c1-open-proposal").getAttribute("href")).toContain("/studio/architect")
    expect(screen.queryByText(/Verified/i)).toBeNull()
  })

  it("renders clarification card", () => {
    render(
      <ClarificationCard
        message={msg({
          text: "What research question should the plan address?",
          metadata: { c1: true, intent: "clarification_required", status: "clarification_required" },
        })}
      />,
    )
    expect(screen.getByTestId("c1-clarification-card")).toBeTruthy()
  })

  it("MessageBody routes C1 proposal to ArchitectProposalCard", () => {
    render(
      <MessageBody
        project="lab"
        message={msg({
          text: "Plan ready",
          metadata: {
            c1: true,
            plan_id: "aplan-aaaaaaaaaaaaaaaa",
            program_id: "prog-bbbbbbbbbbbbbbbb",
            intent: "research_plan_request",
          },
        })}
      />,
    )
    expect(screen.getByTestId("c1-proposal-card")).toBeTruthy()
  })
})
