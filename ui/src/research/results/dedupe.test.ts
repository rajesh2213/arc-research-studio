import { describe, expect, it } from "vitest"
import type { ConversationMessage } from "../../types"
import {
  dedupeExecutionResultsSyntheses,
  shouldSkipDuplicateExecutionResultsMessage,
} from "./dedupe"

describe("execution-results dedupe", () => {
  it("collapses duplicate syntheses by fingerprint", () => {
    const rows = [
      { synthesis_id: "asyn-a", draft_phase: "execution_results", outcome_fingerprint: "fp-1" },
      { synthesis_id: "asyn-b", draft_phase: "execution_results", outcome_fingerprint: "fp-1" },
      { synthesis_id: "asyn-c", draft_phase: "plan_setup", outcome_fingerprint: "fp-1" },
    ]
    const out = dedupeExecutionResultsSyntheses(rows, (r) => r.synthesis_id)
    expect(out).toHaveLength(2)
    expect(out.map((r) => r.synthesis_id)).toEqual(["asyn-a", "asyn-c"])
  })

  it("skips duplicate chat rows for same operation_id", () => {
    const base: ConversationMessage = {
      message_id: "m",
      role: "assistant",
      created_at: "t",
      text: "x",
      metadata: {},
    }
    const messages: ConversationMessage[] = [
      { ...base, message_id: "m1", metadata: { draft_phase: "execution_results", operation_id: "aop-1" } },
      { ...base, message_id: "m2", metadata: { draft_phase: "execution_results", operation_id: "aop-1" } },
    ]
    expect(shouldSkipDuplicateExecutionResultsMessage(messages, 0)).toBe(false)
    expect(shouldSkipDuplicateExecutionResultsMessage(messages, 1)).toBe(true)
  })
})