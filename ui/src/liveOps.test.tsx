import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { deliveryBadge, summarizeLiveOps } from "./liveOps"
import type { RunEvent } from "./types"

function event(partial: Partial<RunEvent> & Pick<RunEvent, "event_id" | "sequence" | "event_type">): RunEvent {
  return {
    status: null,
    stage: null,
    operation: null,
    created_at: null,
    stop_code: null,
    stop_category: null,
    artifacts: [],
    ...partial,
  }
}

describe("liveOps", () => {
  it("distinguishes live vs replay badges", () => {
    expect(deliveryBadge("live")).toBe("live")
    expect(deliveryBadge("replay")).toBe("replay")
    expect(deliveryBadge(undefined)).toBe("stored")
  })

  it("summarizes queries, blockers, and tokens without implying a live experiment from artifacts", () => {
    const summary = summarizeLiveOps([
      event({
        event_id: "event-1",
        sequence: 0,
        event_type: "search",
        status: "completed",
        delivery: "replay",
        ops: { query: "LoRA", subquestion: "Compare adapters", hit_count: 2 },
      }),
      event({
        event_id: "event-2",
        sequence: 1,
        event_type: "token_burn",
        status: "recorded",
        delivery: "live",
        tokens: { input_tokens: 10, output_tokens: 3, total_tokens: 13 },
      }),
      event({
        event_id: "event-3",
        sequence: 2,
        event_type: "experiment_queue",
        status: "blocked",
        delivery: "live",
        ops: { blocker: "experiment_budget_zero", execution_implied: false },
      }),
      event({
        event_id: "event-4",
        sequence: 3,
        event_type: "artifact",
        status: "stored",
        delivery: "replay",
      }),
    ])
    expect(summary.subquestion).toBe("Compare adapters")
    expect(summary.queries).toContain("LoRA")
    expect(summary.totalTokens).toBe(13)
    expect(summary.blockers).toContain("experiment_budget_zero")
    expect(summary.latestDelivery).toBe("replay")
    expect(summary.experimentNote || "").toMatch(/not running|blocked|artifacts are records/i)
  })

  it("renders delivery badges in a tiny smoke mount", () => {
    function BadgeSmoke() {
      return (
        <ul>
          <li><span className={`badge ${deliveryBadge("live")}`}>live</span></li>
          <li><span className={`badge ${deliveryBadge("replay")}`}>replay</span></li>
        </ul>
      )
    }
    render(<BadgeSmoke />)
    expect(screen.getByText("live")).toBeTruthy()
    expect(screen.getByText("replay")).toBeTruthy()
  })
})
