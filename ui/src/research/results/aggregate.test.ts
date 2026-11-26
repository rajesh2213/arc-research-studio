import { describe, expect, it } from "vitest"
import { aggregateProgramResults } from "./aggregate"

describe("aggregateProgramResults", () => {
  it("never advertises verified UX true and surfaces failures", () => {
    const aggregate = aggregateProgramResults({
      programId: "prog-test",
      program: {
        program_id: "prog-test",
        title: "T",
        objective: "Compare methods",
        status: "active",
      },
      plans: [],
      strategies: [],
      hypotheses: [],
      experiments: [{ experiment_id: "exr-1", status: "failed" }],
      measurementCaptures: [],
      evidence: [],
      syntheses: [
        {
          synthesis_id: "asyn-1",
          program_id: "prog-test",
          summary: "No successful seat Attempt",
          verified: true,
          uncertainty: "provisional",
          draft_phase: "execution_results",
          fleet_outcome: "no_successful_seat_result",
          contradictions: [],
        },
      ],
      evaluations: [],
      claims: [],
      reconciliation: [],
      attemptsById: new Map(),
    })
    expect(aggregate.verification.displayedVerifiedUx).toBe(false)
    expect(aggregate.failuresVisible.length).toBeGreaterThan(0)
    expect(aggregate.objective).toBe("Compare methods")
    expect(aggregate.keyFindings.some((f) => f.provenance === "coordinator_synthesis")).toBe(true)
  })
})