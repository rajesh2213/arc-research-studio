import { describe, expect, it } from "vitest"
import { CYCLE_STEP_ORDER } from "./types"

describe("research cycle step order", () => {
  it("matches W0 closed-loop contract", () => {
    expect(CYCLE_STEP_ORDER).toEqual([
      "hypothesis",
      "experiment",
      "execution",
      "measurement",
      "evaluation",
      "revision_proposal",
      "next_experiment",
    ])
  })
})