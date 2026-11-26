import { describe, expect, it } from "vitest"
import { planLifecycleBadgeClass, planLifecycleLabel } from "./planLifecycle"

describe("planLifecycle honesty", () => {
  it("does not treat executed as success styling", () => {
    expect(planLifecycleLabel("executed")).toContain("operational")
    expect(planLifecycleBadgeClass("executed")).toBe("warn")
    expect(planLifecycleBadgeClass("proposed")).toBe("pending")
    expect(planLifecycleBadgeClass("rejected")).toBe("failed")
  })
})