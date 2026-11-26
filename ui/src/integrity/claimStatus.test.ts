import { describe, expect, it } from "vitest"
import { CLAIM_STATUSES, claimStatusBadgeClass, canRequestVerification, isClaimStatus } from "./claimStatus"

describe("claimStatus", () => {
  it("lists exact machine spellings", () => {
    expect(CLAIM_STATUSES).toEqual([
      "Proposed",
      "Supported",
      "Verification pending",
      "Verified",
      "Refuted",
      "Contested",
      "Inconclusive",
    ])
  })

  it("maps badge classes for Lead CSS hooks", () => {
    expect(claimStatusBadgeClass("Proposed")).toBe("claim-neutral")
    expect(claimStatusBadgeClass("Verified")).toBe("claim-ok")
    expect(claimStatusBadgeClass("unknown")).toBe("muted")
  })

  it("gates verification affordances", () => {
    expect(canRequestVerification("Proposed")).toBe(true)
    expect(canRequestVerification("Verification pending")).toBe(false)
    expect(isClaimStatus("Supported")).toBe(true)
    expect(isClaimStatus("supported")).toBe(false)
  })
})