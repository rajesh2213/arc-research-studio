import { describe, expect, it } from "vitest"
import { canRequestVerification } from "../../integrity/claimStatus"
import { canAttachCounterevidence, canChallengeWithRefute, verificationModeLabel } from "./claimActions"

describe("claimActions", () => {
  it("allows counterevidence until Refuted terminal", () => {
    expect(canAttachCounterevidence("Supported")).toBe(true)
    expect(canAttachCounterevidence("Refuted")).toBe(false)
  })

  it("allows refute challenge on contested and verified ledger rows", () => {
    expect(canChallengeWithRefute("Verified")).toBe(true)
    expect(canChallengeWithRefute("Verification pending")).toBe(false)
  })

  it("labels verification modes for the operator", () => {
    expect(verificationModeLabel("refute_check")).toBe("Refute / challenge")
    expect(verificationModeLabel("support_check")).toBe("Support check")
  })

  it("reuses integrity verification gate for support path", () => {
    expect(canRequestVerification("Proposed")).toBe(true)
    expect(canRequestVerification("Verified")).toBe(false)
  })
})