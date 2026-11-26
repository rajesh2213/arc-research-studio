import { describe, expect, it } from "vitest"
import type { ProgramEvent } from "../../types"
import {
  claimVerifiedHonesty,
  isIndependentlyVerifiedClaim,
  parseIndependenceFromHistory,
} from "./ledgerTrust"

function ev(type: string, payload?: Record<string, unknown>): ProgramEvent {
  return {
    event_id: `ev-${type}`,
    event_type: type,
    program_id: "prog-test",
    payload,
    sequence: 1,
  }
}

describe("ledgerTrust", () => {
  it("requires claim_verified event for independent Verified label", () => {
    expect(
      claimVerifiedHonesty("Verified", [ev("claim_verified", { claim_id: "claim-x" })]).hasTerminalEvent,
    ).toBe(true)
    expect(claimVerifiedHonesty("Verified", []).caveat).toMatch(/claim_verified/)
    expect(isIndependentlyVerifiedClaim("Verified", [])).toBe(false)
    expect(isIndependentlyVerifiedClaim("Supported", [ev("claim_verified")])).toBe(false)
  })

  it("parses independence assessed payloads from history", () => {
    const rows = parseIndependenceFromHistory([
      ev("verification_independence_assessed", {
        assessment_id: "iass-abc",
        overall: "PASS",
      }),
    ])
    expect(rows).toHaveLength(1)
    expect(rows[0]?.overall).toBe("PASS")
    expect(rows[0]?.assessment_id).toBe("iass-abc")
  })
})