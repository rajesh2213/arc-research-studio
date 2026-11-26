import { describe, expect, it } from "vitest"
import type { ArchitectSynthesis } from "../types"
import { synthesisClaimCitations, synthesisVerifiedLabel } from "./architectSynthesis"

const base: ArchitectSynthesis = {
  synthesis_id: "syn-aaaaaaaaaaaaaaaa",
  program_id: "prog-aaaaaaaaaaaaaaaa",
  summary: "Draft summary",
  verified: true,
  uncertainty: "Seats may disagree.",
}

describe("architectSynthesis helpers", () => {
  it("always reports verified false for UX honesty", () => {
    expect(synthesisVerifiedLabel()).toBe(false)
  })

  it("parses claim_citations from extended synthesis payload", () => {
    const extended = {
      ...base,
      claim_citations: [
        {
          claim_id: "claim-1111111111111111",
          claim_version_id: "cver-1111111111111111",
          ledger_status: "Verified",
        },
        { not_valid: true },
      ],
    }
    const rows = synthesisClaimCitations(extended)
    expect(rows).toHaveLength(1)
    expect(rows[0]?.claim_id).toBe("claim-1111111111111111")
    expect(rows[0]?.ledger_status).toBe("Verified")
  })

  it("returns empty citations when absent", () => {
    expect(synthesisClaimCitations(base)).toEqual([])
  })
})