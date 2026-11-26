import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import type { ArchitectSynthesis } from "../types"
import { SynthesisList } from "./SynthesisList"

const synthesis: ArchitectSynthesis & { claim_citations?: unknown[] } = {
  synthesis_id: "syn-aaaaaaaaaaaaaaaa",
  program_id: "prog-aaaaaaaaaaaaaaaa",
  summary: "Combined findings",
  verified: true,
  uncertainty: "Evidence is thin on axis B.",
  claim_citations: [
    {
      claim_id: "claim-proposed000000",
      claim_version_id: "cver-proposed000000",
      ledger_status: "Proposed",
    },
  ],
}

describe("SynthesisList", () => {
  it("renders nothing when empty", () => {
    const { container } = render(<SynthesisList items={[]} />)
    expect(container.firstChild).toBeNull()
  })

  it("shows uncertainty and honest verified:false banner", () => {
    render(<SynthesisList items={[synthesis]} />)
    expect(screen.getByTestId("architect-synthesis-list")).toBeTruthy()
    expect(screen.getByTestId(`architect-synthesis-uncertainty-${synthesis.synthesis_id}`).textContent).toMatch(
      /axis B/,
    )
    const banner = screen.getByTestId(`architect-synthesis-verified-banner-${synthesis.synthesis_id}`)
    expect(banner.textContent).toMatch(/verified: false/)
    expect(banner.textContent).toMatch(/API field ignored/)
    expect(screen.queryByText(/^verified: true$/)).toBeNull()
  })

  it("collapses claim citations with count in summary", () => {
    render(<SynthesisList items={[synthesis]} />)
    const details = screen.getByTestId(`architect-synthesis-citations-${synthesis.synthesis_id}`)
    expect(details.textContent).toMatch(/Claim citations \(1\)/)
  })
})