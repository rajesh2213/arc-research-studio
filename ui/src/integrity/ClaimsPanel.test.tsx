import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as api from "../api"
import type { FleetClaim } from "../types"
import { ClaimsPanel } from "./ClaimsPanel"

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api")
  return {
    ...actual,
    listClaims: vi.fn(),
    proposeClaim: vi.fn(),
    getClaim: vi.fn(),
    getClaimHistory: vi.fn(),
    listClaimEvidenceLinks: vi.fn(),
    getClaimVerification: vi.fn(),
    getEvidence: vi.fn(),
    linkClaimEvidence: vi.fn(),
    requestClaimVerification: vi.fn(),
  }
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

const programId = "prog-aaaaaaaaaaaaaaaa"

const proposed: FleetClaim = {
  claim_id: "claim-proposed000000",
  program_id: programId,
  status: "Proposed",
  head_version_id: "cver-proposed000000",
  head_version: {
    claim_version_id: "cver-proposed000000",
    claim_id: "claim-proposed000000",
    program_id: programId,
    statement: "Dark matter explains rotation curves",
  },
}

describe("ClaimsPanel", () => {
  it("shows honest empty state without program", () => {
    render(<ClaimsPanel name="lab" programId={null} />)
    expect(screen.getByTestId("claims-panel-no-program").textContent).toMatch(/Select a research program/)
  })

  it("lists claims with exact status labels", async () => {
    vi.mocked(api.listClaims).mockResolvedValue({
      program_id: programId,
      claims: [proposed],
      next_cursor: null,
    })
    render(<ClaimsPanel name="lab" programId={programId} />)
    await waitFor(() => expect(screen.getByTestId("claims-list")).toBeTruthy())
    const row = screen.getByTestId(`claim-row-${proposed.claim_id}`)
    expect(row.querySelector('[data-testid="claim-status-chip"]')?.textContent).toBe("Proposed")
    expect(screen.queryByRole("button", { name: /attest/i })).toBeNull()
    expect(screen.queryByRole("button", { name: /mark verified/i })).toBeNull()
  })

  it("shows Supported only when link response returns ledger Supported", async () => {
    vi.mocked(api.listClaims).mockResolvedValue({
      program_id: programId,
      claims: [proposed],
      next_cursor: null,
    })
    vi.mocked(api.getClaim).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim: proposed,
      claim_version: proposed.head_version ?? null,
    })
    vi.mocked(api.getClaimHistory).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: proposed.claim_id,
      events: [],
      results: [],
      decisions: [],
      next_cursor: 0,
    })
    vi.mocked(api.listClaimEvidenceLinks).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: proposed.claim_id,
      evidence: [],
    })
    vi.mocked(api.getClaimVerification).mockRejectedValue(new Error("none"))

    const supported: FleetClaim = { ...proposed, status: "Supported" }
    vi.mocked(api.linkClaimEvidence).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: proposed.claim_id,
      claim: supported,
      link: { evidence_id: "evid-1", polarity: "supports" },
    })
    vi.mocked(api.listClaimEvidenceLinks)
      .mockResolvedValueOnce({
        project: "lab",
        program_id: programId,
        claim_id: proposed.claim_id,
        evidence: [],
      })
      .mockResolvedValueOnce({
        project: "lab",
        program_id: programId,
        claim_id: proposed.claim_id,
        evidence: [{ evidence_id: "evid-1", polarity: "supports" }],
      })

    render(<ClaimsPanel name="lab" programId={programId} />)
    await waitFor(() => screen.getByTestId(`claim-open-${proposed.claim_id}`))
    fireEvent.click(screen.getByTestId(`claim-open-${proposed.claim_id}`))
    await waitFor(() => screen.getByTestId("claim-detail"))
    expect(screen.getByText("Proposed")).toBeTruthy()

    fireEvent.change(screen.getByLabelText(/Evidence id/), { target: { value: "evid-1" } })
    fireEvent.click(screen.getByRole("button", { name: "Link evidence" }))
    await waitFor(() => expect(screen.getByText("Supported")).toBeTruthy())
    expect(vi.mocked(api.linkClaimEvidence)).toHaveBeenCalled()
  })

  it("moves to Verification pending from verify API response", async () => {
    const supported: FleetClaim = { ...proposed, status: "Supported" }
    vi.mocked(api.listClaims).mockResolvedValue({
      program_id: programId,
      claims: [supported],
      next_cursor: null,
    })
    vi.mocked(api.getClaim).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim: supported,
      claim_version: supported.head_version ?? null,
    })
    vi.mocked(api.getClaimHistory).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: supported.claim_id,
      events: [],
      results: [],
      decisions: [],
      next_cursor: 0,
    })
    vi.mocked(api.listClaimEvidenceLinks).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: supported.claim_id,
      evidence: [],
    })
    vi.mocked(api.getClaimVerification).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: supported.claim_id,
      claim: supported,
      verification: null,
    })

    const pending: FleetClaim = { ...supported, status: "Verification pending" }
    vi.mocked(api.requestClaimVerification).mockResolvedValue({
      project: "lab",
      program_id: programId,
      claim_id: supported.claim_id,
      claim: pending,
      verification_task: {
        task_id: "task-verify00000000",
        program_id: programId,
        title: "Verify claim",
        status: "ready",
      },
    })

    render(<ClaimsPanel name="lab" programId={programId} />)
    await waitFor(() => screen.getByTestId(`claim-open-${supported.claim_id}`))
    fireEvent.click(screen.getByTestId(`claim-open-${supported.claim_id}`))
    await waitFor(() => screen.getByTestId("claim-request-verification"))
    fireEvent.click(screen.getByTestId("claim-request-verification"))
    await waitFor(() => expect(screen.getByText("Verification pending")).toBeTruthy())
  })
})