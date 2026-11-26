import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { ClaimStatusChip } from "./ClaimStatusChip"

afterEach(() => cleanup())

describe("ClaimStatusChip", () => {
  it("renders the full API status string and claim-* badge class", () => {
    render(<ClaimStatusChip status="Verification pending" />)
    const chip = screen.getByTestId("claim-status-chip")
    expect(chip.textContent).toBe("Verification pending")
    expect(chip.className).toContain("claim-accent")
  })
})