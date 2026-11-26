import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ArchitectPlanForm, draftsToSeatIntents, templateSeats } from "./ArchitectPlanForm"

afterEach(() => cleanup())

describe("ArchitectPlanForm visual team builder", () => {
  it("renders seat cards instead of a primary JSON editor", () => {
    const onPlanIntentsJson = vi.fn()
    render(
      <ArchitectPlanForm
        planSummary="Compare adapters"
        planPattern="independent_exploration"
        planIntentsJson="[]"
        disabled={false}
        onPlanSummary={() => undefined}
        onPlanPattern={() => undefined}
        onPlanIntentsJson={onPlanIntentsJson}
        onPropose={() => undefined}
      />,
    )
    expect(screen.getByTestId("architect-seat-builder")).toBeTruthy()
    expect(screen.getByTestId("architect-seat-card-0")).toBeTruthy()
    expect(screen.getByTestId("architect-seat-card-1")).toBeTruthy()
    expect(screen.queryByLabelText("Seat intents (JSON)")).toBeNull()
    expect(screen.getByText(/Advanced — raw seat intents/)).toBeTruthy()
  })

  it("adds a researcher seat and serializes intents", () => {
    let json = ""
    render(
      <ArchitectPlanForm
        planSummary="Plan"
        planPattern="independent_exploration"
        planIntentsJson="[]"
        disabled={false}
        onPlanSummary={() => undefined}
        onPlanPattern={() => undefined}
        onPlanIntentsJson={(value) => {
          json = value
        }}
        onPropose={() => undefined}
      />,
    )
    fireEvent.click(screen.getByTestId("architect-add-seat"))
    expect(screen.getByTestId("architect-seat-card-2")).toBeTruthy()
    const parsed = JSON.parse(json) as unknown[]
    expect(parsed.length).toBe(3)
  })

  it("applies research-then-review template and coordination pattern", () => {
    const onPlanPattern = vi.fn()
    render(
      <ArchitectPlanForm
        planSummary="Plan"
        planPattern="independent_exploration"
        planIntentsJson="[]"
        disabled={false}
        onPlanSummary={() => undefined}
        onPlanPattern={onPlanPattern}
        onPlanIntentsJson={() => undefined}
        onPropose={() => undefined}
      />,
    )
    fireEvent.click(screen.getByRole("button", { name: /Research then review/i }))
    expect(onPlanPattern).toHaveBeenCalledWith("specialist_collaboration")
    expect(screen.getAllByDisplayValue("Primary researcher").length).toBeGreaterThan(0)
    expect(screen.getAllByDisplayValue("Reviewer").length).toBeGreaterThan(0)
  })

  it("maps draft fields into Architect seat_intents contract", () => {
    const seats = templateSeats("adversarial_review").seats
    const intents = draftsToSeatIntents(seats)
    expect(intents[0]?.role).toBe("researcher")
    expect(intents[1]?.role).toBe("red_team")
    expect(intents[0]?.mandate).toMatch(/hypothesis/i)
    expect(intents[1]?.declared_deliverables?.some((item) => item.startsWith("depends:"))).toBe(true)
  })
})
