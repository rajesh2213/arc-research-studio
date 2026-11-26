import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { SteeringToolbar } from "./steeringToolbar"

afterEach(() => cleanup())

describe("SteeringToolbar", () => {
  it("separates immediate controls from approval-gated actions", () => {
    const onApprove = vi.fn()
    const onKillJob = vi.fn()
    render(
      <SteeringToolbar
        pending={false}
        hasAsyncJob
        onAdvance={() => undefined}
        onApprove={onApprove}
        onSkip={() => undefined}
        onPauseSession={() => undefined}
        onDrainJobs={() => undefined}
        onKillJob={onKillJob}
        onReviseTail={() => undefined}
      />,
    )
    expect(screen.getByText(/Immediate/i)).toBeTruthy()
    expect(screen.getByText(/Approval-gated/i)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /Kill job/i }))
    fireEvent.click(screen.getByRole("button", { name: /Approve step/i }))
    expect(onKillJob).toHaveBeenCalledTimes(1)
    expect(onApprove).toHaveBeenCalledTimes(1)
  })
})
