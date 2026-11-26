import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ExecutionGrantForm } from "./executionGrantForm"

afterEach(() => cleanup())

describe("ExecutionGrantForm", () => {
  it("blocks approve until every honesty item is checked", () => {
    const onApprove = vi.fn()
    render(<ExecutionGrantForm proposalId="prop-1" onApprove={onApprove} />)
    const approve = screen.getByTestId("grant-approve") as HTMLButtonElement
    expect(approve.disabled).toBe(true)
    for (const item of screen.getAllByRole("checkbox")) {
      fireEvent.click(item)
    }
    expect(approve.disabled).toBe(false)
    fireEvent.click(approve)
    expect(onApprove).toHaveBeenCalledTimes(1)
  })
})
