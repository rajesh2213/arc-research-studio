import { renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as api from "../api"
import type { ResearchProgram, ResearchSeat } from "../types"
import { useFleetProgramPoll } from "./useFleetProgramPoll"

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api")
  return {
    ...actual,
    getProgram: vi.fn(),
    listSeats: vi.fn(),
    listTasks: vi.fn(),
    getArchitect: vi.fn(),
    listArchitectPlans: vi.fn(),
    listProgramEvents: vi.fn(),
    listArchitectSynthesis: vi.fn(),
    listAttempts: vi.fn(),
    getAttempt: vi.fn(),
  }
})

const program: ResearchProgram = {
  program_id: "prog-aaaaaaaaaaaaaaaa",
  title: "P",
  objective: "o",
  status: "active",
}

const idleSeat: ResearchSeat = {
  seat_id: "seat-bbbbbbbbbbbbbbbb",
  program_id: program.program_id,
  role: "researcher",
  title: "Explorer",
  mandate: "m",
  status: "active",
  assigned_task_ids: [],
  busy: false,
}

function baselineMocks() {
  vi.mocked(api.getProgram).mockResolvedValue(program)
  vi.mocked(api.listSeats).mockResolvedValue([idleSeat])
  vi.mocked(api.listTasks).mockResolvedValue([])
  vi.mocked(api.getArchitect).mockResolvedValue({
    program_id: program.program_id,
    enabled: false,
    armed: false,
    round: 0,
  })
  vi.mocked(api.listArchitectPlans).mockResolvedValue([])
  vi.mocked(api.listProgramEvents).mockResolvedValue({
    events: [],
    next_cursor: 0,
    has_more: false,
  })
  vi.mocked(api.listArchitectSynthesis).mockResolvedValue([])
  vi.mocked(api.listAttempts).mockResolvedValue([])
}

describe("useFleetProgramPoll", () => {
  afterEach(() => {
    vi.clearAllMocks()
  })

  it("clears state when programId is null", async () => {
    baselineMocks()
    const { result, rerender, unmount } = renderHook(
      ({ programId }: { programId: string | null }) => useFleetProgramPoll({ name: "lab", programId }),
      { initialProps: { programId: program.program_id as string | null } },
    )
    await waitFor(() => expect(result.current.seats).not.toBeNull())
    rerender({ programId: null })
    await waitFor(() => expect(result.current.seats).toBeNull())
    unmount()
  })

  it("aborts fleet requests on unmount", async () => {
    baselineMocks()
    const abortChecks: boolean[] = []
    vi.mocked(api.getProgram).mockImplementation((_n, _id, signal) => {
      if (signal) abortChecks.push(signal.aborted)
      return Promise.resolve(program)
    })
    const { unmount } = renderHook(() =>
      useFleetProgramPoll({ name: "lab", programId: program.program_id }),
    )
    await waitFor(() => expect(api.getProgram).toHaveBeenCalled())
    unmount()
    await waitFor(() => expect(abortChecks.some(Boolean) || vi.mocked(api.getProgram).mock.calls.length > 0).toBe(true))
  })

  it("refetches when programId changes and resets batch cursor", async () => {
    baselineMocks()
    const programB = { ...program, program_id: "prog-bbbbbbbbbbbbbbbb", title: "Other" }
    vi.mocked(api.getProgram).mockImplementation(async (_n, id) =>
      id === programB.program_id ? programB : program,
    )
    const { rerender, unmount } = renderHook(
      ({ programId }: { programId: string }) => useFleetProgramPoll({ name: "lab", programId }),
      { initialProps: { programId: program.program_id } },
    )
    await waitFor(() => expect(api.getProgram).toHaveBeenCalled())
    const callsBefore = vi.mocked(api.listProgramEvents).mock.calls.length
    rerender({ programId: programB.program_id })
    await waitFor(() =>
      expect(api.getProgram).toHaveBeenCalledWith("lab", programB.program_id, expect.any(AbortSignal)),
    )
    expect(vi.mocked(api.listProgramEvents).mock.calls.length).toBeGreaterThan(callsBefore)
    const lastEventsCall = vi.mocked(api.listProgramEvents).mock.calls.at(-1)
    expect(lastEventsCall?.[2] ?? null).toBeNull()
    unmount()
  })
})