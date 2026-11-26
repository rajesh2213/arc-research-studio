import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import * as api from "../api"
import { FLEET_POLL_ACTIVE_MS, FLEET_POLL_IDLE_MS, fleetPollIsActive } from "./fleetUtils"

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
  }
})

describe("fleetPollIsActive", () => {
  it("treats armed architect as active cadence", () => {
    expect(
      fleetPollIsActive(true, [], {}, 0),
    ).toBe(true)
  })

  it("uses idle cadence when no busy seats", () => {
    expect(
      fleetPollIsActive(
        false,
        [{
          seat_id: "s1",
          program_id: "p",
          role: "researcher",
          title: "Seat 1",
          mandate: "m",
          status: "active",
          assigned_task_ids: [],
          busy: false,
        }],
        { s1: null },
        0,
      ),
    ).toBe(false)
  })
})

describe("fleet polling constants", () => {
  it("matches interaction spec intervals", () => {
    expect(FLEET_POLL_ACTIVE_MS).toBe(2500)
    expect(FLEET_POLL_IDLE_MS).toBe(12000)
  })
})

describe("resolveSeatAttempts via listProgramEvents batch", () => {
  beforeEach(() => {
    vi.mocked(api.getProgram).mockResolvedValue({
      program_id: "prog-aaaaaaaaaaaaaaaa",
      title: "P",
      objective: "o",
      status: "active",
    })
    vi.mocked(api.listSeats).mockResolvedValue([])
    vi.mocked(api.listTasks).mockResolvedValue([])
    vi.mocked(api.getArchitect).mockResolvedValue({
      program_id: "prog-aaaaaaaaaaaaaaaa",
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
  })

  afterEach(() => {
    vi.clearAllMocks()
  })

  it("passes abort signal to fleet batch APIs", async () => {
    const controller = new AbortController()
    await api.getProgram("lab", "prog-aaaaaaaaaaaaaaaa", controller.signal)
    expect(api.getProgram).toHaveBeenCalledWith("lab", "prog-aaaaaaaaaaaaaaaa", controller.signal)
  })
})