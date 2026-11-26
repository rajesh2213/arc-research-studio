import { render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import * as api from "../api"
import type { ArchitectSession, ResearchProgram, ResearchSeat, ResearchTask } from "../types"
import { FleetDeck } from "./FleetDeck"
import { FleetPollRoot } from "./FleetPollContext"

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
  title: "Parallel exploration",
  objective: "Investigate independently",
  status: "active",
  coordination_mode: "independent_exploration",
}

const seat: ResearchSeat = {
  seat_id: "seat-bbbbbbbbbbbbbbbb",
  program_id: program.program_id,
  role: "researcher",
  title: "Explorer A",
  mandate: "Explore without peer context.",
  status: "active",
  assigned_task_ids: [],
  busy: false,
}

const task: ResearchTask = {
  task_id: "task-cccccccccccccccc",
  program_id: program.program_id,
  title: "Pass A",
  status: "ready",
  seat_id: null,
  attempt_ids: [],
}

function mockFleetBaseline() {
  vi.mocked(api.getProgram).mockResolvedValue(program)
  vi.mocked(api.listSeats).mockResolvedValue([])
  vi.mocked(api.listTasks).mockResolvedValue([])
  vi.mocked(api.getArchitect).mockResolvedValue({
    program_id: program.program_id,
    enabled: false,
    armed: false,
    round: 0,
  } satisfies ArchitectSession)
  vi.mocked(api.listArchitectPlans).mockResolvedValue([])
  vi.mocked(api.listProgramEvents).mockResolvedValue({
    events: [],
    next_cursor: 0,
    has_more: false,
  })
  vi.mocked(api.listArchitectSynthesis).mockResolvedValue([])
}

function renderDeck(overrides?: Partial<Parameters<typeof FleetDeck>[0]>) {
  return render(
    <FleetPollRoot name="lab" programId={program.program_id}>
      <FleetDeck
        name="lab"
        programId={program.program_id}
        selectedSeatId={null}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
        pending=""
        onPending={() => undefined}
        {...overrides}
      />
    </FleetPollRoot>,
  )
}

beforeEach(mockFleetBaseline)

afterEach(() => {
  vi.clearAllMocks()
})

describe("FleetDeck", () => {
  it("renders fleet-deck test id and empty seats", async () => {
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("fleet-deck")).toBeTruthy())
    await waitFor(() => expect(screen.getByTestId("seats-empty")).toBeTruthy())
  })

  it("shows independent busy badges per seat", async () => {
    const seatB: ResearchSeat = {
      ...seat,
      seat_id: "seat-dddddddddddddddd",
      title: "Explorer B",
      busy: true,
    }
    vi.mocked(api.listSeats).mockResolvedValue([
      { ...seat, busy: false },
      seatB,
    ])
    vi.mocked(api.listTasks).mockResolvedValue([task])
    vi.mocked(api.listAttempts).mockResolvedValue([])
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("seat-list")).toBeTruthy())
    expect(screen.getByTestId(`seat-busy-${seat.seat_id}`).textContent).toBe("idle")
    expect(screen.getByTestId(`seat-busy-${seatB.seat_id}`).textContent).toBe("busy")
  })
})