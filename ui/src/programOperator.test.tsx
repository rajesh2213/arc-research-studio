import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as api from "./api"
import { ProgramOperator } from "./programOperator"
import type { ArchitectSession, ResearchProgram, ResearchSeat, ResearchTask } from "./types"

vi.mock("./api", async () => {
  const actual = await vi.importActual<typeof import("./api")>("./api")
  return {
    ...actual,
    listPrograms: vi.fn(),
    getProgram: vi.fn(),
    listSeats: vi.fn(),
    listTasks: vi.fn(),
    listAttempts: vi.fn(),
    getAttempt: vi.fn(),
    createSeat: vi.fn(),
    assignTaskToSeat: vi.fn(),
    createAttempt: vi.fn(),
    startAttempt: vi.fn(),
    listAttemptEvents: vi.fn(),
    getAttemptOutputs: vi.fn(),
    getArchitect: vi.fn(),
    listArchitectPlans: vi.fn(),
    listProgramEvents: vi.fn(),
    listArchitectSynthesis: vi.fn(),
  }
})

function mockProgramPollBaseline() {
  vi.mocked(api.getArchitect).mockResolvedValue({
    program_id: "prog-aaaaaaaaaaaaaaaa",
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

afterEach(() => {
  vi.clearAllMocks()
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
  assigned_task_ids: ["task-cccccccccccccccc"],
  busy: false,
}

const task: ResearchTask = {
  task_id: "task-cccccccccccccccc",
  program_id: program.program_id,
  title: "Pass A",
  status: "ready",
  seat_id: seat.seat_id,
  attempt_ids: [],
}

describe("ProgramOperator", () => {
  it("lists programs so the operator can open Research Program context", async () => {
    vi.mocked(api.listPrograms).mockResolvedValue([program])
    const onOpenProgram = vi.fn()
    render(
      <ProgramOperator
        name="lab"
        programId={null}
        selectedSeatId={null}
        onOpenProgram={onOpenProgram}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
      />,
    )
    await waitFor(() => expect(screen.getByTestId("program-operator-picker")).toBeTruthy())
    fireEvent.change(screen.getByLabelText("Program"), { target: { value: program.program_id } })
    fireEvent.click(screen.getByTestId("program-open"))
    expect(onOpenProgram).toHaveBeenCalledWith(program.program_id)
  })

  it("shows empty seat state without hardcoded sample seats", async () => {
    vi.mocked(api.getProgram).mockResolvedValue(program)
    vi.mocked(api.listSeats).mockResolvedValue([])
    vi.mocked(api.listTasks).mockResolvedValue([])
    mockProgramPollBaseline()
    render(
      <ProgramOperator
        name="lab"
        programId={program.program_id}
        selectedSeatId={null}
        onOpenProgram={() => undefined}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
      />,
    )
    await waitFor(() => expect(screen.getByTestId("seats-empty")).toBeTruthy())
    expect(screen.getByTestId("concept-chain").textContent).toMatch(/Program → Seat → Task → Attempt/)
    expect(screen.queryByText(/Explorer A/)).toBeNull()
  })

  it("creates a seat with role and mandate", async () => {
    vi.mocked(api.getProgram).mockResolvedValue(program)
    vi.mocked(api.listSeats).mockResolvedValue([])
    vi.mocked(api.listTasks).mockResolvedValue([])
    mockProgramPollBaseline()
    vi.mocked(api.createSeat).mockResolvedValue(seat)
    const onSelectSeat = vi.fn()
    render(
      <ProgramOperator
        name="lab"
        programId={program.program_id}
        selectedSeatId={null}
        onOpenProgram={() => undefined}
        onSelectSeat={onSelectSeat}
        onFocusAttempt={() => undefined}
      />,
    )
    await waitFor(() => expect(screen.getByTestId("seat-create-form")).toBeTruthy())
    fireEvent.change(screen.getByLabelText("Mandate"), {
      target: { value: "Explore without peer context." },
    })
    fireEvent.change(screen.getByLabelText("Title (optional)"), {
      target: { value: "Explorer A" },
    })
    fireEvent.submit(screen.getByTestId("seat-create-form"))
    await waitFor(() => expect(api.createSeat).toHaveBeenCalled())
    expect(api.createSeat).toHaveBeenCalledWith(
      "lab",
      program.program_id,
      expect.objectContaining({
        role: "researcher",
        mandate: "Explore without peer context.",
        title: "Explorer A",
        status: "active",
      }),
    )
    expect(onSelectSeat).toHaveBeenCalledWith(seat.seat_id)
  })

  it("surfaces concurrency refuse codes honestly", async () => {
    vi.mocked(api.getProgram).mockResolvedValue(program)
    vi.mocked(api.listSeats).mockResolvedValue([seat])
    vi.mocked(api.listTasks).mockResolvedValue([task])
    mockProgramPollBaseline()
    vi.mocked(api.listAttempts).mockResolvedValue([])
    vi.mocked(api.listAttemptEvents).mockResolvedValue({
      program_id: program.program_id,
      task_id: task.task_id,
      attempt_id: "att-x",
      run_id: null,
      events: [],
      next_cursor: null,
      exhausted: true,
    })
    vi.mocked(api.getAttemptOutputs).mockResolvedValue({
      program_id: program.program_id,
      task_id: task.task_id,
      attempt_id: "att-x",
      run_id: null,
      output_refs: [],
    })
    vi.mocked(api.createAttempt).mockRejectedValue({
      status: 409,
      code: "program_concurrency_exceeded",
      message: "program concurrent attempt limit reached",
      fields: ["program_id"],
    })
    render(
      <ProgramOperator
        name="lab"
        programId={program.program_id}
        selectedSeatId={seat.seat_id}
        onOpenProgram={() => undefined}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
      />,
    )
    await waitFor(() => expect(screen.getByTestId("seat-start")).toBeTruthy())
    fireEvent.click(screen.getByTestId("seat-start"))
    await waitFor(() => expect(screen.getByTestId("concurrency-refuse")).toBeTruthy())
    expect(screen.getByTestId("concurrency-refuse").textContent).toMatch(/program_concurrency_exceeded/)
  })

  it("updates multiple seat rows independently from API busy state", async () => {
    mockProgramPollBaseline()
    const seatB: ResearchSeat = {
      ...seat,
      seat_id: "seat-dddddddddddddddd",
      title: "Explorer B",
      busy: true,
      assigned_task_ids: [],
    }
    vi.mocked(api.getProgram).mockResolvedValue(program)
    vi.mocked(api.listSeats).mockResolvedValue([
      { ...seat, busy: false },
      seatB,
    ])
    vi.mocked(api.listTasks).mockResolvedValue([task])
    vi.mocked(api.listAttempts).mockResolvedValue([])
    render(
      <ProgramOperator
        name="lab"
        programId={program.program_id}
        selectedSeatId={null}
        onOpenProgram={() => undefined}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
      />,
    )
    await waitFor(() => expect(screen.getByTestId("seat-list")).toBeTruthy())
    expect(screen.getByTestId(`seat-busy-${seat.seat_id}`).textContent).toBe("idle")
    expect(screen.getByTestId(`seat-busy-${seatB.seat_id}`).textContent).toBe("busy")
  })
})
