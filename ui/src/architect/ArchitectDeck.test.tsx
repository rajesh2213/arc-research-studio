import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import * as api from "../api"
import type { ArchitectPlan, ArchitectSession, ResearchProgram } from "../types"
import { FleetPollRoot } from "../fleet/FleetPollContext"
import { ArchitectDeck } from "./ArchitectDeck"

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
    enableArchitect: vi.fn(),
    proposeArchitectPlan: vi.fn(),
    approveArchitectPlan: vi.fn(),
    rejectArchitectPlan: vi.fn(),
    armArchitect: vi.fn(),
    disarmArchitect: vi.fn(),
    terminateArchitect: vi.fn(),
  }
})

const program: ResearchProgram = {
  program_id: "prog-aaaaaaaaaaaaaaaa",
  title: "Parallel exploration",
  objective: "Investigate independently",
  status: "active",
  coordination_mode: "independent_exploration",
}

const architectSession: ArchitectSession = {
  program_id: program.program_id,
  enabled: true,
  armed: false,
  round: 0,
  max_rounds: 3,
}

const proposedPlan: ArchitectPlan = {
  plan_id: "plan-proposed00000000",
  program_id: program.program_id,
  coordination_pattern: "independent_exploration",
  status: "proposed",
  summary: "Explore two angles",
  seat_intents: [{ role: "researcher", title: "A", mandate: "Go" }],
}

function mockPollBaseline() {
  vi.mocked(api.getProgram).mockResolvedValue(program)
  vi.mocked(api.listSeats).mockResolvedValue([])
  vi.mocked(api.listTasks).mockResolvedValue([])
  vi.mocked(api.listProgramEvents).mockResolvedValue({
    events: [],
    next_cursor: 0,
    has_more: false,
  })
  vi.mocked(api.listArchitectSynthesis).mockResolvedValue([])
}

function renderDeck(overrides?: Partial<Parameters<typeof ArchitectDeck>[0]>) {
  return render(
    <FleetPollRoot name="lab" programId={program.program_id}>
      <ArchitectDeck
        name="lab"
        programId={program.program_id}
        programStatus={program.status}
        pending=""
        onPending={() => undefined}
        {...overrides}
      />
    </FleetPollRoot>,
  )
}

beforeEach(mockPollBaseline)

afterEach(() => {
  vi.clearAllMocks()
})

describe("ArchitectDeck", () => {
  it("renders architect-panel and enable form when session disabled", async () => {
    vi.mocked(api.getArchitect).mockResolvedValue({
      ...architectSession,
      enabled: false,
    })
    vi.mocked(api.listArchitectPlans).mockResolvedValue([])
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("architect-panel")).toBeTruthy())
    expect(screen.getByTestId("architect-enable-form")).toBeTruthy()
    expect(screen.queryByTestId("architect-plan-form")).toBeNull()
  })

  it("enables architect with mandate", async () => {
    const onPending = vi.fn()
    vi.mocked(api.getArchitect).mockResolvedValue({
      ...architectSession,
      enabled: false,
    })
    vi.mocked(api.listArchitectPlans).mockResolvedValue([])
    vi.mocked(api.enableArchitect).mockResolvedValue(architectSession)
    renderDeck({ onPending })
    await waitFor(() => expect(screen.getByTestId("architect-enable-form")).toBeTruthy())
    fireEvent.change(screen.getByLabelText("Architect mandate"), {
      target: { value: "Coordinate independent explorers." },
    })
    fireEvent.click(screen.getByTestId("architect-enable"))
    await waitFor(() => expect(api.enableArchitect).toHaveBeenCalledWith("lab", program.program_id, {
      mandate: "Coordinate independent explorers.",
    }))
  })

  it("proposes operator-authored plan via API", async () => {
    vi.mocked(api.getArchitect).mockResolvedValue(architectSession)
    vi.mocked(api.listArchitectPlans).mockResolvedValue([])
    vi.mocked(api.proposeArchitectPlan).mockResolvedValue(proposedPlan)
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("architect-plan-form")).toBeTruthy())
    fireEvent.change(screen.getByLabelText("Plan summary"), { target: { value: "Two-track exploration" } })
    fireEvent.click(screen.getByTestId("architect-propose-plan"))
    await waitFor(() => expect(api.proposeArchitectPlan).toHaveBeenCalled())
    expect(api.proposeArchitectPlan).toHaveBeenCalledWith(
      "lab",
      program.program_id,
      expect.objectContaining({
        summary: "Two-track exploration",
        coordination_pattern: "independent_exploration",
      }),
    )
  })

  it("approve and reject proposed plans", async () => {
    vi.mocked(api.getArchitect).mockResolvedValue(architectSession)
    vi.mocked(api.listArchitectPlans).mockResolvedValue([proposedPlan])
    vi.mocked(api.approveArchitectPlan).mockResolvedValue({ ...proposedPlan, status: "approved" })
    vi.mocked(api.rejectArchitectPlan).mockResolvedValue({ ...proposedPlan, status: "rejected" })
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("architect-proposed-plans")).toBeTruthy())
    fireEvent.click(screen.getByTestId(`architect-approve-${proposedPlan.plan_id}`))
    await waitFor(() => expect(api.approveArchitectPlan).toHaveBeenCalledWith(
      "lab",
      program.program_id,
      proposedPlan.plan_id,
    ))
    fireEvent.click(screen.getByTestId(`architect-reject-${proposedPlan.plan_id}`))
    await waitFor(() => expect(api.rejectArchitectPlan).toHaveBeenCalledWith(
      "lab",
      program.program_id,
      proposedPlan.plan_id,
      "operator_reject",
    ))
  })

  it("arms approved plan when program active", async () => {
    const approved: ArchitectPlan = { ...proposedPlan, status: "approved", plan_id: "plan-approved00000000" }
    vi.mocked(api.getArchitect).mockResolvedValue(architectSession)
    vi.mocked(api.listArchitectPlans).mockResolvedValue([approved])
    vi.mocked(api.armArchitect).mockResolvedValue({
      session: { ...architectSession, armed: true },
      plan: approved,
      spawned: [],
    })
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true)
    renderDeck({ programStatus: "active" })
    await waitFor(() => expect(screen.getByTestId("architect-approved-plans")).toBeTruthy())
    expect(screen.getByTestId(`architect-arm-${approved.plan_id}`).textContent || "").toMatch(/Arm plan/)
    fireEvent.click(screen.getByTestId(`architect-arm-${approved.plan_id}`))
    expect(confirmSpy).toHaveBeenCalled()
    await waitFor(() => expect(api.armArchitect).toHaveBeenCalledWith("lab", program.program_id, {
      plan_id: approved.plan_id,
    }))
    confirmSpy.mockRestore()
  })

  it("disarms enabled architect", async () => {
    vi.mocked(api.getArchitect).mockResolvedValue({ ...architectSession, armed: true })
    vi.mocked(api.listArchitectPlans).mockResolvedValue([])
    vi.mocked(api.disarmArchitect).mockResolvedValue({ ...architectSession, armed: false })
    renderDeck()
    await waitFor(() => expect(screen.getByTestId("architect-disarm")).toBeTruthy())
    fireEvent.click(screen.getByTestId("architect-disarm"))
    await waitFor(() => expect(api.disarmArchitect).toHaveBeenCalledWith("lab", program.program_id))
  })
})