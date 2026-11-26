import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { AttemptStatus, ResearchSeat, ResearchTask } from "../types"
import { SeatInspector } from "./SeatInspector"

vi.mock("../api", () => ({
  assignTaskToSeat: vi.fn(),
  createAttempt: vi.fn(),
  issueAttemptGrant: vi.fn(),
  getAttemptOutputs: vi.fn().mockResolvedValue({ output_refs: [] }),
  listAttemptEvents: vi.fn().mockResolvedValue({ events: [], next_cursor: null, has_more: false }),
  listSeats: vi.fn(),
  listTasks: vi.fn(),
  startAttempt: vi.fn(),
}))

const seat: ResearchSeat = {
  seat_id: "seat-eeeeeeeeeeeeeeee",
  program_id: "prog-cccccccccccccccc",
  role: "researcher",
  title: "Seat A",
  mandate: "Explore",
  status: "active",
  assigned_task_ids: [],
  busy: false,
}

const tasks: ResearchTask[] = []

const attemptWithRun: AttemptStatus = {
  kind: "research_attempt",
  schema_version: 1,
  attempt_id: "att-aaaaaaaaaaaaaaaa",
  program_id: "prog-cccccccccccccccc",
  task_id: "task-dddddddddddddddd",
  seat_id: "seat-eeeeeeeeeeeeeeee",
  workspace: "lab",
  status: "running",
  execution_kind: "research_run",
  placement: "local",
  runtime_execution_id: "run-bbbbbbbbbbbbbbbb",
  run_id: "run-bbbbbbbbbbbbbbbb",
  lab_session_id: null,
  retry_of: null,
  attempt_number: 1,
  error: null,
  output_refs: [],
  metadata: {},
  created_at: "",
  updated_at: "",
  started_at: null,
  finished_at: null,
}

afterEach(() => {
  cleanup()
})

describe("SeatInspector lab bridge", () => {
  it("renders AttemptLaboratoryLink when attempt has run_id", () => {
    render(
      <SeatInspector
        name="lab"
        programId="prog-cccccccccccccccc"
        seat={seat}
        tasks={tasks}
        selectedAttempt={attemptWithRun}
        onFocusAttempt={() => undefined}
        onSeatAttemptsPatch={() => undefined}
        onTasksSeatsRefresh={() => undefined}
        externalError={null}
        onClearExternalError={() => undefined}
      />,
    )
    expect(screen.getByTestId("attempt-lab-link")).toBeTruthy()
    const link = screen.getByTestId("lab-entry-open")
    expect(link.getAttribute("href")).toMatch(/\/lab\/run\/run-bbbbbbbbbbbbbbbb/)
    expect(link.getAttribute("href")).toMatch(/program=prog-cccccccccccccccc/)
    expect(link.getAttribute("href")).toMatch(/seat=seat-eeeeeeeeeeeeeeee/)
    expect(link.getAttribute("href")).toMatch(/attempt=att-aaaaaaaaaaaaaaaa/)
  })
})