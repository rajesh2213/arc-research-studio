import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as api from "./api"
import { ContextRail } from "./contextRail"
import type { AttemptStatus, RunStatus } from "./types"

vi.mock("./programOperator", () => ({
  ProgramOperator: (props: { programId: string | null }) => (
    <div data-testid="program-operator-stub">{props.programId || "picker"}</div>
  ),
}))

vi.mock("./api", async () => {
  const actual = await vi.importActual<typeof import("./api")>("./api")
  return {
    ...actual,
    listClaims: vi.fn(),
  }
})

beforeEach(() => {
  vi.mocked(api.listClaims).mockResolvedValue({
    program_id: "prog-placeholder000000",
    claims: [],
    next_cursor: null,
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

const runStatus: RunStatus = {
  run_id: "run-bbbbbbbbbbbbbbbb",
  state: "running",
  lifecycle: "running",
  stage: "gather",
  stop_reason: null,
  checkpoint_id: null,
  recoverable: false,
  recovery_error: null,
}

const attempt: AttemptStatus = {
  kind: "research_attempt",
  schema_version: 1,
  attempt_id: "att-aaaaaaaaaaaaaaaa",
  program_id: "prog-cccccccccccccccc",
  task_id: "task-dddddddddddddddd",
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
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:01Z",
  started_at: "2026-01-01T00:00:01Z",
  finished_at: null,
}

describe("ContextRail Attempt panel", () => {
  it("labels Attempt and Research Run distinctly and offers cancel", () => {
    const onCancelAttempt = vi.fn()
    render(
      <ContextRail
        name="lab"
        runId={runStatus.run_id}
        collapsed={false}
        onToggle={() => undefined}
        status={runStatus}
        events={[]}
        artifacts={null}
        stored={[]}
        connection="live"
        branches={[]}
        controlPending=""
        canControlRun={() => true}
        pendingApprovals={() => []}
        onPause={() => undefined}
        onResume={() => undefined}
        onCancel={() => undefined}
        onBranch={() => undefined}
        onApprove={() => undefined}
        attempt={attempt}
        onCancelAttempt={onCancelAttempt}
      />,
    )
    expect(screen.getByTestId("attempt-status-panel")).toBeTruthy()
    expect(screen.getByText("Task Attempt")).toBeTruthy()
    expect(screen.getByText("Research Run")).toBeTruthy()
    expect(screen.getByTestId("attempt-id").textContent).toBe("att-aaaaaaaaaaaaaaaa")
    expect(screen.getByTestId("attempt-status").textContent).toBe("running")
    fireEvent.click(screen.getByTestId("attempt-cancel"))
    expect(onCancelAttempt).toHaveBeenCalled()
  })

  it("shows retry for terminal Attempt", () => {
    const onRetryAttempt = vi.fn()
    render(
      <ContextRail
        name="lab"
        runId={runStatus.run_id}
        collapsed={false}
        onToggle={() => undefined}
        status={{ ...runStatus, state: "completed", lifecycle: "completed" }}
        events={[]}
        artifacts={null}
        stored={[]}
        connection="done"
        branches={[]}
        controlPending=""
        canControlRun={() => false}
        pendingApprovals={() => []}
        onPause={() => undefined}
        onResume={() => undefined}
        onCancel={() => undefined}
        onBranch={() => undefined}
        onApprove={() => undefined}
        attempt={{ ...attempt, status: "failed", finished_at: "2026-01-01T00:01:00Z" }}
        onRetryAttempt={onRetryAttempt}
      />,
    )
    fireEvent.click(screen.getByTestId("attempt-retry"))
    expect(onRetryAttempt).toHaveBeenCalled()
  })

  it("labels seat on Attempt and mounts program operator when enabled", () => {
    render(
      <ContextRail
        name="lab"
        runId={runStatus.run_id}
        collapsed={false}
        onToggle={() => undefined}
        status={runStatus}
        events={[]}
        artifacts={null}
        stored={[]}
        connection="live"
        branches={[]}
        controlPending=""
        canControlRun={() => true}
        pendingApprovals={() => []}
        onPause={() => undefined}
        onResume={() => undefined}
        onCancel={() => undefined}
        onBranch={() => undefined}
        onApprove={() => undefined}
        attempt={{ ...attempt, seat_id: "seat-eeeeeeeeeeeeeeee" }}
        showProgramOperator
        programId="prog-cccccccccccccccc"
        selectedSeatId="seat-eeeeeeeeeeeeeeee"
        onOpenProgram={() => undefined}
        onSelectSeat={() => undefined}
        onFocusAttempt={() => undefined}
      />,
    )
    expect(screen.getByTestId("attempt-seat-label").textContent).toMatch(/seat-eeeeeeeeeeeeeeee/)
    expect(screen.getByTestId("program-operator-stub").textContent).toBe("prog-cccccccccccccccc")
    expect(screen.getAllByRole("link", { name: "Open laboratory" }).length).toBeGreaterThanOrEqual(1)
    const attemptLab = screen.getByTestId("lab-entry-open")
    expect(attemptLab.getAttribute("href")).toMatch(/\/lab\/run\/run-bbbbbbbbbbbbbbbb/)
    expect(attemptLab.getAttribute("href")).toMatch(/program=prog-cccccccccccccccc/)
    expect(attemptLab.getAttribute("href")).toMatch(/seat=seat-eeeeeeeeeeeeeeee/)
    expect(attemptLab.getAttribute("href")).toMatch(/attempt=att-aaaaaaaaaaaaaaaa/)
  })

  it("shows disabled attempt lab chip when run_id is absent", () => {
    render(
      <ContextRail
        name="lab"
        runId={null}
        collapsed={false}
        onToggle={() => undefined}
        status={null}
        events={[]}
        artifacts={null}
        stored={[]}
        connection=""
        branches={[]}
        controlPending=""
        canControlRun={() => false}
        pendingApprovals={() => []}
        onPause={() => undefined}
        onResume={() => undefined}
        onCancel={() => undefined}
        onBranch={() => undefined}
        onApprove={() => undefined}
        attempt={{ ...attempt, run_id: null, runtime_execution_id: null }}
        programId="prog-cccccccccccccccc"
      />,
    )
    expect(screen.getByTestId("lab-entry-disabled")).toBeTruthy()
    expect(screen.queryByTestId("lab-entry-open")).toBeNull()
  })
})

const railWithProgramProps = {
  name: "lab",
  runId: runStatus.run_id,
  collapsed: false,
  onToggle: () => undefined,
  status: runStatus,
  events: [],
  artifacts: null,
  stored: [],
  connection: "live",
  branches: [],
  controlPending: "",
  canControlRun: () => true,
  pendingApprovals: () => [],
  onPause: () => undefined,
  onResume: () => undefined,
  onCancel: () => undefined,
  onBranch: () => undefined,
  onApprove: () => undefined,
  showProgramOperator: true,
  onOpenProgram: () => undefined,
  onSelectSeat: () => undefined,
  onFocusAttempt: () => undefined,
}

describe("ContextRail ClaimsPanel integration", () => {
  it("omits claims panel when program operator rail is disabled", () => {
    render(
      <ContextRail
        {...railWithProgramProps}
        showProgramOperator={false}
        programId="prog-cccccccccccccccc"
      />,
    )
    expect(screen.queryByTestId("claims-panel")).toBeNull()
  })

  it("mounts claims panel with workspace name and program id", async () => {
    const programId = "prog-cccccccccccccccc"
    vi.mocked(api.listClaims).mockResolvedValue({
      program_id: programId,
      claims: [],
      next_cursor: null,
    })
    render(
      <ContextRail
        {...railWithProgramProps}
        programId={programId}
      />,
    )
    expect(screen.getByTestId("claims-panel")).toBeTruthy()
    expect(screen.getByTestId("claims-honesty-copy").textContent).toMatch(/ledger/)
    await waitFor(() => expect(api.listClaims).toHaveBeenCalledWith(
      "lab",
      programId,
      expect.objectContaining({ limit: 50 }),
      expect.any(AbortSignal),
    ))
    expect(screen.getByLabelText("Status")).toBeTruthy()
    expect(screen.queryByRole("button", { name: /attest/i })).toBeNull()
  })

  it("shows program picker copy when program id is unset", () => {
    render(
      <ContextRail
        {...railWithProgramProps}
        programId={null}
      />,
    )
    expect(screen.getByTestId("claims-panel-no-program")).toBeTruthy()
    expect(api.listClaims).not.toHaveBeenCalled()
  })
})
