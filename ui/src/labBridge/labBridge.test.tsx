import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { AttemptStatus } from "../types"
import { AttemptLaboratoryLink } from "./AttemptLaboratoryLink"
import { LabEntryChip } from "./LabEntryChip"
import {
  buildChatReturnHref,
  buildLabRunHref,
  clearFleetContextStorage,
  FLEET_CONTEXT_STORAGE_KEY,
  fleetContextForAttemptOpen,
  readFleetContextFromSearchParams,
  resolveAttemptLabRunId,
  resolveChatReturnContext,
  validateFleetQueryValue,
  writeFleetContextStorage,
} from "./contextContract"
import { useLabRunEvents } from "./useLabRunEvents"
import { renderHook, waitFor } from "@testing-library/react"
import * as api from "../api"

const attemptWithRun: AttemptStatus = {
  kind: "research_attempt",
  schema_version: 1,
  attempt_id: "att-aaaaaaaaaaaaaaaa",
  program_id: "prog-cccccccccccccccc",
  task_id: "task-dddddddddddddddd",
  seat_id: "seat-eeeeeeeeeeeeeeee",
  workspace: "demo",
  status: "running",
  execution_kind: "graph",
  placement: "local",
  runtime_execution_id: null,
  run_id: "run-bbbbbbbbbbbbbbbb",
  lab_session_id: null,
  retry_of: null,
  created_at: "",
  started_at: null,
  finished_at: null,
  error: null,
  output_refs: [],
  attempt_number: 1,
  metadata: {},
  updated_at: "2026-01-01T00:00:01Z",
}

afterEach(() => {
  cleanup()
  clearFleetContextStorage()
  vi.clearAllMocks()
})

describe("contextContract", () => {
  it("validates fleet id prefixes", () => {
    expect(validateFleetQueryValue("program", "prog-1")).toBe("prog-1")
    expect(validateFleetQueryValue("program", "bad")).toBeNull()
    expect(validateFleetQueryValue("conversation", "conv-1")).toBe("conv-1")
  })

  it("buildLabRunHref forwards hash fleet keys and conversation", () => {
    const params = new URLSearchParams({
      program: "prog-cccccccccccccccc",
      seat: "seat-eeeeeeeeeeeeeeee",
      task: "task-dddddddddddddddd",
      attempt: "att-aaaaaaaaaaaaaaaa",
      conversation: "conv-chat0000000001",
    })
    const ctx = readFleetContextFromSearchParams(params)
    const href = buildLabRunHref("alpha", "run-1234abcd", ctx)
    expect(href).toBe(
      "#/p/alpha/lab/run/run-1234abcd?" +
        "conversation=conv-chat0000000001&" +
        "program=prog-cccccccccccccccc&" +
        "seat=seat-eeeeeeeeeeeeeeee&" +
        "task=task-dddddddddddddddd&" +
        "attempt=att-aaaaaaaaaaaaaaaa",
    )
  })

  it("buildChatReturnHref restores partial fleet keys only", () => {
    const href = buildChatReturnHref("alpha", {
      conversationId: "conv-chat0000000001",
      programId: "prog-cccccccccccccccc",
      seatId: "seat-eeeeeeeeeeeeeeee",
    })
    expect(href).toBe(
      "#/p/alpha/chat/conv-chat0000000001?" +
        "program=prog-cccccccccccccccc&" +
        "seat=seat-eeeeeeeeeeeeeeee",
    )
  })

  it("buildChatReturnHref omits conversation path when absent", () => {
    expect(buildChatReturnHref("beta", { programId: "prog-x" })).toBe("#/p/beta/chat?program=prog-x")
  })

  it("resolveAttemptLabRunId never fabricates", () => {
    expect(resolveAttemptLabRunId(attemptWithRun)).toBe("run-bbbbbbbbbbbbbbbb")
    expect(resolveAttemptLabRunId({ ...attemptWithRun, run_id: null })).toBeNull()
    expect(resolveAttemptLabRunId(null)).toBeNull()
  })

  it("fleetContextForAttemptOpen binds attempt triple", () => {
    const ctx = fleetContextForAttemptOpen({
      programId: "prog-cccccccccccccccc",
      seatId: "seat-eeeeeeeeeeeeeeee",
      attempt: attemptWithRun,
      conversationId: "conv-1",
    })
    expect(ctx).toEqual({
      conversationId: "conv-1",
      programId: "prog-cccccccccccccccc",
      seatId: "seat-eeeeeeeeeeeeeeee",
      taskId: "task-dddddddddddddddd",
      attemptId: "att-aaaaaaaaaaaaaaaa",
    })
  })

  it("sessionStorage fallback when hash lacks fleet keys", () => {
    writeFleetContextStorage("alpha", {
      programId: "prog-stored00000000",
      seatId: "seat-stored00000000",
    })
    const ctx = resolveChatReturnContext("alpha", {})
    expect(ctx.programId).toBe("prog-stored00000000")
    expect(ctx.seatId).toBe("seat-stored00000000")
    expect(sessionStorage.getItem(FLEET_CONTEXT_STORAGE_KEY)).not.toBeNull()
    clearFleetContextStorage()
    expect(sessionStorage.getItem(FLEET_CONTEXT_STORAGE_KEY)).toBeNull()
  })
})

describe("LabEntryChip", () => {
  it("hides lab CTA when attempt has no run_id", () => {
    render(
      <LabEntryChip
        project="demo"
        mode="to-lab"
        attempt={{ run_id: null }}
      />,
    )
    expect(screen.getByTestId("lab-entry-disabled")).toBeTruthy()
    expect(screen.queryByTestId("lab-entry-open")).toBeNull()
  })

  it("links to lab with run id from attempt only", () => {
    render(
      <LabEntryChip
        project="demo"
        mode="to-lab"
        attempt={attemptWithRun}
        fleetContext={{
          programId: "prog-cccccccccccccccc",
          taskId: "task-dddddddddddddddd",
          attemptId: "att-aaaaaaaaaaaaaaaa",
        }}
      />,
    )
    const link = screen.getByTestId("lab-entry-open") as HTMLAnchorElement
    expect(link.href).toContain("/lab/run/run-bbbbbbbbbbbbbbbb")
    expect(link.href).toContain("program=prog-cccccccccccccccc")
  })

  it("back link restores chat path and fleet query", () => {
    render(
      <LabEntryChip
        project="demo"
        mode="to-chat"
        fleetContext={{
          conversationId: "conv-chat0000000001",
          programId: "prog-cccccccccccccccc",
          attemptId: "att-aaaaaaaaaaaaaaaa",
          taskId: "task-dddddddddddddddd",
          seatId: "seat-eeeeeeeeeeeeeeee",
        }}
      />,
    )
    const link = screen.getByTestId("lab-entry-back-chat") as HTMLAnchorElement
    expect(link.getAttribute("href")).toBe(
      "#/p/demo/chat/conv-chat0000000001?" +
        "program=prog-cccccccccccccccc&" +
        "seat=seat-eeeeeeeeeeeeeeee&" +
        "task=task-dddddddddddddddd&" +
        "attempt=att-aaaaaaaaaaaaaaaa",
    )
  })
})

describe("AttemptLaboratoryLink", () => {
  it("renders open laboratory when run_id present", () => {
    render(
      <AttemptLaboratoryLink
        project="demo"
        programId="prog-cccccccccccccccc"
        seatId="seat-eeeeeeeeeeeeeeee"
        attempt={attemptWithRun}
      />,
    )
    expect(screen.getByTestId("attempt-lab-link")).toBeTruthy()
    expect(screen.getByTestId("lab-entry-open")).toBeTruthy()
  })

  it("renders nothing without attempt", () => {
    const { container } = render(
      <AttemptLaboratoryLink
        project="demo"
        programId="prog-cccccccccccccccc"
        attempt={null}
      />,
    )
    expect(container.textContent).toBe("")
  })
})

describe("useLabRunEvents", () => {
  beforeEach(() => {
    vi.spyOn(api, "followRunEvents").mockImplementation(async (args) => {
      args.onConnection("connected")
      args.onEvent({
        event_id: "evt-1",
        event_type: "stage",
        sequence: 1,
        status: null,
        stage: "plan",
        operation: null,
        created_at: null,
        stop_code: null,
        stop_category: null,
        artifacts: [],
      })
      args.onCaughtUp()
    })
  })

  it("does not call followRunEvents without runId", async () => {
    renderHook(() => useLabRunEvents({ project: "demo", runId: null }))
    await waitFor(() => {
      expect(api.followRunEvents).not.toHaveBeenCalled()
    })
  })

  it("subscribes with followRunEvents when runId set", async () => {
    const { result } = renderHook(() =>
      useLabRunEvents({ project: "demo", runId: "run-bbbbbbbbbbbbbbbb" }),
    )
    await waitFor(() => {
      expect(api.followRunEvents).toHaveBeenCalledWith(
        expect.objectContaining({ project: "demo", runId: "run-bbbbbbbbbbbbbbbb" }),
      )
    })
    await waitFor(() => {
      expect(result.current.events.length).toBe(1)
      expect(result.current.connection).toBe("connected")
    })
  })
})