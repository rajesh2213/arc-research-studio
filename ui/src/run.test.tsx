import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { followRunEvents } from "./api"
import { RunView } from "./run"
import { disconnect, pair } from "./session"
import { WorkspaceOverview } from "./views"

const TOKEN = "launch-token-for-monitoring"
const EVENT = "event-" + "ab".repeat(16)
const NEXT = "event-" + "cd".repeat(16)

afterEach(() => {
  cleanup()
  disconnect()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("event stream client", () => {
  it("sends the bearer token, skips a duplicate, and resumes with Last-Event-ID", async () => {
    pair(TOKEN)
    const seen: string[] = []
    let calls = 0
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
      calls += 1
      const headers = new Headers(init?.headers)
      expect(headers.get("Authorization")).toBe(`Bearer ${TOKEN}`)
      expect(headers.get("X-ARC-CSRF")).toBeNull()
      if (calls === 1) {
        expect(headers.get("Last-Event-ID")).toBeNull()
        return sse(`id: ${EVENT}\nevent: stage\ndata: ${eventBody(EVENT, 0, "stage", "started")}\n\nid: ${EVENT}\nevent: stage\ndata: ${eventBody(EVENT, 0, "stage", "started")}\n\n`)
      }
      expect(headers.get("Last-Event-ID")).toBe(EVENT)
      return sse(`id: ${NEXT}\nevent: terminal\ndata: ${eventBody(NEXT, 1, "terminal", "completed")}\n\n: caught-up\n\n`)
    }))
    const controller = new AbortController()
    await followRunEvents({
      project: "lab-project",
      runId: "run-1234abcd",
      signal: controller.signal,
      cursor: () => seen.at(-1) ?? null,
      onEvent: (event) => seen.push(event.event_id),
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => undefined,
      onConnection: () => undefined,
    })
    expect(seen).toEqual([EVENT, NEXT])
    expect(calls).toBe(2)
  })

  it("stops on replay_unavailable without reading the log from the start", async () => {
    pair(TOKEN)
    const urls: string[] = []
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      urls.push(url)
      return new Response(JSON.stringify({ error: { code: "replay_unavailable", message: "that event is outside the retained history for this run" } }), { status: 409 })
    }))
    let replayed = false
    await followRunEvents({
      project: "lab-project",
      runId: "run-1234abcd",
      signal: new AbortController().signal,
      cursor: () => EVENT,
      onEvent: () => undefined,
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => { replayed = true },
      onConnection: () => undefined,
    })
    expect(replayed).toBe(true)
    expect(urls).toHaveLength(1)
    expect(urls[0]).not.toContain("after=")
  })

  it("stops when the launch token is rejected", async () => {
    pair(TOKEN)
    let calls = 0
    vi.stubGlobal("fetch", vi.fn(async () => {
      calls += 1
      return new Response(JSON.stringify({ error: { code: "token_expired", message: "the launch token is no longer valid" } }), { status: 401 })
    }))
    await followRunEvents({
      project: "lab-project",
      runId: "run-1234abcd",
      signal: new AbortController().signal,
      cursor: () => null,
      onEvent: () => undefined,
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => undefined,
      onConnection: () => undefined,
    })
    expect(calls).toBe(1)
    const { pairedSnapshot } = await import("./session")
    expect(pairedSnapshot()).toBe("signed-out")
  })

  it("reconnects while a run is not stored yet and stops on an unknown route", async () => {
    pair(TOKEN)
    let calls = 0
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      calls += 1
      if (String(url).includes("missing-route")) {
        return new Response(JSON.stringify({ error: { code: "unknown_route", message: "the route was not found" } }), { status: 404 })
      }
      if (calls === 1) {
        return new Response(JSON.stringify({ error: { code: "unknown_run", message: "the run is not stored" } }), { status: 404 })
      }
      return new Response(": caught-up\n\n", { status: 200, headers: { "Content-Type": "text/event-stream" } })
    }))
    const states: string[] = []
    await followRunEvents({
      project: "lab-project",
      runId: "run-1234abcd",
      signal: new AbortController().signal,
      cursor: () => null,
      onEvent: () => undefined,
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => undefined,
      onConnection: (state) => states.push(state),
    })
    expect(calls).toBe(2)
    expect(states).toContain("reconnecting")
    const closed: string[] = []
    await followRunEvents({
      project: "lab-project",
      runId: "missing-route",
      signal: new AbortController().signal,
      cursor: () => null,
      onEvent: () => undefined,
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => undefined,
      onConnection: (state) => closed.push(state),
    })
    expect(closed).toEqual(["closed"])
  })

  it("stops reading when the caller aborts", async () => {
    pair(TOKEN)
    const controller = new AbortController()
    vi.stubGlobal("fetch", vi.fn((_url: string, init?: RequestInit) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))
    })))
    const pending = followRunEvents({
      project: "lab-project",
      runId: "run-1234abcd",
      signal: controller.signal,
      cursor: () => null,
      onEvent: () => undefined,
      onCaughtUp: () => undefined,
      onReplayUnavailable: () => undefined,
      onConnection: () => undefined,
    })
    controller.abort()
    await pending
  })
})

describe("run monitoring", () => {
  it("shows a completed run, its question, budget, and artifact link", async () => {
    pair(TOKEN)
    install(baseRoutes({
      state: "completed",
      lifecycle: "completed",
      stage: "finish",
      stop_reason: "no_actionable_tasks",
      recoverable: false,
    }, `id: ${EVENT}\nevent: budget\ndata: ${JSON.stringify({ ...parsedEvent(EVENT, 0, "budget", "exhausted"), budget: { resource: "model_calls", amount: 1, limit: 1, remaining: 0 } })}\n\n: caught-up\n\n`))
    render(<RunView name="lab-project" runId="run-1234abcd" />)
    expect(await screen.findByText("Compare LoRA and QLoRA")).toBeTruthy()
    expect(screen.getByText("completed")).toBeTruthy()
    expect(screen.getByText(/model_calls/)).toBeTruthy()
    expect(screen.getByRole("link", { name: "hypothesis hyp-1" })).toBeTruthy()
    expect(screen.getByRole("link", { name: "Research report" }).getAttribute("href")).toBe("#/p/lab-project/run/run-1234abcd/report")
  })

  it("labels a cancelled run as cancelled rather than a successful completion", async () => {
    pair(TOKEN)
    install(baseRoutes({
      state: "cancelled",
      lifecycle: "limited",
      stage: "finish",
      stop_reason: "cancelled",
      recoverable: false,
    }, `: caught-up\n\n`))
    render(<RunView name="lab-project" runId="run-1234abcd" />)
    expect(await screen.findByText("cancelled")).toBeTruthy()
    expect(screen.getByText(/lifecycle is limited/)).toBeTruthy()
  })

  it("offers resume only for a recoverable checkpoint and explains a run that cannot resume", async () => {
    pair(TOKEN)
    install(baseRoutes({
      state: "interrupted",
      lifecycle: "interrupted",
      stage: "plan",
      stop_reason: "process_exit",
      checkpoint_id: "checkpoint-1",
      recoverable: true,
    }, `: caught-up\n\n`))
    render(<RunView name="lab-project" runId="run-1234abcd" />)
    expect(await screen.findByRole("button", { name: "Resume" })).toBeTruthy()
    cleanup()
    install(baseRoutes({
      state: "interrupted",
      lifecycle: "interrupted",
      stage: "plan",
      stop_reason: "process_exit",
      recoverable: false,
      recovery_error: "no_resumable_checkpoint",
    }, `: caught-up\n\n`))
    render(<RunView name="lab-project" runId="run-1234abcd" />)
    expect(await screen.findByText(/cannot be resumed/)).toBeTruthy()
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull()
  })

  it("confirms cancellation and records an approval without sending an execution grant", async () => {
    pair(TOKEN)
    const bodies: unknown[] = []
    install({
      ...baseRoutes({
        state: "running",
        lifecycle: "running",
        stage: "plan",
        stop_reason: null,
        recoverable: false,
      }, `id: ${EVENT}\nevent: approval\ndata: ${JSON.stringify({ ...parsedEvent(EVENT, 0, "approval", "requested"), action_id: "act-1", action_type: "experiment_execution" })}\n\n`),
      "/projects/lab-project/runs/run-1234abcd/cancel": (_url, init) => {
        expect(new Headers(init?.headers).get("X-ARC-CSRF")).toBe(TOKEN)
        return json({ run_id: "run-1234abcd", state: "cancelled", lifecycle: "limited", stage: "finish", stop_reason: "cancelled", checkpoint_id: null, recoverable: false, recovery_error: null })
      },
      "/projects/lab-project/runs/run-1234abcd/approvals": (_url, init) => {
        expect(new Headers(init?.headers).get("X-ARC-CSRF")).toBe(TOKEN)
        bodies.push(JSON.parse(String(init?.body)))
        return json({ run_id: "run-1234abcd", state: "limited", lifecycle: "limited", stage: "finish", stop_reason: "experiment_execution_unavailable", checkpoint_id: null, recoverable: false, recovery_error: null })
      },
    })
    vi.spyOn(window, "confirm").mockReturnValue(true)
    render(<RunView name="lab-project" runId="run-1234abcd" />)
    fireEvent.click(await screen.findByRole("button", { name: "Cancel run" }))
    expect(await screen.findByText(/lifecycle is limited/)).toBeTruthy()
    expect(screen.getByText(/does not execute the experiment/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Record decision" }))
    expect(await screen.findByText("limited")).toBeTruthy()
    expect(JSON.stringify(bodies[0])).not.toContain("experiment_execution_budget")
    expect(JSON.stringify(bodies[0])).toContain("experiment_execution")
  })

  it("keeps completed and failed runs in workspace history apart from the active run", async () => {
    pair(TOKEN)
    install({
      "/projects/lab-project": () => json({ name: "lab-project", fingerprint: "abcabcabcabc", schema_version: 1 }),
      "/projects/lab-project/capabilities": () => json({ project: "lab-project", enabled: [], manifests: [] }),
      "/projects/lab-project/providers": () => json({ project: "lab-project", providers: [] }),
      "/projects/lab-project/runs": (url) => {
        if (url.includes("scope=history")) {
          return json({
            scope: "history",
            runs: [
              historyRun("run-done00000001", "completed", "Stored question", "no_actionable_tasks", "2026-10-30T00:00:02Z"),
              historyRun("run-stop00000001", "failed", "Stopped question", "provider_failure", "2026-10-30T00:00:01Z"),
              historyRun("run-limit0000001", "limited", "Limited question", "budget_exhausted", "2026-10-30T00:00:00Z"),
            ],
          })
        }
        return json({
          runs: [{ run_id: "run-live00000001", state: "running", lifecycle: "running", stage: "plan", stop_reason: null, checkpoint_id: null, recoverable: false, recovery_error: null }],
        })
      },
    })
    render(<WorkspaceOverview name="lab-project" />)
    expect(await screen.findByRole("link", { name: "run-done00000001" })).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Running" })).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Completed" })).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Stopped" })).toBeTruthy()
    expect(screen.getByText(/provider_failure/)).toBeTruthy()
    expect(screen.getByText(/budget_exhausted/)).toBeTruthy()
    expect(screen.getByRole("link", { name: "run-live00000001" })).toBeTruthy()
  })
})

function historyRun(runId: string, lifecycle: string, question: string, stop: string, created: string) {
  return {
    run_id: runId,
    question,
    state: lifecycle,
    lifecycle,
    stage: "finish",
    stop_reason: stop,
    checkpoint_id: null,
    recoverable: false,
    recovery_error: null,
    created_at: created,
    updated_at: created,
  }
}

function baseRoutes(status: Record<string, unknown>, stream: string) {
  const body = {
    run_id: "run-1234abcd",
    checkpoint_id: null,
    recoverable: false,
    recovery_error: null,
    ...status,
  }
  return {
    "/projects/lab-project/runs/run-1234abcd": () => json(body),
    "/projects/lab-project/runs/run-1234abcd/report": () => json({ stored: { question: "Compare LoRA and QLoRA" }, report: "stored-run", artifacts: null, run: body }),
    "/projects/lab-project/runs/run-1234abcd/artifacts": () => json({
      artifacts: {
        hypotheses: [{ hypothesis_id: "hyp-1", kind: "claim" }],
        specifications: [],
        computations: [],
        evaluations: [],
        provenance: [{ link_id: "link-1", artifact_type: "hypothesis", artifact_id: "hyp-1", relation: "supports", fingerprint: "abc" }],
        checkpoints: [],
      },
    }),
    "/projects/lab-project/runs/run-1234abcd/events/stream": () => sse(stream),
  }
}

function install(routes: Record<string, (url: string, init?: RequestInit) => Response>) {
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    const path = new URL(url, "http://127.0.0.1").pathname
    const handler = routes[path]
    if (!handler) return Promise.resolve(new Response(JSON.stringify({ error: { code: "unknown_route", message: path } }), { status: 404 }))
    return Promise.resolve(handler(url, init))
  }))
}

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

function sse(text: string): Response {
  return new Response(text, { status: 200, headers: { "Content-Type": "text/event-stream" } })
}

function eventBody(id: string, sequence: number, eventType: string, status: string): string {
  return JSON.stringify(parsedEvent(id, sequence, eventType, status))
}

function parsedEvent(id: string, sequence: number, eventType: string, status: string) {
  return {
    event_id: id,
    sequence,
    event_type: eventType,
    status,
    stage: "plan",
    operation: null,
    created_at: "2026-10-30T00:00:00Z",
    stop_code: null,
    stop_category: null,
    artifacts: [],
  }
}
