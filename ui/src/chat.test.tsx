import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ChatWorkspace } from "./chat"
import { disconnect, pair } from "./session"

const fetchMock = vi.fn()

function conversationHandlers() {
  return {
    onList: () => json({ project: "lab", conversations: [] }),
    onCreate: () => json({
      project: "lab",
      conversation: {
        conversation_id: "conv-aaaaaaaaaaaaaaaa",
        title: "Research chat",
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
        active_run_id: null,
        messages: [],
      },
    }),
    onMessage: () => json({
      project: "lab",
      conversation: {
        conversation_id: "conv-aaaaaaaaaaaaaaaa",
        title: "Compare LoRA and QLoRA",
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:01Z",
        active_run_id: "run-bbbbbbbbbbbbbbbb",
        messages: [
          {
            message_id: "msg-1",
            role: "user",
            text: "Compare LoRA and QLoRA",
            created_at: "2026-01-01T00:00:01Z",
            metadata: {},
          },
          {
            message_id: "msg-2",
            role: "assistant",
            text: "I'll treat this as idea-driven research.",
            created_at: "2026-01-01T00:00:02Z",
            metadata: {
              run_id: "run-bbbbbbbbbbbbbbbb",
              entry_mode: "idea",
              formalisation: { entry_mode: "idea", domain: "ml" },
            },
          },
        ],
      },
      user_message: {
        message_id: "msg-1",
        role: "user",
        text: "Compare LoRA and QLoRA",
        created_at: "2026-01-01T00:00:01Z",
      },
      assistant_message: {
        message_id: "msg-2",
        role: "assistant",
        text: "I'll treat this as idea-driven research.",
        created_at: "2026-01-01T00:00:02Z",
      },
      reply: "I'll treat this as idea-driven research.",
      formalisation: { entry_mode: "idea" },
      abstentions: [],
      can_start_run: true,
      run: {
        run_id: "run-bbbbbbbbbbbbbbbb",
        state: "running",
        lifecycle: "running",
        stage: "gather",
        stop_reason: null,
        checkpoint_id: null,
        recoverable: false,
        recovery_error: null,
      },
      problem: { question: "Compare LoRA and QLoRA" },
    }),
  }
}

describe("ChatWorkspace", () => {
  beforeEach(() => {
    fetchMock.mockReset()
    vi.stubGlobal("fetch", fetchMock)
    pair("test-token")
    location.hash = "#/p/lab/chat"
    localStorage.clear()
  })

  afterEach(() => {
    disconnect()
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it("loads threads and sends a chat message that starts a run", async () => {
    const handlers = conversationHandlers()
    fetchMock.mockImplementation(async (input: RequestInfo, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith("/conversations") && (!init || init.method === "GET" || !init.method)) {
        return handlers.onList()
      }
      if (url.endsWith("/conversations") && init?.method === "POST") {
        return handlers.onCreate()
      }
      if (url.includes("/messages") && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as { text: string }
        expect(body.text).toBe("Compare LoRA and QLoRA")
        return handlers.onMessage()
      }
      if (
        url.includes("/runs/run-bbbbbbbbbbbbbbbb")
        && !url.includes("events")
        && !url.includes("artifacts")
        && !url.includes("stored")
        && !url.includes("report")
      ) {
        return json({
          run_id: "run-bbbbbbbbbbbbbbbb",
          state: "running",
          lifecycle: "running",
          stage: "gather",
          stop_reason: null,
          checkpoint_id: null,
          recoverable: false,
          recovery_error: null,
        })
      }
      if (url.includes("/branches")) return json({ project: "lab", branches: [] })
      if (url.includes("/lineage")) return json({ project: "lab", branches: [], nodes: [], interventions: [] })
      if (url.includes("/artifacts")) return json({ project: "lab", artifacts: {} })
      if (url.includes("/stored")) return json({ project: "lab", artifacts: [] })
      if (url.includes("/events/stream")) {
        return new Response("event: caught_up\ndata: {}\n\n", {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        })
      }
      if (url.includes("/events")) return json({ project: "lab", events: [] })
      return json({ project: "lab", conversations: [] })
    })

    render(<ChatWorkspace name="lab" />)
    await screen.findByText(/No conversations yet/i)
    fireEvent.change(screen.getByLabelText(/Message/i), { target: { value: "Compare LoRA and QLoRA" } })
    fireEvent.click(screen.getByRole("button", { name: /Send/i }))
    await waitFor(() => {
      expect(screen.getByText(/idea-driven research/i)).toBeTruthy()
    })
    await waitFor(() => {
      expect(screen.getAllByTestId("research-plan-card").length).toBeGreaterThan(0)
      expect(screen.getAllByText(/generate framing/i).length).toBeGreaterThan(0)
      expect(screen.getAllByRole("link", { name: /Open laboratory/i }).length).toBeGreaterThan(0)
    })
    await waitFor(() => {
      expect(screen.getAllByText(/run-bbbbbbbbbbbbbbbb/i).length).toBeGreaterThan(0)
    })
    const labLinks = screen.getAllByRole("link", { name: /Open laboratory/i })
    expect(labLinks.some((node) => node.getAttribute("href")?.includes("conversation=conv-aaaaaaaaaaaaaaaa"))).toBe(true)
  })

  it("passes program_id to the message API when a Program is selected", async () => {
    const handlers = conversationHandlers()
    let posted: Record<string, unknown> | null = null
    location.hash = "#/p/lab/chat?program=prog-cccccccccccccccc"
    fetchMock.mockImplementation(async (input: RequestInfo, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith("/conversations") && (!init || init.method === "GET" || !init.method)) {
        return handlers.onList()
      }
      if (url.endsWith("/conversations") && init?.method === "POST") {
        return handlers.onCreate()
      }
      if (url.includes("/messages") && init?.method === "POST") {
        posted = JSON.parse(String(init.body)) as Record<string, unknown>
        return handlers.onMessage()
      }
      if (url.includes("/programs")) {
        return json({
          programs: [
            {
              program_id: "prog-cccccccccccccccc",
              title: "Studio",
              status: "active",
            },
          ],
        })
      }
      if (url.includes("/branches")) return json({ project: "lab", branches: [] })
      if (url.includes("/artifacts")) return json({ project: "lab", artifacts: {} })
      if (url.includes("/stored")) return json({ project: "lab", artifacts: [] })
      if (url.includes("/events")) return json({ project: "lab", events: [] })
      return json({})
    })

    render(<ChatWorkspace name="lab" />)
    await screen.findByText(/No conversations yet/i)
    fireEvent.change(screen.getByLabelText(/Message/i), {
      target: { value: "Create a research plan for comparing LoRA adapters on a fixed benchmark suite" },
    })
    fireEvent.click(screen.getByRole("button", { name: /Send/i }))
    await waitFor(() => {
      expect(posted?.program_id).toBe("prog-cccccccccccccccc")
    })
  })

  it("submits on Enter and keeps a newline on Shift+Enter", async () => {
    const handlers = conversationHandlers()
    let messagePosts = 0
    fetchMock.mockImplementation(async (input: RequestInfo, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith("/conversations") && (!init || init.method === "GET" || !init.method)) {
        return handlers.onList()
      }
      if (url.endsWith("/conversations") && init?.method === "POST") {
        return handlers.onCreate()
      }
      if (url.includes("/messages") && init?.method === "POST") {
        messagePosts += 1
        return handlers.onMessage()
      }
      if (url.includes("/runs/") && !url.includes("events")) {
        return json({
          run_id: "run-bbbbbbbbbbbbbbbb",
          state: "running",
          lifecycle: "running",
          stage: "gather",
          stop_reason: null,
          checkpoint_id: null,
          recoverable: false,
          recovery_error: null,
        })
      }
      if (url.includes("/branches")) return json({ project: "lab", branches: [] })
      if (url.includes("/artifacts")) return json({ project: "lab", artifacts: {} })
      if (url.includes("/stored")) return json({ project: "lab", artifacts: [] })
      if (url.includes("/events/stream")) {
        return new Response("event: caught_up\ndata: {}\n\n", { status: 200, headers: { "Content-Type": "text/event-stream" } })
      }
      if (url.includes("/events")) return json({ project: "lab", events: [] })
      return json({})
    })

    render(<ChatWorkspace name="lab" />)
    await screen.findByText(/No conversations yet/i)
    const textarea = screen.getByLabelText(/Message/i) as HTMLTextAreaElement

    fireEvent.change(textarea, { target: { value: "line one\nline two" } })
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true })
    expect(messagePosts).toBe(0)
    expect(textarea.value).toContain("\n")

    fireEvent.change(textarea, { target: { value: "Send on enter" } })
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: false })
    await waitFor(() => {
      expect(messagePosts).toBe(1)
    })
  })
})

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}