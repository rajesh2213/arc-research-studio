import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { App, readRoute } from "./App"
import { disconnect } from "./session"

const TOKEN = "launch-token-for-the-screen"

afterEach(() => {
  cleanup()
  disconnect()
  location.hash = "#/"
  vi.unstubAllGlobals()
  localStorage.clear()
  sessionStorage.clear()
})

describe("application shell", () => {
  it("renders the pairing screen and keeps the token out of the page and storage", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({ projects: [] }),
    })
    render(<App />)
    expect(screen.getByRole("heading", { name: "Pair with ARC" })).toBeTruthy()
    expect(screen.getByText("ARC")).toBeTruthy()
    const input = screen.getByLabelText("Launch token") as HTMLInputElement
    setReactValue(input, TOKEN)
    fireEvent.click(screen.getByRole("button", { name: "Pair" }))
    await screen.findByText("Nothing here yet")
    expect(document.body.textContent ?? "").not.toContain(TOKEN)
    expect(location.href).not.toContain(TOKEN)
    for (let index = 0; index < localStorage.length; index += 1) {
      const key = localStorage.key(index)
      expect(key).not.toBeNull()
      expect(localStorage.getItem(key!)).not.toContain(TOKEN)
    }
    expect(sessionStorage.length).toBe(0)
  })

  it("shows an invalid token without rendering it", async () => {
    install({
      "/health": () => new Response(JSON.stringify({ error: { code: "token_invalid", message: "the launch token is invalid" } }), { status: 401 }),
    })
    render(<App />)
    const input = screen.getByLabelText("Launch token") as HTMLInputElement
    setReactValue(input, TOKEN)
    screen.getByRole("button", { name: "Pair" }).click()
    expect(await screen.findByRole("alert")).toBeTruthy()
    expect(screen.getByRole("alert").textContent).toContain("the launch token is invalid")
    expect(document.body.textContent ?? "").not.toContain(TOKEN)
  })

  it("shows an expired token on a later request", async () => {
    let calls = 0
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => {
        calls += 1
        
        if (calls > 2) {
          return new Response(JSON.stringify({ error: { code: "token_expired", message: "the launch token is no longer valid" } }), { status: 401 })
        }
        return json({ projects: [] })
      },
    })
    render(<App />)
    setReactValue(screen.getByLabelText("Launch token") as HTMLInputElement, TOKEN)
    screen.getByRole("button", { name: "Pair" }).click()
    await screen.findByText("Nothing here yet")
    screen.getByRole("button", { name: "Refresh" }).click()
    expect(await screen.findByText("the launch token is no longer valid")).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Pair with ARC" })).toBeTruthy()
  })

  it("creates a workspace and shows a configuration error from the server", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": (init) => {
        if ((init?.method ?? "GET") === "POST") {
          const body = JSON.parse(String(init?.body)) as { name?: string }
          if (body.name === "bad") {
            return new Response(JSON.stringify({ error: { code: "invalid_request", message: "the request is invalid", fields: ["name"] } }), { status: 400 })
          }
          return json({ name: body.name, fingerprint: "abc123abc123", schema_version: 1 })
        }
        return json({ projects: [] })
      },
    })
    render(<App />)
    await pair()
    location.hash = "#/new"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    await screen.findByRole("heading", { name: "New workspace" })
    setReactValue(screen.getByLabelText("Name") as HTMLInputElement, "bad")
    screen.getByRole("button", { name: "Create workspace" }).click()
    expect(await screen.findByText(/Fields: name/)).toBeTruthy()
  })

  it("opens chat as the default workspace destination and ignores a stale sibling load", async () => {
    let releaseAlpha: (response: Response) => void = () => {}
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({
        projects: [
          { name: "alpha", fingerprint: "aaaaaaaaaaaa", schema_version: 1 },
          { name: "beta", fingerprint: "bbbbbbbbbbbb", schema_version: 1 },
        ],
      }),
      "/projects/alpha/conversations": () => new Promise((resolve) => { releaseAlpha = resolve }),
      "/projects/alpha/branches": () => json({ project: "alpha", branches: [] }),
      "/projects/beta/conversations": () => json({ project: "beta", conversations: [] }),
      "/projects/beta/branches": () => json({ project: "beta", branches: [] }),
    })
    render(<App />)
    await pair()
    expect(screen.getByRole("link", { name: "alpha" })).toBeTruthy()
    location.hash = "#/p/alpha"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    await waitFor(() => {
      expect(location.hash).toBe("#/p/alpha/chat")
      expect(readRoute()).toEqual({ kind: "chat", project: "alpha" })
    })
    location.hash = "#/p/beta"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    await waitFor(() => {
      expect(location.hash).toBe("#/p/beta/chat")
    })
    expect(await screen.findByRole("heading", { name: "Research Studio" })).toBeTruthy()
    expect(document.querySelector(".nav a.nav-link.active")?.getAttribute("href")).toContain("/chat")
    releaseAlpha(json({ project: "alpha", conversations: [{ conversation_id: "stale", title: "stale alpha", created_at: "", updated_at: "", active_run_id: null, message_count: 1 }] }))
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 1, name: "Research Studio" })).toBeTruthy()
    })
    expect(screen.queryByText("stale alpha")).toBeNull()
    expect(screen.queryByRole("heading", { name: /What shall we research/ })).toBeNull()
  })

  it("aliases history to runs (experiments route) and keeps deep run routes", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({ projects: [{ name: "lab-project", fingerprint: "abc", schema_version: 1 }] }),
      "/projects/lab-project/conversations": () => json({ project: "lab-project", conversations: [] }),
      "/projects/lab-project/branches": () => json({ project: "lab-project", branches: [] }),
      "/projects/lab-project/runs": (_init, url) => {
        if (String(url).includes("scope=history")) {
          return json({
            project: "lab-project",
            scope: "history",
            runs: [{
              run_id: "run-1234abcd",
              state: "completed",
              lifecycle: "completed",
              stage: null,
              stop_reason: null,
              question: "Compare LoRA",
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:01Z",
              recoverable: false,
              recovery_error: null,
              checkpoint_id: null,
            }],
          })
        }
        return json({ project: "lab-project", runs: [] })
      },
      "/projects/lab-project/runs/run-1234abcd": () => json({
        run_id: "run-1234abcd",
        state: "completed",
        lifecycle: "completed",
        stage: null,
        stop_reason: null,
        checkpoint_id: null,
        recoverable: false,
        recovery_error: null,
      }),
      "/projects/lab-project/runs/run-1234abcd/artifacts": () => json({ artifacts: {} }),
      "/projects/lab-project/runs/run-1234abcd/report": () => json({ stored: { question: "Compare LoRA" } }),
      "/projects/lab-project/runs/run-1234abcd/stored": () => json({ artifacts: [] }),
    })
    render(<App />)
    await pair()

    location.hash = "#/p/lab-project/history"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    await waitFor(() => {
      expect(location.hash).toBe("#/p/lab-project/experiments")
    })
    
    expect(await screen.findByRole("heading", { name: "Run history" })).toBeTruthy()
    expect(screen.getByTestId("history-view")).toBeTruthy()

    location.hash = "#/p/lab-project/run/run-1234abcd"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    expect(await screen.findByText("run-1234abcd")).toBeTruthy()
    expect(readRoute()).toEqual({ kind: "run", project: "lab-project", runId: "run-1234abcd" })
  })

  it("collapses the sidebar, toggles theme, and starts new research", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({ projects: [{ name: "lab-project", fingerprint: "abc", schema_version: 1 }] }),
      "/projects/lab-project/conversations": (init) => {
        if ((init?.method ?? "GET") === "POST") {
          return json({
            project: "lab-project",
            conversation: {
              conversation_id: "conv-newresearch01",
              title: "Research chat",
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
              active_run_id: null,
              messages: [],
            },
          })
        }
        return json({ project: "lab-project", conversations: [] })
      },
      "/projects/lab-project/conversations/conv-newresearch01": () => json({
        project: "lab-project",
        conversation: {
          conversation_id: "conv-newresearch01",
          title: "Research chat",
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
          active_run_id: null,
          messages: [],
        },
      }),
      "/projects/lab-project/branches": () => json({ project: "lab-project", branches: [] }),
    })
    render(<App />)
    await pair()
    location.hash = "#/p/lab-project/chat"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    await screen.findByRole("heading", { name: "Research Studio" })

    const shell = document.querySelector(".shell") as HTMLElement
    expect(shell.classList.contains("shell-nav-collapsed")).toBe(false)
    fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }))
    expect(shell.classList.contains("shell-nav-collapsed")).toBe(true)
    expect(localStorage.getItem("arc-nav-collapsed")).toBe("1")
    fireEvent.click(screen.getByRole("button", { name: "Expand sidebar" }))
    expect(shell.classList.contains("shell-nav-collapsed")).toBe(false)

    const root = document.documentElement
    const before = root.getAttribute("data-theme")
    fireEvent.click(screen.getByRole("button", { name: /Switch to (light|dark) theme/ }))
    await waitFor(() => {
      expect(root.getAttribute("data-theme")).not.toBe(before)
    })

    fireEvent.click(screen.getByRole("button", { name: "New research" }))
    await waitFor(() => {
      expect(location.hash).toBe("#/p/lab-project/chat/conv-newresearch01")
    })
    expect(await screen.findByRole("heading", { level: 1, name: "Research Studio" })).toBeTruthy()
    expect(within(screen.getByRole("navigation", { name: "Workspace" })).getByRole("link", { name: "Research" })).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Threads" })).toBeTruthy()
    expect(document.querySelectorAll(".thread-list").length).toBe(1)
  })

  it("submits a question and opens the run returned by the server", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({ projects: [{ name: "lab-project", fingerprint: "abc", schema_version: 1 }] }),
      "/projects/lab-project": () => json({ name: "lab-project", fingerprint: "abcabcabcabc", schema_version: 1 }),
      "/projects/lab-project/capabilities": () => json({ project: "lab-project", enabled: ["literature_review"], manifests: [{ id: "literature_review", version: "1", title: "Literature", capability_class: "literature" }] }),
      "/projects/lab-project/providers": () => json({ project: "lab-project", providers: [{ name: "lab", kind: "scripted", locality: "local", credential: null }] }),
      "/projects/lab-project/conversations": () => json({ project: "lab-project", conversations: [] }),
      "/projects/lab-project/branches": () => json({ project: "lab-project", branches: [] }),
      "/projects/lab-project/runs": (init) => {
        if ((init?.method ?? "GET") === "POST") {
          const headers = new Headers(init?.headers)
          expect(headers.get("X-ARC-CSRF")).toBe(TOKEN)
          const body = JSON.parse(String(init?.body)) as { problem: { question: string }; execution?: unknown }
          expect(body.execution).toBeUndefined()
          expect(body.problem.question).toBe("Compare LoRA and QLoRA")
          return json({ run_id: "run-1234abcd", state: "prepared", lifecycle: null, stage: null, stop_reason: null, checkpoint_id: null, recoverable: false, recovery_error: null })
        }
        return json({ project: "lab-project", runs: [] })
      },
      "/projects/lab-project/runs/run-1234abcd": () => json({ run_id: "run-1234abcd", state: "running", lifecycle: "running", stage: "plan", stop_reason: null, checkpoint_id: null, recoverable: false, recovery_error: null }),
      "/projects/lab-project/runs/run-1234abcd/artifacts": () => json({ artifacts: {} }),
      "/projects/lab-project/runs/run-1234abcd/report": () => json({ stored: { question: "Compare LoRA and QLoRA" } }),
      "/projects/lab-project/runs/run-1234abcd/stored": () => json({ artifacts: [] }),
    })
    render(<App />)
    await pair()
    screen.getByRole("link", { name: "lab-project" }).click()
    await waitFor(() => {
      expect(location.hash).toBe("#/p/lab-project/chat")
    })
    await screen.findByRole("heading", { name: "Research Studio" })
    location.hash = "#/p/lab-project/ask"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    setReactValue(await screen.findByLabelText("Question") as HTMLInputElement, "Compare LoRA and QLoRA")
    screen.getByRole("button", { name: "Submit question" }).click()
    expect(await screen.findByText("run-1234abcd")).toBeTruthy()
    expect(await screen.findByText("running")).toBeTruthy()
  })

  it("shows a connection failure and can retry", async () => {
    let fail = true
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => {
        if (fail) throw new TypeError("offline")
        return json({ projects: [] })
      },
    })
    render(<App />)
    await pair()
    expect(await screen.findByText("The local ARC process is not responding.")).toBeTruthy()
    fail = false
    screen.getByRole("button", { name: "Retry" }).click()
    expect(await screen.findByText("Nothing here yet")).toBeTruthy()
  })

  it("renders the static structure sample", async () => {
    install({
      "/health": () => json({ status: "ok", bind: "127.0.0.1" }),
      "/projects": () => json({ projects: [] }),
    })
    render(<App />)
    await pair()
    location.hash = "#/structure"
    window.dispatchEvent(new HashChangeEvent("hashchange"))
    expect(await screen.findByRole("img", { name: "Sample lineage from question to synthesis" })).toBeTruthy()
    expect(screen.getByText(/not a research run/)).toBeTruthy()
  })
})

describe("readRoute", () => {
  it("maps preferred and legacy paths without losing deep links", () => {
    location.hash = "#/"
    expect(readRoute()).toEqual({ kind: "list" })
    location.hash = "#/p/demo"
    expect(readRoute()).toEqual({ kind: "project", project: "demo" })
    location.hash = "#/p/demo/chat"
    expect(readRoute()).toEqual({ kind: "chat", project: "demo" })
    location.hash = "#/p/demo/chat/conv-1"
    expect(readRoute()).toEqual({ kind: "chat", project: "demo", conversationId: "conv-1" })
    location.hash = "#/p/demo/studio/hypotheses"
    expect(readRoute()).toEqual({ kind: "studio", project: "demo", section: "hypotheses" })
    location.hash = "#/p/demo/studio"
    expect(readRoute()).toEqual({ kind: "studio", project: "demo", section: "overview" })
    location.hash = "#/p/demo/history"
    expect(readRoute()).toEqual({ kind: "experiments", project: "demo" })
    location.hash = "#/p/demo/experiments"
    expect(readRoute()).toEqual({ kind: "experiments", project: "demo" })
    location.hash = "#/p/demo/lab/run/run-1"
    expect(readRoute()).toEqual({ kind: "lab", project: "demo", runId: "run-1" })
    location.hash = "#/p/demo/lab/run/run-1?conversation=conv-1"
    expect(readRoute()).toEqual({ kind: "lab", project: "demo", runId: "run-1", conversationId: "conv-1" })
    location.hash = "#/p/demo/run/run-1/report"
    expect(readRoute()).toEqual({ kind: "report", project: "demo", runId: "run-1" })
    location.hash = "#/p/demo/fleet"
    expect(readRoute()).toEqual({ kind: "fleet", project: "demo" })
  })
})

async function pair() {
  setReactValue(screen.getByLabelText("Launch token") as HTMLInputElement, TOKEN)
  screen.getByRole("button", { name: "Pair" }).click()
  await screen.findByRole("heading", { name: "Your research workspaces" })
}

function install(routes: Record<string, (init?: RequestInit, url?: string) => Response | Promise<Response>>) {
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    const path = new URL(url, "http://127.0.0.1").pathname
    const handler = routes[path]
    if (!handler) return Promise.resolve(new Response(JSON.stringify({ error: { code: "unknown_route", message: path } }), { status: 404 }))
    try {
      return Promise.resolve(handler(init, url))
    } catch (error) {
      return Promise.reject(error)
    }
  }))
}

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

function setReactValue(input: HTMLInputElement | HTMLTextAreaElement, value: string) {
  fireEvent.change(input, { target: { value } })
}
