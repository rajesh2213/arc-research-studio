import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { SettingsView } from "./settings"
import { disconnect, pair } from "./session"

const TOKEN = "test-launch-token-value"

afterEach(() => {
  cleanup()
  disconnect()
  vi.unstubAllGlobals()
})

describe("settings", () => {
  it("shows an empty provider list, a write-only credential form, and the zero experiment budget", async () => {
    pair(TOKEN)
    const calls: { url: string; method: string; body: string }[] = []
    let providers: ProviderFixture[] = []
    let credentialRows: { reference: string; configured: boolean }[] = []
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase()
      calls.push({ url: String(url), method, body: String(init?.body ?? "") })
      const headers = new Headers(init?.headers)
      expect(headers.get("Authorization")).toBe(`Bearer ${TOKEN}`)
      if (method !== "GET") expect(headers.get("X-ARC-CSRF")).toBe(TOKEN)
      if (String(url).endsWith("/settings")) return json(settings(providers))
      if (String(url) === "/credentials" && method === "GET") return json({ credentials: credentialRows })
      if (String(url).endsWith("/corpus") && method === "GET") return json({ documents: [] })
      if (String(url).endsWith("/providers/bench") && method === "PUT") {
        providers = [{
          name: "bench", kind: "openai_compatible", locality: "local", credential: "lab-key", status: "credential_missing",
          detail: "The credential reference is not stored.", models: ["llama3"], granted: false, base_url: "http://127.0.0.1:11434/v1",
        }]
        return json(settings(providers))
      }
      if (method === "POST" && String(url) === "/credentials") {
        // Write-only store: success + configured status — never echo the secret.
        credentialRows = [{ reference: "lab-key", configured: true }]
        providers = providers.map((row) =>
          row.credential === "lab-key"
            ? { ...row, status: "connectivity_not_checked", detail: "Connectivity has not been checked. A configured name is not availability." }
            : row,
        )
        return json({ configured: true, replaced: false, reference: "lab-key" })
      }
      if (method === "DELETE") return json({ deleted: true })
      return json({})
    }))
    render(<SettingsView name="lab-project" />)
    expect(await screen.findByText("No providers are configured.")).toBeTruthy()
    expect(screen.getByText(/Experiment budget 0/)).toBeTruthy()
    expect(screen.getAllByText(/does not authorize experiment execution/).length).toBeGreaterThan(0)
    expect(screen.getByText(/Unavailable execution classes: supervised_worker, container, generated_code/)).toBeTruthy()
    expect(screen.getByTestId("literature-grants")).toBeTruthy()
    expect(screen.getByText(/fail-closed/i)).toBeTruthy()
    expect(screen.getByRole("button", { name: "Save literature grants" })).toBeTruthy()
    expect(screen.getByRole("button", { name: "Search papers" })).toBeTruthy()
    expect(screen.getByTestId("model-capability-editor")).toBeTruthy()
    expect(screen.getByText(/Model capability declaration/)).toBeTruthy()
    fireEvent.change(screen.getByLabelText("Preset"), { target: { value: "ollama" } })
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "bench" } })
    fireEvent.change(screen.getByLabelText("Model id"), { target: { value: "llama3" } })
    fireEvent.click(screen.getByRole("button", { name: "Save provider" }))
    expect((await screen.findAllByText(/credential_missing/)).length).toBeGreaterThan(0)
    const saved = calls.find((item) => item.url.endsWith("/providers/bench"))
    expect(saved?.body).not.toContain("sk-")
    expect(saved?.body).toContain("json_object")
    expect(saved?.body).toContain("http://127.0.0.1:11434/v1")
    expect(saved?.body).toContain("llama3")
    expect(saved?.body).toContain("provider_declared")
    expect(saved?.body).toContain("structured_json")
    expect(await screen.findByTestId("capability-registry")).toBeTruthy()
    expect(screen.getByText(/Adapter implements/)).toBeTruthy()
    expect(screen.getByText(/Connectivity \(GET \/models\)/)).toBeTruthy()
    fireEvent.change(screen.getByLabelText("Reference"), { target: { value: "lab-key" } })
    fireEvent.change(screen.getByLabelText("Secret"), { target: { value: "sk-test-secret-value-not-a-real-key" } })
    fireEvent.click(screen.getByRole("button", { name: "Save credential" }))
    // Confirmation is based on store success + non-secret configured status, not a secret read-back.
    expect(await screen.findByText("Credential stored and verified.")).toBeTruthy()
    expect((screen.getByLabelText("Secret") as HTMLInputElement).value).toBe("")
    expect(JSON.stringify(calls)).toContain("sk-test-secret-value-not-a-real-key")
    expect(document.body.textContent).not.toContain("sk-test-secret-value-not-a-real-key")
    expect(await screen.findByText(/lab-key · configured/)).toBeTruthy()
  })

  it("exposes native Anthropic and Gemini kinds without OpenAI structured_output modes", async () => {
    pair(TOKEN)
    const calls: { url: string; method: string; body: string }[] = []
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase()
      calls.push({ url: String(url), method, body: String(init?.body ?? "") })
      if (String(url).endsWith("/settings")) return json(settings([]))
      if (String(url) === "/credentials" && method === "GET") return json({ credentials: [] })
      if (String(url).endsWith("/corpus") && method === "GET") return json({ documents: [] })
      if (String(url).endsWith("/providers/claude") && method === "PUT") {
        return json(settings([{
          name: "claude",
          kind: "anthropic",
          locality: "remote",
          credential: "anth-key",
          status: "credential_missing",
          detail: "The credential reference is not stored.",
          models: ["claude-test"],
          granted: true,
          base_url: null,
        }]))
      }
      return json({})
    }))
    render(<SettingsView name="lab-project" />)
    expect(await screen.findByLabelText("Preset")).toBeTruthy()
    const kind = screen.getByLabelText("Kind") as HTMLSelectElement
    expect(Array.from(kind.options).map((item) => item.value)).toEqual(
      expect.arrayContaining(["openai_compatible", "anthropic", "gemini", "scripted"]),
    )
    fireEvent.change(screen.getByLabelText("Preset"), { target: { value: "anthropic_native" } })
    expect((screen.getByLabelText("Kind") as HTMLSelectElement).value).toBe("anthropic")
    expect(screen.queryByLabelText("Structured output mode")).toBeNull()
    expect(screen.getAllByText(/protocol-native structured JSON/i).length).toBeGreaterThan(0)
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "claude" } })
    fireEvent.change(screen.getByLabelText("Credential reference"), { target: { value: "anth-key" } })
    fireEvent.change(screen.getByLabelText("Model id"), { target: { value: "claude-test" } })
    fireEvent.click(screen.getByRole("button", { name: "Save provider" }))
    const saved = calls.find((item) => item.url.endsWith("/providers/claude"))
    expect(saved?.body).toContain('"kind":"anthropic"')
    expect(saved?.body).not.toContain("structured_output")
    expect(saved?.body).not.toContain("sk-")
    expect(await screen.findByText(/anthropic/)).toBeTruthy()
  })
})

type ProviderFixture = {
  name: string
  kind: string
  locality: string
  credential: string | null
  status: string
  detail: string
  models: string[]
  granted: boolean
  base_url: string | null
  capability_registry?: {
    adapter_implements: string[]
    adapter_note: string
    models: unknown[]
    connectivity_vs_capabilities: string
  }
}

function settings(providers: ProviderFixture[] = []): Record<string, unknown> {
  const withRegistry = providers.map((item) => ({
    ...item,
    capability_registry: item.capability_registry || {
      adapter_implements: ["text", "structured_json"],
      adapter_note: "openai_compatible and scripted adapters implement text and structured_json only.",
      models: item.models.map((model) => ({
        provider: item.name,
        model,
        kind: item.kind,
        adapter_implements: ["text", "structured_json"],
        model_capabilities: ["text", "structured_json"],
        capability_provenance: { text: "provider_declared", structured_json: "provider_declared" },
        record_source: "adapter_default",
        unknown_capabilities: ["tools", "streaming", "vision", "embeddings", "rerank"],
        capabilities: [],
        structured_path_valid: true,
        note: "Operator declarations are distinct from probed results.",
      })),
      connectivity_vs_capabilities:
        "Connectivity (GET /models) confirms reachability and listed model ids only. It does not record structured_json, tools, or streaming provenance.",
    },
  }))
  return {
    providers: withRegistry,
    routing: [],
    budgets: { max_model_calls: 20 },
    capabilities: { enabled: ["literature_review"] },
    permissions: {
      capability_classes: ["literature"],
      execution_classes: [],
      datasets: [],
      literature_sources: [],
      source_actions: {},
    },
    scholarly: {
      available_sources: ["arxiv", "openalex", "crossref"],
      live_connectors_enabled: true,
      note: "Online paper search is fail-closed: grant arxiv/openalex/crossref explicitly.",
    },
    execution: {
      experiment_budget: 0,
      unavailable_classes: ["supervised_worker", "container", "generated_code"],
      note: "A capability grant does not authorize experiment execution. The experiment budget stays at zero.",
    },
  }
}

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}
