import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { LabShell } from "./labShell"
import { getRendererPlugin, resolveViewKind } from "./labRegistry"
import { ModeBadge } from "./visualize"
import { disconnect, pair } from "./session"

const TOKEN = "launch-token-for-lab-shell"

afterEach(() => {
  cleanup()
  disconnect()
  vi.unstubAllGlobals()
})

describe("lab renderer registry", () => {
  it("resolves physics, molecule, and ML plugins", () => {
    expect(getRendererPlugin("molecular.structure_3d")?.view_kind).toBe("molecule_3d")
    expect(getRendererPlugin("aiml.training_curves")?.ui_component).toBe("ChartView")
    expect(resolveViewKind({ renderer_id: "physics.trajectory_1d" })).toBe("trajectory_2d")
    expect(getRendererPlugin("physics.oscillator_phase")?.view_kind).toBe("trajectory_2d")
    expect(getRendererPlugin("science.table")?.ui_component).toBe("TableView")
    expect(resolveViewKind({ representation: "chart" })).toBe("chart_2d")
    expect(resolveViewKind({ representation: "table" })).toBe("table")
  })
})

describe("mode badges", () => {
  it("renders mandatory mode honesty copy", () => {
    render(<ModeBadge mode="live" />)
    expect(screen.getByText("Live")).toBeTruthy()
    expect(screen.getByText(/simulation ≠ physical experiment/i)).toBeTruthy()
  })
})

describe("lab shell", () => {
  it("links back to chat with conversation when conversationId is known", () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => json({}, 404, "unknown_route", "missing")))
    render(<LabShell name="lab-project" conversationId="conv-from-chat" />)
    const chatLinks = screen.getAllByRole("link", { name: "Research chat" })
    expect(chatLinks.length).toBeGreaterThan(0)
    expect(chatLinks.every((node) => node.getAttribute("href") === "#/p/lab-project/chat/conv-from-chat")).toBe(true)
  })

  it("shows a calm empty state without fetching demo panels by default", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async () => json({}, 404, "unknown_route", "missing"))
    vi.stubGlobal("fetch", fetchMock)
    render(<LabShell name="lab-project" />)
    expect(await screen.findByRole("heading", { name: "Interactive laboratory" })).toBeTruthy()
    expect(screen.getByTestId("lab-empty-state")).toBeTruthy()
    expect(screen.getByText(/Laboratory is ready/)).toBeTruthy()
    expect(screen.queryByText(/Physics ready/)).toBeNull()
    expect(screen.queryByRole("button", { name: "Physics simulation" })).toBeNull()
    const requested = fetchMock.mock.calls.map((call) => String((call as unknown[])[0] ?? ""))
    expect(requested.some((url) => url.includes("/lab/demo"))).toBe(false)
  })

  it("loads unified demo panels only after explicit opt-in", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (String(url).includes("/lab/demo")) {
        return json({
          ok: true,
          triggers_llm: false,
          panels_include: { physics: true, molecule_3d: true, ml_curves: true, cs: true },
          catalog: { mode_badges_mandatory: true, efficiency: { viz_triggers_llm: false } },
          viewport: {
            active_panel_id: "panel-physics",
            triggers_llm: false,
            sse_streams_panel_bodies: false,
            panels: [
              {
                panel_id: "panel-physics",
                title: "Physics simulation",
                renderer_id: "physics.trajectory_1d",
                visualization_mode: "replay",
                mode_badge: { mode: "replay", label: "Replay", honesty: "Replaying stored frames." },
                artifact_ref: { artifact_id: "demo-physics" },
                payload: { kind: "physics_trajectory_artifact", model_id: "constant_acceleration", series: [{ t: 0, x: 0, v: 0 }, { t: 1, x: 1, v: 2 }] },
                resim: { available: true },
                honesty: ["Simulation ≠ physical experiment."],
                triggers_llm: false,
              },
              {
                panel_id: "panel-molecule",
                title: "Molecule 3D",
                renderer_id: "molecular.structure_3d",
                visualization_mode: "inspect",
                artifact_ref: { artifact_id: "demo-mol" },
                document: {
                  representation: "molecular_structure",
                  title: "Ethanol",
                  evidence_class: "computed_representation",
                  coordinate_system: "right_handed_cartesian",
                  units: { length: "angstrom" },
                  limitations: ["not crystal"],
                  provenance: { capability_id: "molecular:structure_from_smiles", capability_version: "1.1.0", input_fingerprint: "a".repeat(64), producer: "packs.molecular.structure" },
                  content_fingerprint: "b".repeat(64),
                  payload: { formula: "C2H6O", atoms: [{ index: 0, element: "C", x: 0, y: 0, z: 0 }], bonds: [], checks: [] },
                },
                triggers_llm: false,
              },
              {
                panel_id: "panel-ml",
                title: "ML training curves",
                renderer_id: "aiml.training_curves",
                visualization_mode: "inspect",
                artifact_ref: { artifact_id: "demo-ml" },
                document: {
                  representation: "chart",
                  title: "curve",
                  evidence_class: "computed_representation",
                  coordinate_system: null,
                  units: { value: "accuracy" },
                  limitations: ["synthetic"],
                  provenance: { capability_id: "aiml:train_eval", capability_version: "1.0.0", input_fingerprint: "c".repeat(64), producer: "packs.aiml.curves" },
                  content_fingerprint: "d".repeat(64),
                  payload: { series: [{ label: "e1", value: 0.5 }, { label: "e2", value: 0.9 }] },
                },
                triggers_llm: false,
              },
            ],
          },
        })
      }
      return json({}, 404, "unknown_route", "missing")
    }))
    render(<LabShell name="lab-project" />)
    expect(await screen.findByTestId("lab-empty-state")).toBeTruthy()
    expect(screen.getByTestId("lab-rail-left")).toBeTruthy()
    expect(screen.getByTestId("lab-stage")).toBeTruthy()
    expect(screen.getByTestId("lab-rail-right")).toBeTruthy()
    expect(screen.getByTestId("lab-tab-overview")).toBeTruthy()
    fireEvent.click(screen.getByTestId("lab-tab-trace"))
    expect(screen.getByTestId("lab-trace-tab")).toBeTruthy()
    fireEvent.click(screen.getByTestId("lab-tab-results"))
    expect(screen.getByTestId("lab-results-tab")).toBeTruthy()
    fireEvent.click(screen.getByTestId("lab-tab-overview"))
    fireEvent.click(screen.getByTestId("lab-show-demo"))
    expect(await screen.findByText(/Physics ready/)).toBeTruthy()
    expect(screen.getByText(/Molecule ready/)).toBeTruthy()
    expect(screen.getByText(/ML ready/)).toBeTruthy()
    expect(screen.getByText(/LLM triggers false/)).toBeTruthy()
    expect(screen.getByRole("button", { name: "Physics simulation" })).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Molecule 3D" }))
    expect(await screen.findByRole("heading", { name: "Molecule 3D" })).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "ML training curves" }))
    expect(await screen.findByRole("heading", { name: "ML training curves" })).toBeTruthy()
    expect(screen.getByRole("img", { name: "Chart" })).toBeTruthy()
    fireEvent.click(screen.getByTestId("lab-hide-demo"))
    expect(await screen.findByTestId("lab-empty-state")).toBeTruthy()
    expect(screen.queryByText(/Physics ready/)).toBeNull()
  })
})

function json(body: unknown, status = 200, code = "ok", message = "ok") {
  if (status >= 400) {
    return new Response(JSON.stringify({ error: { code, message } }), { status })
  }
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } })
}
