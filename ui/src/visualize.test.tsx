import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { disconnect, pair } from "./session"
import { projectPoint, ScientificView, structureProblems } from "./visualize"

const TOKEN = "launch-token-for-visualization"

afterEach(() => {
  cleanup()
  disconnect()
  vi.unstubAllGlobals()
})

describe("scientific visualization", () => {
  it("projects, rotates and keeps stored coordinates in the declared unit", () => {
    const atom = { index: 1, element: "C", x: 1, y: 0, z: 0 }
    const resting = projectPoint(atom, 0, 0, 80, 0, 0)
    const turned = projectPoint(atom, Math.PI / 2, 0, 80, 0, 0)
    const closer = projectPoint(atom, 0, 0, 160, 0, 0)
    const shifted = projectPoint(atom, 0, 0, 80, 12, 0)
    expect(turned.x).not.toBe(resting.x)
    expect(closer.x).not.toBe(resting.x)
    expect(shifted.x).toBe(resting.x + 12)
    expect(structureProblems(document())).toEqual([])
    expect(structureProblems({ ...document(), units: { length: "nanometer" } })).toContain("Coordinates are not labeled in angstroms.")
  })

  it("loads a persisted structure by artifact id and does not embed the water fixture", async () => {
    pair(TOKEN)
    const urls: string[] = []
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      urls.push(String(url))
      if (String(url).includes("/projects/beta/")) return json(body())
      return json(body(), 404, "unknown_artifact", "The artifact was not found.")
    }))
    const view = render(<ScientificView name="alpha" runId="run-1234abcd" artifactId="artifact-abcdef" />)
    expect(await screen.findByRole("alert")).toBeTruthy()
    view.rerender(<ScientificView name="beta" runId="run-1234abcd" artifactId="artifact-abcdef" />)
    expect(await screen.findByText(/Evidence class/)).toBeTruthy()
    expect(screen.getByText(/length unit angstrom/)).toBeTruthy()
    expect(screen.getByText(/not empirical validity/)).toBeTruthy()
    expect(screen.getByText(/Atom 0/)).toBeTruthy()
    expect(urls.some((url) => url.includes("/projects/beta/runs/run-1234abcd/stored/artifact-abcdef"))).toBe(true)
    expect(urls.some((url) => url.includes(TOKEN))).toBe(false)
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }))
    expect(screen.getByText(/View scale 90/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Rotate" }))
    expect(screen.getByText(/Yaw 0.9/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Pan" }))
    expect(screen.getByText(/Pan 10, 0/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Reset view" }))
    expect(screen.getByText(/View scale 80/)).toBeTruthy()
    expect(screen.getByText(/Pan 0, 0/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Inspect H 1" }))
    expect(screen.getByText(/Atom 1 · H · 1.1, 0, 0 angstrom/)).toBeTruthy()
    expect(screen.getByText(/Bond 0–1 · order 1/)).toBeTruthy()
  })

  it("shows an unsupported artifact as a download instead of a structure", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => json({
      artifact: { artifact_id: "artifact-plain", digest: "ab".repeat(32), media_type: "text/plain", kind: "log", fingerprint: null },
      document: null,
      unsupported: true,
      text: "plain notes",
    })))
    render(<ScientificView name="lab-project" runId="run-1234abcd" artifactId="artifact-plain" />)
    expect(await screen.findByText("Unsupported format")).toBeTruthy()
    expect(screen.getByRole("button", { name: "Download text" })).toBeTruthy()
  })
})

function document() {
  return {
    representation: "molecular_structure",
    title: "Fixture structure",
    evidence_class: "synthetic_fixture",
    coordinate_system: "right_handed_cartesian",
    units: { length: "angstrom" },
    limitations: ["This rendering is not empirical validity."],
    provenance: {
      capability_id: "registered_operations:molecular",
      capability_version: "1.0.0",
      input_fingerprint: "c".repeat(64),
      producer: "molecular_fixture",
    },
    content_fingerprint: "d".repeat(64),
    payload: {
      formula: "CH",
      atoms: [
        { index: 0, element: "C", x: 0, y: 0, z: 0 },
        { index: 1, element: "H", x: 1.1, y: 0, z: 0 },
      ],
      bonds: [{ a: 0, b: 1, order: 1 }],
      checks: [],
    },
  }
}

function body() {
  return {
    artifact: { artifact_id: "artifact-abcdef", digest: "ab".repeat(32), media_type: "application/json", kind: "structure", fingerprint: "d".repeat(64) },
    document: document(),
    unsupported: false,
    text: null,
  }
}

function json(payload: unknown, status = 200, code = "unknown_artifact", message = "The artifact was not found."): Response {
  const value = status === 200 ? payload : { error: { code, message, fields: [] } }
  return new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } })
}
