import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ReportView } from "./report"
import { disconnect, pair } from "./session"

const TOKEN = "test-launch-token-value"

afterEach(() => {
  cleanup()
  disconnect()
  vi.unstubAllGlobals()
})

describe("research report view", () => {
  it("renders an incomplete report without treating a hypothesis as a finding", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      expect(String(url)).toContain("/projects/lab-project/runs/run-1234abcd/report")
      expect(init?.headers && new Headers(init.headers).get("Authorization")).toBe(`Bearer ${TOKEN}`)
      return json({
        stored: { question: "Compare LoRA and QLoRA" },
        report: {
          report_id: "report-run-1234abcd",
          run_id: "run-1234abcd",
          project: "lab-project",
          run_completion: { lifecycle: "completed", state: "completed", stop_reason: "no_actionable_tasks", completed_at: "2026-10-30T00:00:00Z" },
          research_outcome: { disposition: "not_evaluated", objective_achieved: false, basis: "no_actionable_tasks is not a research conclusion." },
          overview: { question: "Compare LoRA and QLoRA", objective_note: "Objective was not stored.", workflow: [] },
          findings: { note: "No supported finding was stored.", evidence_labeled: [], contradicted: [], unanswered: [] },
          methodology: [{ stage: "finish", outcome: "completed", note: "Recorded as a stage event." }],
          sources: [{
            source_id: "chunk-1",
            paper_id: "lora_2021",
            chunk_id: "chunk-1",
            title: null,
            source_path: null,
            source_sha256: null,
            text_sha256: "abc",
            page_start: null,
            page_end: null,
            section: null,
            obtained: ["retrieved_passage"],
            text_included: false,
            omission_reason: "Passage text is omitted because redistribution status was not stored.",
            note: "This source was recorded by the run.",
          }],
          claims: [{
            claim_id: "claim-1",
            text: "The comparison is unfinished.",
            category: "insufficient",
            evidence_references: ["chunk-1"],
            supporting_references: [],
            contradicting_references: ["chunk-1"],
            missing_references: ["paper-missing"],
            settled: false,
          }],
          hypotheses: [{
            hypothesis_id: "hypothesis-001",
            statement: "QLoRA matches LoRA.",
            motivation: null,
            proposed_method: null,
            predictions: [],
            failure_conditions: [],
            evidence_references: ["chunk-1"],
            critique: { weaknesses: [], counterexamples: [{ scenario: "A quality drop." }] },
            finding: false,
          }],
          validation: { evaluations: [], computations: [], proposed_tests: [], note: "A missing check is not a pass." },
          limitations: ["No source text was copied."],
          unresolved: ["The question remains unresolved."],
          provenance: {
            checkpoint_id: "ckpt-1",
            evidence_sha256: "deadbeef",
            configuration_fingerprint: "fff",
            model_identity: "scripted",
            full_reproducibility: false,
            reproducibility_note: "Full reproducibility is not claimed.",
            artifact_links: [{ artifact_type: "hypothesis", artifact_id: "hypothesis-001", fingerprint: "abc" }],
          },
          scientific_honesty: {
            ok: true,
            violations: [],
            independent_verification_claims_allowed: false,
            chat_summary: {
              outcome_path: "not_evaluated",
              headline: "Not evaluated as a research conclusion.",
              nonpositive: true,
            },
          },
          export: { markdown: "# Compare LoRA and QLoRA\n", html: "<pre>Compare LoRA and QLoRA</pre>" },
          non_claim: "Nothing in this report is a discovery claim.",
        },
      })
    }))
    render(<ReportView name="lab-project" runId="run-1234abcd" />)
    expect(await screen.findByText("Compare LoRA and QLoRA")).toBeTruthy()
    expect(screen.getAllByText("not_evaluated").length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText("QLoRA matches LoRA.")).toBeTruthy()
    expect(screen.getByText(/not shown here as a finding/)).toBeTruthy()
    expect(screen.getByText(/paper-missing/)).toBeTruthy()
    expect(screen.getAllByRole("link", { name: "chunk-1" }).length).toBeGreaterThan(0)
    expect(screen.getByRole("link", { name: "hypothesis hypothesis-001" }).getAttribute("href")).toBe("#/p/lab-project/run/run-1234abcd/artifact/hypothesis/hypothesis-001")
    expect(screen.getByText(/redistribution status was not stored/)).toBeTruthy()
    expect(screen.getByTestId("scientific-honesty")).toBeTruthy()
    expect(screen.getByText(/Same-model critique is not independent verification/)).toBeTruthy()
    expect(screen.getByText(/non-positive first-class/)).toBeTruthy()
  })

  it("shows a missing report as an error", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "unknown_run", message: "the run is not stored" } }), { status: 404 })))
    render(<ReportView name="lab-project" runId="run-missing1" />)
    expect(await screen.findByRole("alert")).toBeTruthy()
    expect(screen.getByText(/not stored/)).toBeTruthy()
  })
})

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}
