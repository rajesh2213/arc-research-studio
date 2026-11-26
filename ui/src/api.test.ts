import { afterEach, describe, expect, it, vi } from "vitest"
import {
  assignTaskToSeat,
  createAttempt,
  createProgramEvidence,
  createSeat,
  getAttemptOutputs,
  getClaim,
  getClaimHistory,
  getClaimVerification,
  getEvidence,
  linkClaimEvidence,
  listAttemptEvents,
  listClaimEvidenceLinks,
  listClaims,
  listClaimVersions,
  listClaimRelationships,
  listSeats,
  proposeClaim,
  request,
  requestClaimVerification,
  researchBody,
  startAttempt,
  startRun,
} from "./api"
import { disconnect, pair } from "./session"
import type { ProblemDraft } from "./types"

const TOKEN = "launch-token-value-not-stored"

const LAB = "lab"
const PROG = "prog-dddddddddddddddd"

function f4ProgramBase(name: string, programId: string): string {
  return `/projects/${encodeURIComponent(name)}/programs/${encodeURIComponent(programId)}`
}

function assertF4Path(url: unknown, path: string): void {
  const s = String(url)
  expect(s).toBe(path)
  expect(s).not.toContain("/programs/programs/")
}

afterEach(() => {
  disconnect()
  vi.unstubAllGlobals()
  localStorage.clear()
  sessionStorage.clear()
})

describe("api client", () => {
  it("sends the bearer token and the csrf header on writes", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => json({ ok: true }))
    vi.stubGlobal("fetch", fetchMock)
    await request("/projects", { method: "POST", body: "{}" })
    const headers = new Headers(fetchMock.mock.calls[0][1]?.headers)
    expect(headers.get("Authorization")).toBe(`Bearer ${TOKEN}`)
    expect(headers.get("X-ARC-CSRF")).toBe(TOKEN)
    expect(localStorage.length).toBe(0)
    expect(sessionStorage.length).toBe(0)
  })

  it("does not send a csrf header on a read", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => json({ status: "ok" }))
    vi.stubGlobal("fetch", fetchMock)
    await request("/health")
    const headers = new Headers(fetchMock.mock.calls[0][1]?.headers)
    expect(headers.get("Authorization")).toBe(`Bearer ${TOKEN}`)
    expect(headers.get("X-ARC-CSRF")).toBeNull()
  })

  it("reports an invalid token without keeping it", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "token_invalid", message: "the launch token is invalid" } }), { status: 401 })))
    await expect(request("/health")).rejects.toMatchObject({ code: "token_invalid" })
    const { pairedSnapshot } = await import("./session")
    expect(pairedSnapshot()).toBe("signed-out")
  })

  it("reports an expired token", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "token_expired", message: "the launch token is no longer valid" } }), { status: 401 })))
    await expect(request("/health")).rejects.toMatchObject({ code: "token_expired" })
  })

  it("reports a missing process", async () => {
    pair(TOKEN)
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("failed") }))
    await expect(request("/health")).rejects.toMatchObject({ code: "unavailable" })
  })

  it("submits a research problem without an execution grant", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => json({ run_id: "run-1234abcd", state: "prepared", lifecycle: null, stage: null, stop_reason: null, checkpoint_id: null, recoverable: false, recovery_error: null }))
    vi.stubGlobal("fetch", fetchMock)
    const draft: ProblemDraft = {
      question: "Compare LoRA and QLoRA",
      entryMode: "idea",
      costMode: "economical",
      objective: "A short comparison",
      scope: "",
      domain: "",
      investigation: ["literature"],
      assumptions: "Both are adapters\n",
      constraints: "",
      equations: "",
      predictions: "LoRA adapts with fewer trainable parameters",
      failureConditions: "",
      gapLimitation: "",
      gapDoi: "",
      gapArxiv: "",
      gapUrl: "",
      recordComputation: false,
    }
    await startRun("lab-project", draft)
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body)) as { problem: Record<string, unknown>; execution?: unknown }
    expect(body.execution).toBeUndefined()
    expect(body.problem.question).toBe("Compare LoRA and QLoRA")
    expect(body.problem.entry_mode).toBe("idea")
    expect(body.problem.investigation).toEqual(["literature"])
    expect(body.problem.idea).toEqual({
      equations: [],
      predictions: ["LoRA adapts with fewer trainable parameters"],
      failure_conditions: [],
    })
    expect(JSON.stringify(body)).not.toContain("experiment_execution_budget")
    expect(JSON.stringify(body)).not.toContain("develop_methods")
    expect(researchBody(draft).problem.assumptions).toEqual(["Both are adapters"])
  })

  it("calls F3a seat list/create and assign paths", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/seats") && (!init?.method || init.method === "GET")) {
        return json({ seats: [{ seat_id: "seat-aaaaaaaaaaaaaaaa", role: "researcher", assigned_task_ids: [] }] })
      }
      if (String(url).includes("/seats") && init?.method === "POST") {
        return json({ seat: { seat_id: "seat-bbbbbbbbbbbbbbbb", role: "analyst", assigned_task_ids: [] } })
      }
      if (String(url).includes("/assign")) {
        return json({ task: { task_id: "task-cccccccccccccccc", seat_id: "seat-bbbbbbbbbbbbbbbb" } })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const seats = await listSeats("lab", "prog-dddddddddddddddd")
    expect(seats).toHaveLength(1)
    expect(String(fetchMock.mock.calls[0][0])).toContain(
      "/projects/lab/programs/prog-dddddddddddddddd/seats?include_busy=1",
    )

    const created = await createSeat("lab", "prog-dddddddddddddddd", {
      role: "analyst",
      mandate: "Independently investigate the objective.",
      title: "Analyst A",
    })
    expect(created.seat_id).toBe("seat-bbbbbbbbbbbbbbbb")
    const createBody = JSON.parse(String(fetchMock.mock.calls[1][1]?.body)) as Record<string, unknown>
    expect(createBody).toMatchObject({
      role: "analyst",
      mandate: "Independently investigate the objective.",
      title: "Analyst A",
      status: "active",
    })

    await assignTaskToSeat("lab", "prog-dddddddddddddddd", "task-cccccccccccccccc", "seat-bbbbbbbbbbbbbbbb")
    expect(String(fetchMock.mock.calls[2][0])).toContain(
      "/programs/prog-dddddddddddddddd/tasks/task-cccccccccccccccc/assign",
    )
    expect(JSON.parse(String(fetchMock.mock.calls[2][1]?.body))).toEqual({ seat_id: "seat-bbbbbbbbbbbbbbbb" })
  })

  it("sends Idempotency-Key on F4 mutating claim calls", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) =>
      json({
        project: "lab",
        program_id: "prog-dddddddddddddddd",
        claim: { claim_id: "claim-aaaaaaaaaaaaaaaa", program_id: "prog-dddddddddddddddd", status: "Proposed", head_version_id: "cver-bbbbbbbbbbbbbbbb" },
        claim_version: { claim_version_id: "cver-bbbbbbbbbbbbbbbb", claim_id: "claim-aaaaaaaaaaaaaaaa", program_id: "prog-dddddddddddddddd", statement: "S" },
        replayed: false,
      }),
    )
    vi.stubGlobal("fetch", fetchMock)
    await proposeClaim(LAB, PROG, { statement: "S", idempotency_key: "idem-1" })
    const headers = new Headers(fetchMock.mock.calls[0][1]?.headers)
    expect(headers.get("Idempotency-Key")).toBe("idem-1")
    expect(headers.get("X-ARC-CSRF")).toBe(TOKEN)
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body)) as Record<string, unknown>
    expect(body).toMatchObject({ statement: "S", idempotency_key: "idem-1" })
    assertF4Path(fetchMock.mock.calls[0][0], `${f4ProgramBase(LAB, PROG)}/claims`)
  })

  it("replays propose claim idempotently and surfaces idempotency_conflict", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      const path = String(url)
      if (path === `${f4ProgramBase(LAB, PROG)}/claims` && init?.method === "POST") {
        const raw = JSON.parse(String(init.body)) as { statement?: string }
        if (raw.statement === "Other statement") {
          return new Response(
            JSON.stringify({
              error: {
                code: "idempotency_conflict",
                message: "idempotency key already bound to different claim content",
                fields: ["idempotency_key"],
              },
            }),
            { status: 409, headers: { "Content-Type": "application/json" } },
          )
        }
        return json({
          project: LAB,
          program_id: PROG,
          claim: {
            claim_id: "claim-aaaaaaaaaaaaaaaa",
            program_id: PROG,
            status: "Proposed",
            head_version_id: "cver-bbbbbbbbbbbbbbbb",
          },
          claim_version: {
            claim_version_id: "cver-bbbbbbbbbbbbbbbb",
            claim_id: "claim-aaaaaaaaaaaaaaaa",
            program_id: PROG,
            statement: "S",
          },
          replayed: true,
        })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const replayed = await proposeClaim(LAB, PROG, { statement: "S", idempotency_key: "idem-1" })
    expect(replayed.replayed).toBe(true)
    assertF4Path(fetchMock.mock.calls[0][0], `${f4ProgramBase(LAB, PROG)}/claims`)

    await expect(
      proposeClaim(LAB, PROG, { statement: "Other statement", idempotency_key: "idem-1" }),
    ).rejects.toMatchObject({ code: "idempotency_conflict", status: 409 })
    assertF4Path(fetchMock.mock.calls[1][0], `${f4ProgramBase(LAB, PROG)}/claims`)
  })

  it("lists and gets claims with filter query parameters", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string) => {
      const s = String(url)
      if (s.includes("/claims?")) {
        if (s.includes("status=Verified")) {
          return json({ program_id: "prog-p", claims: [], next_cursor: null })
        }
        return json({
          program_id: "prog-p",
          claims: [{ claim_id: "claim-a", program_id: "prog-p", status: "Proposed", head_version_id: "cver-a" }],
          next_cursor: "claim-a",
        })
      }
      if (String(url).match(/\/claims\/claim-a$/)) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim: { claim_id: "claim-a", program_id: "prog-p", status: "Proposed", head_version_id: "cver-a" },
          claim_version: { claim_version_id: "cver-a", claim_id: "claim-a", program_id: "prog-p", statement: "A" },
        })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const page = await listClaims("lab", "prog-p", { status: "Proposed", limit: 10 })
    expect(page.claims).toHaveLength(1)
    assertF4Path(
      fetchMock.mock.calls[0][0],
      `${f4ProgramBase("lab", "prog-p")}/claims?status=Proposed&limit=10`,
    )

    const empty = await listClaims("lab", "prog-p", { status: "Verified" })
    expect(empty.claims).toEqual([])
    expect(empty.next_cursor).toBeNull()

    const one = await getClaim("lab", "prog-p", "claim-a")
    expect(one.claim.claim_id).toBe("claim-a")
    assertF4Path(fetchMock.mock.calls[fetchMock.mock.calls.length - 1][0], `${f4ProgramBase("lab", "prog-p")}/claims/claim-a`)
  })

  it("calls claim versions, history, and relationships read paths", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string) => {
      const s = String(url)
      if (s.includes("/versions/cver-2")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          claim_version: { claim_version_id: "cver-2", claim_id: "claim-a", program_id: "prog-p", statement: "v2" },
        })
      }
      if (s.endsWith("/versions")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          versions: [
            { claim_version_id: "cver-1", claim_id: "claim-a", program_id: "prog-p", statement: "v1" },
            { claim_version_id: "cver-2", claim_id: "claim-a", program_id: "prog-p", statement: "v2" },
          ],
        })
      }
      if (s.includes("/history")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          events: [{ event_id: "pevt-1", sequence: 1, program_id: "prog-p", event_type: "claim_proposed" }],
          results: [],
          decisions: [],
          next_cursor: 1,
        })
      }
      if (s.includes("/relationships")) {
        return json({ project: "lab", program_id: "prog-p", claim_id: "claim-a", relationships: [] })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const versions = await listClaimVersions("lab", "prog-p", "claim-a")
    expect(versions.versions).toHaveLength(2)
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/versions"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/versions`,
    )
    const history = await getClaimHistory("lab", "prog-p", "claim-a", { limit: 5 })
    expect(history.events[0]?.event_type).toBe("claim_proposed")
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).includes("/history"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/history?limit=5`,
    )
    const rels = await listClaimRelationships("lab", "prog-p", "claim-a")
    expect(rels.relationships).toEqual([])
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/relationships"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/relationships`,
    )
  })

  it("creates evidence, links to claim, and requests verification", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      const s = String(url)
      const method = init?.method ?? "GET"
      if (s.endsWith("/evidence") && method === "POST" && !s.includes("/claims/")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          evidence: { evidence_id: "evid-aaaaaaaaaaaaaaaa", program_id: "prog-p" },
          replayed: false,
        })
      }
      if (s.includes("/claims/claim-a/evidence") && method === "GET") {
        return json({ project: "lab", program_id: "prog-p", claim_id: "claim-a", evidence: [] })
      }
      if (s.includes("/claims/claim-a/evidence") && method === "POST") {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          claim: { claim_id: "claim-a", program_id: "prog-p", status: "Supported", head_version_id: "cver-a" },
          link: { evidence_id: "evid-aaaaaaaaaaaaaaaa", polarity: "supports" },
          replayed: false,
        })
      }
      if (s.includes("/evidence/evid-")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          evidence: { evidence_id: "evid-aaaaaaaaaaaaaaaa", program_id: "prog-p" },
        })
      }
      if (s.endsWith("/verify")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          claim: { claim_id: "claim-a", program_id: "prog-p", status: "Verification pending", head_version_id: "cver-a" },
          verification_task: { task_id: "task-v", program_id: "prog-p", title: "Verify", status: "active", metadata: { purpose: "verification" } },
          attempt: { attempt_id: "att-v", status: "queued", run_id: null },
          replayed: false,
        })
      }
      if (s.endsWith("/verification")) {
        return json({
          project: "lab",
          program_id: "prog-p",
          claim_id: "claim-a",
          claim: { claim_id: "claim-a", program_id: "prog-p", status: "Verification pending", head_version_id: "cver-a" },
          verification: {
            task: { task_id: "task-v", program_id: "prog-p", title: "Verify", status: "active" },
            active: true,
            attempts: [{ attempt_id: "att-v", status: "queued" }],
            results: [],
          },
        })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const ev = await createProgramEvidence("lab", "prog-p", {
      kind: "operator_upload",
      idempotency_key: "ev-1",
      statement: "Table row.",
    })
    expect(ev.evidence.evidence_id).toBe("evid-aaaaaaaaaaaaaaaa")
    assertF4Path(fetchMock.mock.calls[0][0], `${f4ProgramBase("lab", "prog-p")}/evidence`)

    const linksBefore = await listClaimEvidenceLinks("lab", "prog-p", "claim-a")
    expect(linksBefore.evidence).toEqual([])

    const linked = await linkClaimEvidence("lab", "prog-p", "claim-a", {
      evidence_id: "evid-aaaaaaaaaaaaaaaa",
      polarity: "supports",
      idempotency_key: "link-1",
    })
    expect(linked.claim?.status).toBe("Supported")
    const linkCall = fetchMock.mock.calls.find(
      (c) => c[1]?.method === "POST" && String(c[0]) === `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/evidence`,
    )
    const linkBody = JSON.parse(String(linkCall?.[1]?.body))
    expect(linkBody).toEqual({ evidence_id: "evid-aaaaaaaaaaaaaaaa", polarity: "supports", idempotency_key: "link-1" })
    assertF4Path(linkCall?.[0], `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/evidence`)

    const row = await getEvidence("lab", "prog-p", "evid-aaaaaaaaaaaaaaaa")
    expect(row.evidence.evidence_id).toBe("evid-aaaaaaaaaaaaaaaa")
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).includes("/evidence/evid-"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/evidence/evid-aaaaaaaaaaaaaaaa`,
    )

    const verify = await requestClaimVerification("lab", "prog-p", "claim-a", {
      idempotency_key: "verify-1",
      start: false,
    })
    expect(verify.verification_task.task_id).toBe("task-v")
    expect(verify.attempt?.status).toBe("queued")
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/verify"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/verify`,
    )

    const view = await getClaimVerification("lab", "prog-p", "claim-a")
    expect(view.verification?.active).toBe(true)
    assertF4Path(
      fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/verification"))?.[0],
      `${f4ProgramBase("lab", "prog-p")}/claims/claim-a/verification`,
    )
  })

  it("surfaces F4 API errors from failed claim requests", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (_url: string) =>
      new Response(JSON.stringify({ error: { code: "unknown_claim", message: "claim was not found" } }), { status: 404 }),
    )
    vi.stubGlobal("fetch", fetchMock)
    await expect(getClaim("lab", "prog-p", "claim-missing00000000")).rejects.toMatchObject({ code: "unknown_claim", status: 404 })
    assertF4Path(fetchMock.mock.calls[0][0], `${f4ProgramBase("lab", "prog-p")}/claims/claim-missing00000000`)
  })

  it("calls attempt start/events/outputs paths for seat execution", async () => {
    pair(TOKEN)
    const fetchMock = vi.fn(async (url: string) => {
      if (String(url).endsWith("/start")) {
        return json({ attempt: { attempt_id: "att-aaaaaaaaaaaaaaaa", status: "running", seat_id: "seat-x" } })
      }
      if (String(url).includes("/events")) {
        return json({
          program_id: "prog-p",
          task_id: "task-t",
          attempt_id: "att-aaaaaaaaaaaaaaaa",
          run_id: "run-r",
          events: [],
          next_cursor: null,
          exhausted: true,
        })
      }
      if (String(url).includes("/outputs")) {
        return json({
          program_id: "prog-p",
          task_id: "task-t",
          attempt_id: "att-aaaaaaaaaaaaaaaa",
          run_id: "run-r",
          output_refs: [{ kind: "artifact", ref: "art-1" }],
        })
      }
      if (String(url).includes("/attempts") && !String(url).includes("/att-")) {
        return json({ attempt: { attempt_id: "att-aaaaaaaaaaaaaaaa", status: "queued" } })
      }
      return json({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const created = await createAttempt("lab", "prog-p", "task-t", { start: true })
    expect(created.attempt_id).toBe("att-aaaaaaaaaaaaaaaa")
    expect(String(fetchMock.mock.calls[0][0])).toContain("/tasks/task-t/attempts")

    const started = await startAttempt("lab", "prog-p", "task-t", "att-aaaaaaaaaaaaaaaa", {
      grant_id: "xga-testgrant00000001",
    })
    expect(started.status).toBe("running")
    expect(String(fetchMock.mock.calls[1][0])).toContain("/attempts/att-aaaaaaaaaaaaaaaa/start")
    const startCall = fetchMock.mock.calls[1] as unknown as [string, RequestInit]
    expect(JSON.parse(String(startCall[1]?.body || "{}")).grant_id).toBe("xga-testgrant00000001")

    const events = await listAttemptEvents("lab", "prog-p", "task-t", "att-aaaaaaaaaaaaaaaa")
    expect(events.exhausted).toBe(true)
    const outputs = await getAttemptOutputs("lab", "prog-p", "task-t", "att-aaaaaaaaaaaaaaaa")
    expect(outputs.output_refs).toEqual([{ kind: "artifact", ref: "art-1" }])
  })
})

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}
