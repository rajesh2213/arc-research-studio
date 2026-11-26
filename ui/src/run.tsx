import { useEffect, useRef, useState } from "react"
import {
  applyIntervention,
  approveRun,
  cancelRun,
  followRunEvents,
  pauseRun,
  resumeRun,
  runArtifact,
  listStoredArtifacts,
  runArtifacts,
  runQuestion,
  runStatus,
  type ApiFailure,
} from "./api"
import { deliveryBadge, summarizeLiveOps } from "./liveOps"
import type { ApprovalDecision, RunEvent, RunStatus } from "./types"
import { Alert, badgeClass, runLabel } from "./views"

const TERMINAL = new Set(["completed", "limited", "failed", "rejected"])

export function RunView({ name, runId }: { name: string; runId: string }) {
  const [status, setStatus] = useState<RunStatus | null>(null)
  const [question, setQuestion] = useState<string | null>(null)
  const [events, setEvents] = useState<RunEvent[]>([])
  const [artifacts, setArtifacts] = useState<Record<string, unknown> | null>(null)
  const [stored, setStored] = useState<{ artifact_id: string; kind: string; media_type: string }[]>([])
  const [error, setError] = useState<ApiFailure | null>(null)
  const [streamNote, setStreamNote] = useState("")
  const [connection, setConnection] = useState("Connecting to stored events…")
  const [pending, setPending] = useState("")
  const ticket = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    setStatus(null)
    setQuestion(null)
    setEvents([])
    setArtifacts(null)
    setStored([])
    setError(null)
    setStreamNote("")
    const cursor = { id: null as string | null }
    const refresh = () => {
      const mine = ++ticket.current
      runStatus(name, runId, controller.signal).then((next) => {
        if (!controller.signal.aborted && mine === ticket.current) setStatus(next)
      }).catch((reason: unknown) => {
        if (!controller.signal.aborted && mine === ticket.current) setError(asFailure(reason))
      })
      runQuestion(name, runId, controller.signal).then((value) => {
        if (!controller.signal.aborted) setQuestion(value)
      }).catch(() => undefined)
      runArtifacts(name, runId, controller.signal).then((value) => {
        if (!controller.signal.aborted) setArtifacts(value)
      }).catch(() => undefined)
      listStoredArtifacts(name, runId, controller.signal).then((value) => {
        if (!controller.signal.aborted) setStored(value)
      }).catch(() => undefined)
    }
    refresh()
    void followRunEvents({
      project: name,
      runId,
      signal: controller.signal,
      cursor: () => cursor.id,
      onEvent: (event) => {
        cursor.id = event.event_id
        setEvents((current) => [...current, event].sort((left, right) => left.sequence - right.sequence))
        refresh()
      },
      onCaughtUp: () => {
        setConnection("Event history is caught up")
        refresh()
      },
      onReplayUnavailable: (failure) => {
        setStreamNote(failure.message || "The stored event history cannot continue from the last event.")
        setConnection("Event history cannot be replayed from the last event")
        refresh()
      },
      onConnection: (state) => {
        if (state === "connected") setConnection("Receiving stored events")
        if (state === "reconnecting") setConnection("Reconnecting to stored events")
        if (state === "closed") setConnection((current) => current.startsWith("Event history") ? current : "Event stream closed")
      },
    })
    return () => controller.abort()
  }, [name, runId])

  async function act(label: string, work: () => Promise<RunStatus>) {
    const mine = ++ticket.current
    setPending(label)
    setError(null)
    try {
      const next = await work()
      if (mine === ticket.current) setStatus(next)
    } catch (reason) {
      if (mine === ticket.current) setError(asFailure(reason))
    } finally {
      if (mine === ticket.current) setPending("")
    }
  }

  const budget = [...events].reverse().find((event) => event.budget && (event.budget.resource || event.budget.amount !== undefined || event.budget.limit !== undefined || event.budget.remaining !== undefined))
    ?? [...events].reverse().find((event) => event.budget)
  const approvals = pendingApprovals(events)
  const links = artifacts ? artifactLinks(artifacts) : []
  const provenance = artifacts ? provenanceRows(artifacts) : []

  return (
    <section>
      <div className="bar">
        <h1>Run</h1>
        <a className="button" href={`#/p/${name}/lab/run/${runId}`}>Open laboratory</a>
        <a className="button" href={`#/p/${name}/run/${runId}/report`}>Research report</a>
        <a className="button quiet" href={`#/p/${name}`}>{name}</a>
      </div>
      <p className="muted" role="status">{connection}</p>
      {streamNote ? <p className="alert" role="alert">{streamNote}</p> : null}
      {error ? <Alert failure={error} /> : null}
      {status === null && error === null ? <p>Loading run…</p> : null}
      {status ? (
        <div className="panel">
          <p>Question {question ? <strong>{question}</strong> : <span className="muted">not stored yet</span>}</p>
          <p>Identifier <code>{status.run_id}</code></p>
          <p>State <span className={`badge ${badgeClass(status)}`}>{runLabel(status)}</span></p>
          <p>Lifecycle {status.lifecycle ?? "not recorded yet"}</p>
          <p>Stage {status.stage ?? "—"}</p>
          <p>Stop {status.stop_reason ?? "—"}</p>
          {status.state === "cancelled" ? <p>This run was cancelled. Its lifecycle is limited, which is the runtime's terminal record for cancellation.</p> : null}
          {status.lifecycle && TERMINAL.has(status.lifecycle) && status.state !== "cancelled" ? <p className="muted">This run has reached a terminal lifecycle.</p> : null}
          {(status.lifecycle === "paused" || status.lifecycle === "interrupted") && !status.recoverable ? (
            <p>This run cannot be resumed. {status.recovery_error ?? "No resumable checkpoint is stored."}</p>
          ) : null}
        </div>
      ) : null}
      <div className="panel">
        <h2>Budget</h2>
        {budget?.budget ? <p>{budgetLine(budget.budget)}</p> : <p className="muted">No budget figures have been recorded.</p>}
      </div>
      <LiveOpsDetail events={events} />
      <div className="panel">
        <h2>Timeline</h2>
        {events.length === 0 ? <p className="muted">No stored events yet.</p> : null}
        <ol className="timeline">
          {events.map((event) => (
            <li key={event.event_id}>
              <span className={`badge ${deliveryBadge(event.delivery)}`}>{deliveryBadge(event.delivery)}</span>
              {" "}
              <strong>{event.event_type}</strong>
              {event.status ? ` · ${event.status}` : ""}
              {event.stage ? ` · ${event.stage}` : ""}
              {event.operation ? ` · ${event.operation}` : ""}
              {event.stop_code ? ` · ${event.stop_code}` : ""}
              {event.ops?.query ? ` · ${event.ops.query}` : ""}
              <div className="muted">sequence {event.sequence}</div>
            </li>
          ))}
        </ol>
      </div>
      {status ? (
        <div className="actions">
          {canCancel(status) ? (
            <button type="button" className="quiet" disabled={pending !== ""} onClick={() => {
              if (!window.confirm("Pause at the next safe boundary? The worker stops cooperatively; use Branch to continue from preserved lineage.")) return
              void act("pause", () => pauseRun(name, runId))
            }}>{pending === "pause" ? "Pausing…" : "Pause"}</button>
          ) : null}
          {canCancel(status) ? (
            <button type="button" disabled={pending !== ""} onClick={() => {
              if (!window.confirm("Cancel this research run?")) return
              void act("cancel", () => cancelRun(name, runId))
            }}>{pending === "cancel" ? "Cancelling…" : "Cancel run"}</button>
          ) : null}
          {status.recoverable && status.checkpoint_id ? (
            <button type="button" disabled={pending !== ""} onClick={() => void act("resume", () => resumeRun(name, runId))}>
              {pending === "resume" ? "Resuming…" : "Resume"}
            </button>
          ) : null}
          {status ? (
            <button
              type="button"
              className="quiet"
              disabled={pending !== ""}
              onClick={() => {
                const hypothesis = window.prompt("Revised hypothesis for a new branch (prior evidence is kept):")
                if (!hypothesis || !hypothesis.trim()) return
                void act("branch", async () => {
                  await applyIntervention(name, {
                    intent: "revise_hypothesis",
                    run_id: runId,
                    note: hypothesis.trim(),
                    payload: { hypothesis: hypothesis.trim() },
                    pause_first: true,
                  })
                  return runStatus(name, runId)
                })
              }}
            >
              {pending === "branch" ? "Branching…" : "Branch"}
            </button>
          ) : null}
        </div>
      ) : null}
      {approvals.length > 0 ? (
        <div className="panel">
          <h2>Approvals</h2>
          <p className="muted">Policy A records this as an unauthenticated local-operator decision. It does not prove identity, raise the experiment budget, or enable a refused execution class.</p>
          {approvals.map((item) => (
            <form key={item.action_id} className="actions" onSubmit={(event) => {
              event.preventDefault()
              const decision = (event.currentTarget.elements.namedItem("decision") as HTMLInputElement | null)?.value
              if (decision !== "approved" && decision !== "rejected") return
              const body: ApprovalDecision = {
                action_id: item.action_id,
                action_type: item.action_type,
                decision,
                decision_id: decisionId(),
              }
              void act("approval", () => approveRun(name, runId, body))
            }}>
              <p>Requested <code>{item.action_type}</code> for <code>{item.action_id}</code></p>
              {item.action_type === "experiment_execution" ? <p>Approving this request does not execute the experiment. That class stays refused.</p> : null}
              <label><input type="radio" name="decision" value="approved" defaultChecked /> Approve</label>
              <label><input type="radio" name="decision" value="rejected" /> Deny</label>
              <button type="submit" disabled={pending !== ""}>{pending === "approval" ? "Recording…" : "Record decision"}</button>
            </form>
          ))}
        </div>
      ) : null}
      <div className="panel">
        <h2>Artifacts</h2>
        {links.length === 0 && stored.length === 0 ? <p className="muted">No stored artifacts.</p> : null}
        {stored.length > 0 ? (
          <ul>
            {stored.map((item) => (
              <li key={item.artifact_id}>
                <a href={`#/p/${name}/run/${runId}/stored/${item.artifact_id}`}>{item.kind} {item.artifact_id}</a>
                <span className="muted"> · {item.media_type}</span>
              </li>
            ))}
          </ul>
        ) : null}
        <ul>
          {links.map((item) => (
            <li key={`${item.type}-${item.id}`}>
              <a href={`#/p/${name}/run/${runId}/artifact/${item.type}/${item.id}`}>{item.type} {item.id}</a>
              {item.detail ? <span className="muted"> · {item.detail}</span> : null}
            </li>
          ))}
        </ul>
        {provenance.length > 0 ? (
          <ul>
            {provenance.map((item) => (
              <li key={item.link_id} className="muted">{item.relation} {item.artifact_type} {item.artifact_id}{item.fingerprint ? ` · ${item.fingerprint}` : ""}</li>
            ))}
          </ul>
        ) : null}
      </div>
    </section>
  )
}

export function ArtifactView({ name, runId, artifactType, artifactId }: { name: string; runId: string; artifactType: string; artifactId: string }) {
  const [record, setRecord] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setRecord(null)
    setError(null)
    runArtifact(name, runId, artifactType, artifactId, controller.signal).then((value) => {
      if (!controller.signal.aborted) setRecord(value)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(asFailure(reason))
    })
    return () => controller.abort()
  }, [name, runId, artifactType, artifactId])

  return (
    <section>
      <div className="bar">
        <h1>Artifact</h1>
        <a className="button quiet" href={`#/p/${name}/run/${runId}`}>Back to run</a>
      </div>
      <p><code>{artifactType}</code> <code>{artifactId}</code></p>
      {error?.code === "unknown_artifact" ? <p className="alert" role="alert">This artifact is not stored.</p> : null}
      {error && error.code !== "unknown_artifact" ? <Alert failure={error} /> : null}
      {record === null && error === null ? <p>Loading artifact…</p> : null}
      {record ? (
        <dl className="panel">
          {Object.entries(record).filter(([key, value]) => key !== "payload" && (typeof value === "string" || typeof value === "number" || typeof value === "boolean")).map(([key, value]) => (
            <div key={key}>
              <dt>{key}</dt>
              <dd><code>{String(value)}</code></dd>
            </div>
          ))}
          {record.payload && artifactType === "checkpoint" ? <p className="muted">The checkpoint payload is stored with this artifact.</p> : null}
          {record.payload && artifactType !== "checkpoint" ? <p className="muted">A nested payload is stored with this artifact.</p> : null}
        </dl>
      ) : null}
    </section>
  )
}

function LiveOpsDetail({ events }: { events: RunEvent[] }) {
  const summary = summarizeLiveOps(events)
  return (
    <div className="panel">
      <h2>Live operations</h2>
      {events.length === 0 ? <p className="muted">Ops appear as the run records search, sources, evidence, and tokens.</p> : null}
      {summary.subquestion ? <p>Current subquestion <strong>{summary.subquestion}</strong></p> : null}
      {summary.queries.length > 0 ? (
        <p>Queries <span className="muted">{summary.queries.join(" · ")}</span></p>
      ) : null}
      {summary.sources.length > 0 ? (
        <p>Sources <span className="muted">{summary.sources.join(" · ")}</span></p>
      ) : null}
      {summary.blockers.length > 0 ? (
        <p>Blockers <span className="muted">{summary.blockers.join(" · ")}</span></p>
      ) : null}
      <p className="muted">
        Cumulative tokens — in {summary.inputTokens} / out {summary.outputTokens} / total {summary.totalTokens}
        {summary.spendUsd ? ` · estimate $${summary.spendUsd}` : ""}
        {summary.totalTokens === 0 ? " (Usage not reported yet)" : ""}
      </p>
      {summary.tokensByStage.length > 0 ? (
        <ul>
          {summary.tokensByStage.map((row) => (
            <li key={row.stage}>
              <code>{row.stage}</code>: in {row.inputTokens} / out {row.outputTokens} / total {row.totalTokens}
            </li>
          ))}
        </ul>
      ) : null}
      {summary.experimentNote ? <p className="muted">{summary.experimentNote}</p> : (
        <p className="muted">Static artifacts never imply a live experiment is running.</p>
      )}
    </div>
  )
}

function budgetLine(budget: NonNullable<RunEvent["budget"]>): string {
  const parts: string[] = []
  if (budget.resource) parts.push(String(budget.resource))
  if (budget.amount !== undefined) parts.push(String(budget.amount))
  if (budget.limit !== undefined) parts.push(`of ${budget.limit}`)
  if (budget.remaining !== undefined) parts.push(`${budget.remaining} remaining`)
  if (budget.reservation_id) parts.push(budget.reservation_id)
  return parts.join(" ") || "A budget event was recorded."
}

function canCancel(status: RunStatus): boolean {
  if (status.state === "cancellation_requested" || status.state === "cancelled") return false
  return status.lifecycle === "running" || status.lifecycle === "paused" || status.lifecycle === "interrupted"
}

function pendingApprovals(events: RunEvent[]): { action_id: string; action_type: string }[] {
  const latest = new Map<string, RunEvent>()
  for (const event of events) {
    if (event.event_type === "approval" && event.action_id) latest.set(event.action_id, event)
  }
  return [...latest.values()]
    .filter((event) => event.status === "requested" && event.action_id && event.action_type)
    .map((event) => ({ action_id: event.action_id as string, action_type: event.action_type as string }))
}

function decisionId(): string {
  const bytes = new Uint8Array(4)
  crypto.getRandomValues(bytes)
  return `decision-${[...bytes].map((item) => item.toString(16).padStart(2, "0")).join("")}`
}

function artifactLinks(index: Record<string, unknown>): { type: string; id: string; detail: string }[] {
  const links: { type: string; id: string; detail: string }[] = []
  for (const item of records(index.hypotheses)) {
    if (typeof item.hypothesis_id === "string") links.push({ type: "hypothesis", id: item.hypothesis_id, detail: text(item.kind) })
  }
  for (const item of records(index.specifications)) {
    if (typeof item.specification_id === "string") links.push({ type: "specification", id: item.specification_id, detail: text(item.lifecycle) })
  }
  for (const item of records(index.computations)) {
    if (typeof item.result_id === "string") links.push({ type: "computation", id: item.result_id, detail: text(item.status) })
  }
  for (const item of records(index.evaluations)) {
    if (typeof item.result_id === "string") links.push({ type: "evaluation", id: item.result_id, detail: text(item.status) })
  }
  if (Array.isArray(index.checkpoints)) {
    for (const id of index.checkpoints) {
      if (typeof id === "string") links.push({ type: "checkpoint", id, detail: "" })
    }
  }
  return links
}

function provenanceRows(index: Record<string, unknown>): { link_id: string; relation: string; artifact_type: string; artifact_id: string; fingerprint: string }[] {
  return records(index.provenance).flatMap((item) => {
    if (typeof item.link_id !== "string" || typeof item.artifact_id !== "string") return []
    return [{
      link_id: item.link_id,
      relation: text(item.relation),
      artifact_type: text(item.artifact_type),
      artifact_id: item.artifact_id,
      fingerprint: text(item.fingerprint),
    }]
  })
}

function records(value: unknown): Record<string, unknown>[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is Record<string, unknown> => !!item && typeof item === "object")
}

function text(value: unknown): string {
  return typeof value === "string" ? value : ""
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason && "message" in reason) return reason as ApiFailure
  return { status: 0, code: "unavailable", message: "The local ARC process is not responding.", fields: [] }
}
