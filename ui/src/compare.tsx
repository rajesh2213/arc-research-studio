import { useEffect, useState } from "react"
import { projectHistory, researchReport, type ApiFailure } from "./api"
import type { HistoryRun } from "./types"
import { Alert, badgeClass, runLabel } from "./views"

type CompareSide = {
  run: HistoryRun
  report: Record<string, unknown> | null
  honesty: string[]
}

export function CompareView({ name }: { name: string }) {
  const [runs, setRuns] = useState<HistoryRun[] | null>(null)
  const [leftId, setLeftId] = useState("")
  const [rightId, setRightId] = useState("")
  const [left, setLeft] = useState<CompareSide | null>(null)
  const [right, setRight] = useState<CompareSide | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [pending, setPending] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    projectHistory(name, controller.signal)
      .then((items) => {
        setRuns(items)
        if (items[0]?.run_id) setLeftId(items[0].run_id)
        if (items[1]?.run_id) setRightId(items[1].run_id)
        else if (items[0]?.run_id) setRightId(items[0].run_id)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name])

  async function load() {
    if (!runs || !leftId || !rightId) return
    setPending(true)
    setError(null)
    try {
      const [leftSide, rightSide] = await Promise.all([
        loadSide(name, runs, leftId),
        loadSide(name, runs, rightId),
      ])
      setLeft(leftSide)
      setRight(rightSide)
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section data-testid="compare-view">
      <div className="bar">
        <h1>Compare runs</h1>
        <span className="actions">
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/experiments`}>Experiments</a>
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/chat`}>Chat</a>
        </span>
      </div>
      <p className="muted">Pick two runs to compare status, honesty, and report links. No new compare API — client-side join only.</p>
      {error ? <Alert failure={error} onRetry={() => void load()} /> : null}
      <div className="compare-pickers lab-surface">
        <label htmlFor="compare-left">Left run</label>
        <select id="compare-left" value={leftId} onChange={(event) => setLeftId(event.target.value)}>
          {(runs || []).map((run) => (
            <option key={`l-${run.run_id}`} value={run.run_id}>{run.run_id}</option>
          ))}
        </select>
        <label htmlFor="compare-right">Right run</label>
        <select id="compare-right" value={rightId} onChange={(event) => setRightId(event.target.value)}>
          {(runs || []).map((run) => (
            <option key={`r-${run.run_id}`} value={run.run_id}>{run.run_id}</option>
          ))}
        </select>
        <div className="actions">
          <button type="button" disabled={pending || !leftId || !rightId} onClick={() => void load()}>
            {pending ? "Loading…" : "Compare"}
          </button>
        </div>
      </div>
      {left && right ? (
        <div className="compare-grid" data-testid="compare-grid">
          <CompareColumn name={name} side={left} />
          <CompareColumn name={name} side={right} />
        </div>
      ) : null}
    </section>
  )
}

function CompareColumn({ name, side }: { name: string; side: CompareSide }) {
  const report = side.report || {}
  return (
    <article className="lab-surface">
      <h2><code>{side.run.run_id}</code></h2>
      <p><span className={`badge ${badgeClass(side.run)}`}>{runLabel(side.run)}</span></p>
      <p>{side.run.question || "—"}</p>
      <p className="muted">Stage {side.run.stage || "—"} · {side.run.stop_reason || "—"}</p>
      <p>
        <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(side.run.run_id)}/report`}>Report</a>
        {" · "}
        <a href={`#/p/${encodeURIComponent(name)}/lab/run/${encodeURIComponent(side.run.run_id)}`}>Lab</a>
      </p>
      <h3>Honesty</h3>
      <ul>
        {side.honesty.map((line) => <li key={line}>{line}</li>)}
      </ul>
      <p className="muted">
        Disposition {String(report.disposition || "—")} · support {String(report.support_status || "—")}
      </p>
    </article>
  )
}

async function loadSide(name: string, runs: HistoryRun[], runId: string): Promise<CompareSide> {
  const run = runs.find((item) => item.run_id === runId)
  if (!run) throw { status: 404, code: "unknown_run", message: "run not found", fields: [] } satisfies ApiFailure
  let report: Record<string, unknown> | null = null
  try {
    report = await researchReport(name, runId)
  } catch {
    report = null
  }
  const honesty = extractHonesty(report)
  return { run, report, honesty }
}

function extractHonesty(report: Record<string, unknown> | null): string[] {
  if (!report) return ["Report unavailable for honesty panel."]
  const scientific = report.scientific_honesty
  if (Array.isArray(scientific)) {
    return scientific.filter((item): item is string => typeof item === "string")
  }
  if (scientific && typeof scientific === "object") {
    const notes = (scientific as { notes?: unknown }).notes
    if (Array.isArray(notes)) {
      return notes.filter((item): item is string => typeof item === "string")
    }
    const summary = (scientific as { summary?: unknown }).summary
    if (typeof summary === "string" && summary.trim()) return [summary]
  }
  const honesty = report.honesty
  if (Array.isArray(honesty)) {
    return honesty.filter((item): item is string => typeof item === "string")
  }
  return ["No honesty panel fields found on this report."]
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}
