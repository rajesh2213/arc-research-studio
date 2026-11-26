import { useEffect, useState } from "react"
import {
  advanceLabSession,
  applyIntervention,
  approveExecution,
  cancelRun,
  fetchLabDemo,
  fetchLabSessionLive,
  killLabSessionJob,
  labResim,
  listStoredArtifacts,
  pauseRun,
  proposeLabPlan,
  researchReport,
  resumeRun,
  storedArtifact,
  type ApiFailure,
} from "./api"
import { ExecutionGrantForm } from "./executionGrantForm"
import { deliveryBadge, summarizeLiveOps } from "./liveOps"
import { LabPanelRenderer } from "./lab/renderers"
import { panelFromLiveFrame, panelFromStoredArtifact, type LabPanelDraft } from "./lab/viewportResolve"
import { SteeringToolbar } from "./steeringToolbar"
import type { RunEvent } from "./types"
import { MoleculeView, TrajectoryView } from "./visualize"
import { LabEntryChip, useLabRunEvents } from "./labBridge"
import { asFailure } from "./views"

type LabPanel = {
  panel_id: string
  title: string
  renderer_id: string
  visualization_mode: string
  mode_badge?: { mode: string; label: string; honesty: string }
  artifact_ref?: Record<string, unknown> | null
  document?: Record<string, unknown> | null
  payload?: Record<string, unknown> | null
  progress?: Record<string, unknown> | null
  resim?: Record<string, unknown> | null
  honesty?: string[]
  triggers_llm?: boolean
}

type LabDemo = {
  ok?: boolean
  viewport?: { panels?: LabPanel[]; active_panel_id?: string | null; triggers_llm?: boolean }
  catalog?: { mode_badges_mandatory?: boolean; efficiency?: { viz_triggers_llm?: boolean } }
  panels_include?: Record<string, boolean>
  triggers_llm?: boolean
}

type LiveFrame = {
  step_id?: string
  domain?: string
  view_kind?: string
  honesty_badge?: string
  progress_pct?: number
  payload?: Record<string, unknown>
  event?: string
  partial?: boolean
  job_id?: string
}

type SessionLive = {
  session_id?: string
  status?: string
  cursor?: number
  steps?: {
    step_id?: string
    domain?: string
    title?: string
    kind?: string
    runtime_status?: string
    honesty_badge?: string
    job_id?: string
  }[]
  live_frames?: LiveFrame[]
  honesty?: string[]
  budget_remaining?: number
  discovery_claim?: boolean
  async_jobs?: string[]
  jobs?: {
    job_id?: string
    status?: { status?: string; progress_pct?: number; message?: string }
    step_id?: string
  }[]
  session_report?: {
    steps?: { step_id?: string; honesty_badge?: string; runtime_status?: string; l3_gated?: boolean }[]
    honesty?: string[]
    discovery_claim?: boolean
  }
}

type ProposalSummary = {
  proposal_id?: string
  plan_id?: string
  hypothesis?: string
  domains?: string[]
  step_count?: number
  steps?: {
    step_id?: string
    kind?: string
    domain?: string
    title?: string
    source?: string
    risk_tier?: string
    code_ref?: string
  }[]
  code_summaries?: {
    artifact_id?: string
    language?: string
    entrypoint?: string
    files_fingerprint?: string
    files?: string[]
    line_count?: number
    preview?: string
  }[]
  honesty?: string[]
  executed?: boolean
}

export function LabShell({ name, runId, conversationId }: { name: string; runId?: string; conversationId?: string }) {
  const { events, traceNote } = useLabRunEvents({ project: name, runId: runId ?? null })
  const [demo, setDemo] = useState<LabDemo | null>(null)
  const [showDemo, setShowDemo] = useState(false)
  const [demoLoading, setDemoLoading] = useState(false)
  const [sessionLive, setSessionLive] = useState<SessionLive | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [active, setActive] = useState<string | null>(null)
  const [notice, setNotice] = useState("")
  const [pending, setPending] = useState(false)
  const [proposal, setProposal] = useState<ProposalSummary | null>(null)
  const [inventPrompt, setInventPrompt] = useState("Invent a software kinematics check across physics")
  const [stageTab, setStageTab] = useState<"overview" | "pipeline" | "trace" | "results">("overview")
  const [report, setReport] = useState<Record<string, unknown> | null>(null)
  const [stored, setStored] = useState<{ artifact_id: string; kind: string; media_type: string }[]>([])
  const [resolvedPanel, setResolvedPanel] = useState<LabPanelDraft | null>(null)
  const [artifactLoading, setArtifactLoading] = useState(false)
  const [artifactNotice, setArtifactNotice] = useState("")

  useEffect(() => {
    setShowDemo(false)
    setDemo(null)
    setActive(null)
    setDemoLoading(false)
  }, [name])

  useEffect(() => {
    // Bound runs never mix optional fixture demos into the adaptive viewport.
    if (runId && showDemo) {
      setShowDemo(false)
    }
  }, [runId, showDemo])

  useEffect(() => {
    if (!showDemo || runId) {
      setDemo(null)
      setActive(null)
      setDemoLoading(false)
      return
    }
    const controller = new AbortController()
    setError(null)
    setDemo(null)
    setDemoLoading(true)
    fetchLabDemo(name, controller.signal).then((body) => {
      if (controller.signal.aborted) return
      const value = body as LabDemo
      setDemo(value)
      setActive(value.viewport?.active_panel_id || value.viewport?.panels?.[0]?.panel_id || null)
      setDemoLoading(false)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) {
        setError(asFailure(reason))
        setDemoLoading(false)
      }
    })
    return () => controller.abort()
  }, [name, showDemo, runId])

  useEffect(() => {
    if (!runId) {
      setSessionLive(null)
      setReport(null)
      setStored([])
      setResolvedPanel(null)
      return
    }
    const controller = new AbortController()
    fetchLabSessionLive(name, runId, controller.signal).then((body) => {
      if (!controller.signal.aborted) setSessionLive(body as SessionLive)
    }).catch(() => {
      if (!controller.signal.aborted) setSessionLive(null)
    })
    researchReport(name, runId, controller.signal).then((body) => {
      if (!controller.signal.aborted) setReport(body)
    }).catch(() => {
      if (!controller.signal.aborted) setReport(null)
    })
    listStoredArtifacts(name, runId, controller.signal).then((body) => {
      if (!controller.signal.aborted) setStored(body)
    }).catch(() => {
      if (!controller.signal.aborted) setStored([])
    })
    return () => controller.abort()
  }, [name, runId])

  const asyncJobRunning = Boolean(
    runId && (sessionLive?.steps || []).some((step) => step.runtime_status === "running_async"),
  )

  useEffect(() => {
    if (!runId || !asyncJobRunning) return
    let cancelled = false
    const tick = window.setInterval(() => {
      fetchLabSessionLive(name, runId).then((body) => {
        if (!cancelled) setSessionLive(body as SessionLive)
      }).catch(() => undefined)
    }, 2000)
    return () => {
      cancelled = true
      window.clearInterval(tick)
    }
  }, [name, runId, asyncJobRunning])

  const panels = demo?.viewport?.panels || []
  const panel = panels.find((item) => item.panel_id === active) || panels[0] || null

  async function refreshLive() {
    if (!runId) return
    const live = await fetchLabSessionLive(name, runId)
    setSessionLive(live as SessionLive)
  }

  async function onAdvance(approve = false) {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      await advanceLabSession(name, runId, { approve_step: approve, max_steps: 1 })
      await refreshLive()
      setNotice(approve ? "Step approved and advanced." : "Session advanced one step.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onPause() {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      await advanceLabSession(name, runId, { pause: true })
      await refreshLive()
      setNotice("Session paused.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onSkip() {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      const current = (sessionLive?.steps || []).find((step) =>
        step.runtime_status === "queued"
        || step.runtime_status === "paused"
        || step.runtime_status === "approved"
        || step.runtime_status === "running_async"
      )
      await advanceLabSession(name, runId, {
        skip_step: true,
        step_id: current?.step_id,
        max_steps: 1,
      })
      await refreshLive()
      setNotice("Step skipped; sandbox job cancelled if one was running.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onKillJob() {
    if (!runId) return
    const jobId =
      (sessionLive?.steps || []).find((step) => step.runtime_status === "running_async")?.job_id
      || sessionLive?.async_jobs?.[0]
      || sessionLive?.jobs?.[0]?.job_id
    if (!jobId) {
      setNotice("No running sandbox job to kill.")
      return
    }
    setPending(true)
    setNotice("")
    try {
      await killLabSessionJob(name, runId, jobId, { reason: "operator_kill" })
      await refreshLive()
      setNotice(`Killed sandbox job ${jobId}.`)
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onDrainJobs() {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      await advanceLabSession(name, runId, { drain_jobs: true, reconcile_only: true })
      await advanceLabSession(name, runId, { max_steps: 1 })
      await refreshLive()
      setNotice("Drained fake sandbox jobs and advanced.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onPropose() {
    if (!runId) {
      setNotice("Select a run before inventing a LabPlan proposal.")
      return
    }
    setPending(true)
    setNotice("")
    try {
      const body = await proposeLabPlan(name, runId, {
        prompt: inventPrompt,
        domains: ["physics", "computer_science"],
      })
      const summary = (body.summary || body.proposal) as ProposalSummary
      setProposal(summary)
      setNotice("Invent proposal ready. Generate ≠ run — invented code is not executed.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onApproveInventExecution() {
    if (!runId || !proposal?.proposal_id) {
      setNotice("Propose an invent LabPlan before Approve execution.")
      return
    }
    setPending(true)
    setNotice("")
    try {
      await approveExecution(name, runId, {
        approved_by: "operator.local",
        domains: ["physics", "computer_science"],
        experiment_budget: 4,
        start_session: true,
        step_approval: true,
        proposal_id: String(proposal.proposal_id),
        allow_invented_code: true,
        invent_and_run_enabled: true,
        preferred_sandbox_worker: "fake",
        allow_adaptive_revise: true,
        allow_l3: true,
        max_wall_s: 60,
        max_cpus: 1,
        max_memory_mb: 512,
        max_egress: "none",
        max_spend_usd: 1,
      })
      await refreshLive()
      setNotice(
        "Invent grant + session started. Approve each invented step to enqueue a sandbox job (fake/Docker). No host exec.",
      )
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onReviseTail() {
    if (!runId) return
    if (!window.confirm("Revise remaining invent steps? This invents a gated replacement; it does not execute code.")) {
      return
    }
    setPending(true)
    setNotice("")
    try {
      await advanceLabSession(name, runId, {
        tweak_intent: "revise_tail",
        tweak_payload: { prompt: inventPrompt },
        max_steps: 0,
      })
      await refreshLive()
      setNotice("revise_tail invented a gated replacement for remaining steps (same policy gates).")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onPauseRun() {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      await pauseRun(name, runId)
      setNotice("Research run paused at the next safe boundary.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onResumeRun() {
    if (!runId) return
    setPending(true)
    setNotice("")
    try {
      await resumeRun(name, runId)
      setNotice("Research run resumed.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onCancelRun() {
    if (!runId) return
    if (!window.confirm("Cancel this research run?")) return
    setPending(true)
    setNotice("")
    try {
      await cancelRun(name, runId)
      setNotice("Research run cancellation requested.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onInterveneHypothesis() {
    if (!runId) return
    const hypothesis = window.prompt("Try a different hypothesis (prior evidence kept):")
    if (!hypothesis || !hypothesis.trim()) return
    setPending(true)
    setNotice("")
    try {
      await applyIntervention(name, {
        intent: "revise_hypothesis",
        run_id: runId,
        note: hypothesis.trim(),
        payload: { hypothesis: hypothesis.trim() },
        pause_first: true,
      })
      setNotice("Hypothesis revision recorded on the lineage graph.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function onOpenStoredArtifact(artifactId: string, kind: string) {
    if (!runId) return
    setArtifactLoading(true)
    setArtifactNotice("")
    setResolvedPanel(null)
    try {
      const body = await storedArtifact(name, runId, artifactId)
      const panel = panelFromStoredArtifact({
        project: name,
        runId,
        artifactId,
        kind,
        storedBody: body,
      })
      setResolvedPanel(panel)
      setStageTab("overview")
      if (panel.unsupported) {
        setArtifactNotice("Artifact loaded — no registered renderer for this body.")
      } else {
        setArtifactNotice(`Viewport bound to ${panel.renderer_id}.`)
      }
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setArtifactLoading(false)
    }
  }

  function onPinLiveFrame(frame: LiveFrame, index: number) {
    setResolvedPanel(panelFromLiveFrame(frame as Record<string, unknown>, index))
    setArtifactNotice(`Live frame · ${frame.view_kind || "unknown"}`)
    setStageTab("overview")
  }

  async function onResim() {
    setPending(true)
    setNotice("")
    try {
      const result = await labResim(name, { acceleration: 3.5, run_id: runId })
      const nextPanel = (result as { panel?: LabPanel }).panel
      if (nextPanel && demo?.viewport) {
        setDemo({
          ...demo,
          viewport: {
            ...demo.viewport,
            panels: [...panels.filter((item) => item.panel_id !== nextPanel.panel_id), nextPanel],
            active_panel_id: nextPanel.panel_id,
          },
        })
        setActive(nextPanel.panel_id)
      }
      if (runId) {
        await applyIntervention(name, {
          intent: "change_parameter",
          run_id: runId,
          note: "Lab shell resim control",
          payload: { parameter: "acceleration", value: 3.5, source: "lab_shell" },
        }).catch(() => null)
      }
      setNotice("Resim completed without LLM calls. Simulation ≠ physical experiment.")
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="lab-shell" data-testid="lab-shell">
      <div className="bar">
        <h1>Interactive laboratory</h1>
        <LabEntryChip project={name} mode="to-chat" conversationId={conversationId} />
      </div>
      <p className="muted">
        One shell for physics, molecules, ML curves, and CS views. Mode badges are mandatory.
        Viz updates do not call the LLM. When a run has an ExperimentSession, the cockpit
        streams LiveFrames with stop and step controls.
      </p>
      {error ? <p className="alert" role="alert">{error.message}</p> : null}
      {notice ? <p className="lab-surface muted">{notice}</p> : null}

      <div className="lab-layout">
        <aside className="lab-rail lab-rail-left" data-testid="lab-rail-left">
          <h2>Runs</h2>
          {runId ? (
            <p>
              Bound run{" "}
              <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}`}>
                <code>{runId}</code>
              </a>
            </p>
          ) : (
            <p className="muted">No run bound. Open a run from chat or history to steer a session.</p>
          )}
          <h2>Pipeline</h2>
          {(sessionLive?.steps || []).length > 0 ? (
            <ol className="lab-pipeline-list">
              {(sessionLive?.steps || []).map((step) => (
                <li key={step.step_id || step.title}>
                  <code>{step.step_id}</code>
                  <span className="muted"> · {step.runtime_status || "—"}</span>
                  <div>{step.title || step.kind}</div>
                </li>
              ))}
            </ol>
          ) : (
            <p className="muted">{runId ? "No session steps yet." : "Pipeline appears after an invent grant starts a session."}</p>
          )}
          <h2>Artifacts</h2>
          {runId ? (
            <>
              <ul className="event-snip">
                <li>
                  <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}/report`}>Report</a>
                </li>
                <li>
                  <LabEntryChip project={name} mode="to-chat" conversationId={conversationId} className="" />
                </li>
              </ul>
              {(stored || []).length === 0 ? (
                <p className="muted">No stored artifacts yet.</p>
              ) : (
                <ul className="event-snip">
                  {stored.slice(0, 8).map((item) => (
                    <li key={item.artifact_id}>
                      <button
                        type="button"
                        className="quiet"
                        disabled={artifactLoading}
                        onClick={() => onOpenStoredArtifact(item.artifact_id, item.kind)}
                      >
                        {item.kind}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <p className="muted">Bind a run to browse its report and stored artifacts.</p>
          )}
        </aside>

        <div className="lab-stage" data-testid="lab-stage">
          <div className="lab-stage-tabs" role="tablist" aria-label="Laboratory stage">
            {([
              ["overview", "Overview"],
              ["pipeline", "Pipeline"],
              ["trace", "Events"],
              ["results", "Results"],
            ] as const).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={stageTab === id}
                className="lab-tab"
                onClick={() => setStageTab(id)}
                data-testid={`lab-tab-${id}`}
              >
                {label}
              </button>
            ))}
          </div>

          {stageTab === "overview" ? (
            <>
              {artifactNotice ? <p className="muted" data-testid="lab-artifact-notice">{artifactNotice}</p> : null}
              {resolvedPanel ? (
                <div data-testid="lab-resolved-viewport">
                  <LabPanelRenderer panel={resolvedPanel} onResim={resolvedPanel.renderer_id.startsWith("physics.") ? onResim : undefined} pending={pending} />
                </div>
              ) : null}
              {runId && sessionLive ? (
                <LabCockpit
                  live={sessionLive}
                  pending={pending}
                  onPinLiveFrame={onPinLiveFrame}
                  onAdvance={() => onAdvance(false)}
                  onApprove={() => onAdvance(true)}
                  onPause={onPause}
                  onSkip={onSkip}
                  onKillJob={onKillJob}
                  onDrainJobs={onDrainJobs}
                  onReviseTail={onReviseTail}
                  onPauseRun={onPauseRun}
                  onResumeRun={onResumeRun}
                  onCancelRun={onCancelRun}
                  onIntervene={onInterveneHypothesis}
                />
              ) : null}
              {!runId && !showDemo ? (
                <div className="lab-empty" data-testid="lab-empty-state">
                  <p className="lab-empty-title">Laboratory is ready</p>
                  <p className="muted">
                    Start from research chat or open a run to stream live frames.
                    Demo trajectories stay off until you ask for them.
                  </p>
                  <div className="actions">
                    <LabEntryChip project={name} mode="to-chat" conversationId={conversationId} className="button" />
                    <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/experiments`}>
                      Browse experiments
                    </a>
                    <button
                      type="button"
                      className="quiet"
                      data-testid="lab-show-demo"
                      onClick={() => setShowDemo(true)}
                    >
                      Show demo panels
                    </button>
                  </div>
                </div>
              ) : null}
              {runId && !sessionLive && !showDemo ? (
                <div className="lab-empty" data-testid="lab-empty-run">
                  <p className="lab-empty-title">Waiting for session</p>
                  <p className="muted">
                    Bound run <code>{runId}</code> has no ExperimentSession yet.
                    Advance invent grants from chat or the copilot rail when ready.
                  </p>
                  <div className="actions">
                    <LabEntryChip project={name} mode="to-chat" conversationId={conversationId} className="button" />
                    <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/fleet`}>
                      Open fleet
                    </a>
                  </div>
                </div>
              ) : null}
              {showDemo && !runId ? (
                <>
                  <div className="lab-demo-bar">
                    <p className="muted">Optional renderer demos · not tied to a live session</p>
                    <button
                      type="button"
                      className="quiet"
                      data-testid="lab-hide-demo"
                      onClick={() => setShowDemo(false)}
                    >
                      Hide demo panels
                    </button>
                  </div>
                  {demoLoading && error === null ? <p className="muted">Loading lab demo…</p> : null}
                  {demo ? (
                    <div className="panel" data-testid="lab-demo-status">
                      <p>
                        Physics {demo.panels_include?.physics ? "ready" : "missing"} ·
                        Molecule {demo.panels_include?.molecule_3d ? "ready" : "missing"} ·
                        ML {demo.panels_include?.ml_curves ? "ready" : "missing"} ·
                        LLM triggers {String(demo.triggers_llm ?? demo.viewport?.triggers_llm ?? false)}
                      </p>
                      <p className="muted">Mode badges mandatory: {String(demo.catalog?.mode_badges_mandatory !== false)}</p>
                    </div>
                  ) : null}
                  <div className="lab-stage-tabs" aria-label="Demo panels">
                    {panels.map((item) => (
                      <button
                        key={item.panel_id}
                        type="button"
                        aria-pressed={item.panel_id === panel?.panel_id}
                        className="lab-tab"
                        onClick={() => setActive(item.panel_id)}
                      >
                        {item.title}
                      </button>
                    ))}
                  </div>
                  {panel ? <LabPanelRenderer panel={panel} onResim={onResim} pending={pending} /> : null}
                </>
              ) : null}
              {runId && sessionLive ? (
                <p className="muted lab-adaptive-note">
                  Viewport follows artifacts from this run — physics, molecules, curves, or CS
                  replay appear only when the session produces matching representations.
                </p>
              ) : null}
            </>
          ) : null}

          {stageTab === "pipeline" ? (
            <div className="panel" data-testid="lab-pipeline-tab">
              <h2>Pipeline</h2>
              {(sessionLive?.steps || []).length === 0 ? (
                <p className="muted">{runId ? "No session steps yet." : "Bind a run and start a session to see pipeline steps."}</p>
              ) : (
                <ol>
                  {(sessionLive?.steps || []).map((step) => (
                    <li key={step.step_id || step.title}>
                      <code>{step.step_id}</code> [{step.domain}] {step.title || step.kind} — {step.runtime_status}
                      {step.honesty_badge ? ` (${step.honesty_badge})` : ""}
                    </li>
                  ))}
                </ol>
              )}
            </div>
          ) : null}

          {stageTab === "trace" ? (
            <div className="panel" data-testid="lab-trace-tab">
              <h2>Live events</h2>
              {!runId ? <p className="muted">Bind a run to stream stored events.</p> : null}
              {runId ? <p className="muted">{traceNote || "Waiting for stored events…"}</p> : null}
              {runId ? <LabTraceOps events={events} /> : null}
              <ul className="timeline">
                {events.slice(-40).map((event) => (
                  <li key={event.event_id}>
                    <span className={`badge ${deliveryBadge(event.delivery)}`}>{deliveryBadge(event.delivery)}</span>
                    {" "}
                    <code>{event.event_type}</code> {event.stage || event.operation || ""}
                    {event.ops?.query ? ` · ${event.ops.query}` : ""}
                  </li>
                ))}
              </ul>
              {runId && events.length === 0 ? <p className="muted">No events yet.</p> : null}
            </div>
          ) : null}

          {stageTab === "results" ? (
            <div className="panel" data-testid="lab-results-tab">
              <h2>Results / honesty</h2>
              {!runId ? <p className="muted">Bind a run to inspect honesty and the research report.</p> : null}
              {runId ? (
                <>
                  <p>
                    <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}/report`}>Open full report</a>
                  </p>
                  <h3>Session honesty</h3>
                  <ul>
                    {(sessionLive?.session_report?.honesty || sessionLive?.honesty || ["No session honesty recorded yet."]).map((line) => (
                      <li key={line}>{line}</li>
                    ))}
                  </ul>
                  <p className="muted">
                    Discovery claim {String(sessionLive?.discovery_claim === true || sessionLive?.session_report?.discovery_claim === true)}
                  </p>
                  {report ? (
                    <>
                      <h3>Report snapshot</h3>
                      <p className="muted">
                        Disposition {String((report as { disposition?: string }).disposition || "—")}
                        {" · "}
                        support {String((report as { support_status?: string }).support_status || "—")}
                      </p>
                    </>
                  ) : (
                    <p className="muted">Report not available yet.</p>
                  )}
                  <h3>Stored artifacts</h3>
                  {(stored || []).length === 0 ? <p className="muted">No stored artifacts yet.</p> : (
                    <ul>
                      {stored.map((item) => (
                        <li key={item.artifact_id}>
                          <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}/stored/${encodeURIComponent(item.artifact_id)}`}>
                            {item.kind} · {item.artifact_id}
                          </a>
                          {" "}
                          <button
                            type="button"
                            className="quiet"
                            data-testid={`lab-open-artifact-${item.artifact_id}`}
                            disabled={artifactLoading}
                            onClick={() => onOpenStoredArtifact(item.artifact_id, item.kind)}
                          >
                            Open in lab
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </>
              ) : null}
            </div>
          ) : null}
        </div>

        <aside className="lab-rail lab-rail-right" data-testid="lab-rail-right">
          <h2>Copilot</h2>
          <p className="muted">
            Propose invent plans here. Generate ≠ run. Grants and step approvals stay explicit.
          </p>
          {runId ? (
            <div data-testid="lab-invent-propose">
              <h3>Invent-and-run</h3>
              <label>
                Prompt
                <input
                  value={inventPrompt}
                  onChange={(event) => setInventPrompt(event.target.value)}
                  disabled={pending}
                />
              </label>
              <div className="actions">
                <button type="button" disabled={pending} onClick={onPropose}>
                  Propose invent plan
                </button>
              </div>
              {proposal ? <InventProposalView summary={proposal} /> : null}
              {proposal?.proposal_id ? (
                <ExecutionGrantForm
                  proposalId={String(proposal.proposal_id)}
                  pending={pending}
                  disabled={!runId}
                  onApprove={onApproveInventExecution}
                />
              ) : null}
            </div>
          ) : (
            <p className="muted">Bind a run to invent a LabPlan and open the grant checklist.</p>
          )}
          <p>
            <LabEntryChip project={name} mode="to-chat" conversationId={conversationId} />
          </p>
        </aside>
      </div>
    </section>
  )
}

function LabTraceOps({ events }: { events: RunEvent[] }) {
  const summary = summarizeLiveOps(events)
  if (events.length === 0) return null
  return (
    <div className="live-ops" data-testid="lab-trace-ops">
      {summary.queries.length > 0 ? <p className="muted">Queries {summary.queries.join(" · ")}</p> : null}
      {summary.sources.length > 0 ? <p className="muted">Sources {summary.sources.join(" · ")}</p> : null}
      {summary.blockers.length > 0 ? <p className="muted">Blockers {summary.blockers.join(" · ")}</p> : null}
      {(summary.totalTokens > 0 || summary.inputTokens > 0) ? (
        <p className="muted">
          Tokens in {summary.inputTokens} / out {summary.outputTokens} / total {summary.totalTokens}
        </p>
      ) : null}
      {summary.experimentNote ? <p className="muted">{summary.experimentNote}</p> : null}
    </div>
  )
}

function InventProposalView({ summary }: { summary: ProposalSummary }) {
  return (
    <div data-testid="lab-invent-summary">
      <p>
        Proposal <code>{summary.proposal_id}</code>
        {summary.plan_id ? <> · plan <code>{summary.plan_id}</code></> : null}
        {typeof summary.step_count === "number" ? <> · {summary.step_count} steps</> : null}
      </p>
      <p className="muted">{summary.hypothesis}</p>
      <ul>
        {(summary.steps || []).map((step) => (
          <li key={step.step_id || `${step.domain}-${step.kind}`}>
            <strong>{step.title || step.step_id}</strong>
            {" — "}
            {step.domain} / {step.kind} / {step.source || "catalog"}
            {step.code_ref ? <> · code <code>{step.code_ref}</code></> : null}
          </li>
        ))}
      </ul>
      {(summary.code_summaries || []).map((item) => (
        <div key={item.artifact_id || item.files_fingerprint} className="panel">
          <p>
            Artifact <code>{item.artifact_id}</code> · {item.language} · {item.entrypoint}
            {typeof item.line_count === "number" ? <> · {item.line_count} lines</> : null}
          </p>
          <p className="muted">fingerprint {item.files_fingerprint}</p>
          <pre>{item.preview || "(no preview)"}</pre>
        </div>
      ))}
      <ul>{(summary.honesty || []).map((line) => <li key={line}>{line}</li>)}</ul>
      <p className="muted">executed={String(summary.executed ?? false)}</p>
    </div>
  )
}

function LabCockpit({
  live,
  pending,
  onPinLiveFrame,
  onAdvance,
  onApprove,
  onPause,
  onSkip,
  onKillJob,
  onDrainJobs,
  onReviseTail,
  onPauseRun,
  onResumeRun,
  onCancelRun,
  onIntervene,
}: {
  live: SessionLive
  pending: boolean
  onPinLiveFrame?: (frame: LiveFrame, index: number) => void
  onAdvance: () => void
  onApprove: () => void
  onPause: () => void
  onSkip: () => void
  onKillJob: () => void
  onDrainJobs: () => void
  onReviseTail: () => void
  onPauseRun?: () => void
  onResumeRun?: () => void
  onCancelRun?: () => void
  onIntervene?: () => void
}) {
  const frames = live.live_frames || []
  const latestByKind = (kind: string) => [...frames].reverse().find((frame) => frame.view_kind === kind)
  const reasoning = latestByKind("reasoning")
  const status = latestByKind("status")
  const logFrame = latestByKind("log")
  const plotFrame = [...frames].reverse().find((frame) => frame.view_kind === "plot_2d")
  const sceneFrame = [...frames].reverse().find((frame) => frame.view_kind === "scene_3d")
  const metricsFrame = [...frames].reverse().find((frame) => frame.view_kind === "metrics")
  const sceneDoc = sceneFrame?.payload ? scene3dDocument(sceneFrame.payload) : null
  const asyncStep = (live.steps || []).find((step) => step.runtime_status === "running_async")
  const heartbeats = [...frames].reverse().filter((frame) => frame.event === "job_heartbeat")
  return (
    <div className="panel" data-testid="lab-cockpit">
      <h2>Lab session cockpit</h2>
      <p>
        Status <strong>{live.status || "unknown"}</strong>
        {live.session_id ? <> · <code>{live.session_id}</code></> : null}
        {typeof live.budget_remaining === "number" ? <> · budget {live.budget_remaining}</> : null}
        {" · "}discovery claim {String(live.discovery_claim === true)}
      </p>
      <SteeringToolbar
        pending={pending}
        hasAsyncJob={Boolean(asyncStep)}
        onAdvance={onAdvance}
        onApprove={onApprove}
        onSkip={onSkip}
        onPauseSession={onPause}
        onDrainJobs={onDrainJobs}
        onKillJob={onKillJob}
        onReviseTail={onReviseTail}
        onPauseRun={onPauseRun}
        onResumeRun={onResumeRun}
        onCancelRun={onCancelRun}
        onIntervene={onIntervene}
      />
      {asyncStep || (live.jobs && live.jobs.length > 0) ? (
        <div className="panel" data-testid="lab-async-jobs">
          <h3>Sandbox jobs (fake / Docker)</h3>
          <p className="muted">
            Invented steps run as async jobs after approve. Heartbeats are simulated — no host exec.
          </p>
          {asyncStep ? (
            <p>
              Running async: <code>{asyncStep.step_id}</code>
              {asyncStep.job_id ? <> · job <code>{asyncStep.job_id}</code></> : null}
            </p>
          ) : null}
          <ul>
            {(live.jobs || []).map((job) => (
              <li key={job.job_id}>
                <code>{job.job_id}</code> · {job.status?.status || "unknown"}
                {typeof job.status?.progress_pct === "number" ? ` · ${job.status.progress_pct}%` : ""}
                {job.status?.message ? ` — ${job.status.message}` : ""}
              </li>
            ))}
          </ul>
          {heartbeats[0] ? (
            <p className="muted">
              Last heartbeat: {heartbeats[0].progress_pct ?? 0}% · job {heartbeats[0].job_id}
            </p>
          ) : null}
        </div>
      ) : null}
      <div style={{ display: "grid", gridTemplateColumns: "minmax(220px, 1fr) minmax(220px, 1fr)", gap: "1rem" }}>
        <div className="panel" data-testid="lab-cockpit-timeline">
          <h3>Timeline</h3>
          <ol>
            {(live.steps || []).map((step) => (
              <li key={step.step_id || step.title}>
                <code>{step.step_id}</code> [{step.domain}] {step.title || step.kind} — {step.runtime_status}
                {step.job_id ? <> · job <code>{step.job_id}</code></> : null}
                {step.honesty_badge ? ` (${step.honesty_badge})` : ""}
              </li>
            ))}
          </ol>
        </div>
        <div className="panel" data-testid="lab-cockpit-status">
          <h3>Status</h3>
          {status?.payload ? (
            <pre className="muted">{JSON.stringify(status.payload, null, 2)}</pre>
          ) : (
            <p className="muted">No status LiveFrame yet.</p>
          )}
          {logFrame?.payload ? (
            <>
              <h4>Log</h4>
              <pre className="muted">{JSON.stringify(logFrame.payload, null, 2)}</pre>
            </>
          ) : null}
        </div>
        <div className="panel" data-testid="lab-cockpit-reasoning">
          <h3>Reasoning</h3>
          {reasoning?.payload?.text ? (
            <p>{String(reasoning.payload.text)}</p>
          ) : (
            <p className="muted">No reasoning LiveFrame yet.</p>
          )}
          {reasoning?.payload?.hypothesis ? (
            <p className="muted">Hypothesis: {String(reasoning.payload.hypothesis)}</p>
          ) : null}
        </div>
        <div className="panel" data-testid="lab-cockpit-domain">
          <h3>Domain view</h3>
          {plotFrame?.payload ? (
            <>
              <p className="muted">plot_2d · {plotFrame.honesty_badge} · {plotFrame.progress_pct ?? 0}%</p>
              {onPinLiveFrame ? (
                <button type="button" className="quiet" onClick={() => onPinLiveFrame(plotFrame, frames.indexOf(plotFrame))}>
                  Pin to viewport
                </button>
              ) : null}
              <TrajectoryView
                payload={plotFrame.payload}
                rendererId={String((plotFrame.payload as { renderer_id?: string }).renderer_id || "")}
              />
            </>
          ) : null}
          {sceneDoc ? (
            <>
              <p className="muted">scene_3d · {sceneFrame?.honesty_badge} · {sceneFrame?.progress_pct ?? 0}%</p>
              <MoleculeView document={sceneDoc} />
            </>
          ) : null}
          {metricsFrame?.payload ? (
            <>
              <p className="muted">metrics · {metricsFrame.honesty_badge}</p>
              <pre className="muted">{JSON.stringify(metricsFrame.payload, null, 2)}</pre>
            </>
          ) : null}
          {!plotFrame && !sceneDoc && !metricsFrame ? (
            <p className="muted">No plot_2d / scene_3d / metrics payload yet.</p>
          ) : null}
        </div>
      </div>
      <ul>{(live.session_report?.honesty || live.honesty || []).map((item) => <li key={item}>{item}</li>)}</ul>
    </div>
  )
}

function scene3dDocument(payload: Record<string, unknown>) {
  const structure = (payload.structure && typeof payload.structure === "object"
    ? payload.structure
    : payload) as Record<string, unknown>
  const atoms = Array.isArray(structure.atoms) ? structure.atoms : Array.isArray(payload.atoms) ? payload.atoms : []
  if (!atoms.length) return null
  const fingerprint = String(payload.content_fingerprint || "0".repeat(64))
  return {
    representation: "molecular_structure",
    title: String(payload.formula || structure.formula || "Live structure"),
    evidence_class: String(payload.evidence_class || "synthetic_fixture"),
    coordinate_system: "right_handed_cartesian",
    units: { length: "angstrom" },
    limitations: ["LiveFrame scene_3d from ExperimentSession; not empirical discovery."],
    provenance: {
      capability_id: "experiment_session.scene_3d",
      capability_version: "1.0.0",
      input_fingerprint: fingerprint,
      producer: "agents.experiment_session",
    },
    content_fingerprint: fingerprint,
    payload: {
      formula: structure.formula || payload.formula,
      atoms,
      bonds: Array.isArray(structure.bonds) ? structure.bonds : [],
      checks: Array.isArray(structure.checks) ? structure.checks : [],
    },
  }
}

