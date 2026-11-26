import { useEffect, useState, type ReactNode } from "react"
import {
  getArchitect,
  getEvaluation,
  getExperiment,
  getHypothesis,
  getMeasurementCaptureCapabilities,
  getProgram,
  getProgramEvidence,
  getSynthesis,
  getWorkstream,
  listArchitectPlans,
  listEvaluations,
  listExperimentDesigns,
  listExperimentObservations,
  listExperiments,
  listHypotheses,
  listMeasurementCaptures,
  listProgramEvidence,
  listProgramEvents,
  listPrograms,
  listReconciliation,
  listStrategies,
  listSyntheses,
  listWorkstreams,
  type ApiFailure,
} from "../api"
import { ArchitectDeck } from "../architect"
import { FleetPollRoot } from "../fleet"
import { asFailure, Alert } from "../views"
import {
  STUDIO_SECTIONS,
  chatWithProgramHref,
  readStudioContextFromHash,
  studioHref,
  type StudioSection,
} from "./studioRoutes"

type ResearchStudioProps = {
  name: string
  section: StudioSection
}

function str(value: unknown): string {
  return typeof value === "string" ? value : ""
}

function statusLabel(value: unknown): string {
  return str(value) || "unknown"
}

export function ResearchStudio({ name, section }: ResearchStudioProps) {
  const ctx = readStudioContextFromHash()
  const [programId, setProgramId] = useState<string | null>(ctx.programId)
  const [programs, setPrograms] = useState<Awaited<ReturnType<typeof listPrograms>> | null>(null)
  const [picker, setPicker] = useState("")
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const onHash = () => {
      const next = readStudioContextFromHash()
      setProgramId(next.programId)
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  useEffect(() => {
    if (programId) return
    const controller = new AbortController()
    listPrograms(name, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setPrograms(items)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name, programId])

  if (!programId) {
    return (
      <section className="studio" data-testid="research-studio">
        <header className="bar">
          <h1>Research Studio</h1>
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/chat`}>
            Back to conversation
          </a>
        </header>
        {error ? <Alert failure={error} /> : null}
        <div className="panel studio-empty">
          <h2>Select a Program</h2>
          <p className="muted">
            Conversation stays primary. Open a Research Program to inspect Architect plans,
            hypotheses, workstreams, experiments, evidence, synthesis, and evaluations.
          </p>
          {programs === null ? <p className="muted">Loading programs…</p> : null}
          {programs && programs.length === 0 ? (
            <p className="muted">No Research Programs in this workspace yet.</p>
          ) : null}
          {programs && programs.length > 0 ? (
            <div className="actions">
              <label className="sr-only" htmlFor="studio-program-picker">
                Program
              </label>
              <select
                id="studio-program-picker"
                value={picker}
                onChange={(event) => setPicker(event.target.value)}
              >
                <option value="">Select program…</option>
                {programs.map((item) => (
                  <option key={item.program_id} value={item.program_id}>
                    {item.title} ({item.status})
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!picker}
                onClick={() => {
                  location.hash = studioHref(name, section, { programId: picker })
                }}
              >
                Open studio
              </button>
            </div>
          ) : null}
        </div>
      </section>
    )
  }

  return (
    <section className="studio" data-testid="research-studio">
      <header className="bar studio-bar">
        <div>
          <h1>Research Studio</h1>
          <p className="muted studio-program-id">
            Program <code>{programId}</code>
          </p>
        </div>
        <span className="actions">
          <a
            className="button quiet"
            href={chatWithProgramHref(name, {
              programId,
              conversationId: ctx.conversationId,
            })}
          >
            Conversation
          </a>
        </span>
      </header>

      <div className="studio-layout">
        <nav className="studio-nav panel" aria-label="Research resources">
          <ul className="studio-nav-list">
            {STUDIO_SECTIONS.map((item) => (
              <li key={item.id}>
                <a
                  className={section === item.id ? "active" : undefined}
                  href={studioHref(name, item.id, {
                    programId,
                    conversationId: ctx.conversationId,
                  })}
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <div className="studio-main">
          {section === "overview" ? (
            <OverviewPanel name={name} programId={programId} conversationId={ctx.conversationId} />
          ) : null}
          {section === "architect" ? (
            <ArchitectPanel name={name} programId={programId} planId={ctx.planId} />
          ) : null}
          {section === "hypotheses" ? (
            <HypothesesPanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "workstreams" ? (
            <WorkstreamsPanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "experiments" ? (
            <ExperimentsPanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "evidence" ? (
            <EvidencePanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "synthesis" ? (
            <SynthesisPanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "evaluations" ? (
            <EvaluationsPanel name={name} programId={programId} resourceId={ctx.resourceId} />
          ) : null}
          {section === "activity" ? <ActivityPanel name={name} programId={programId} /> : null}
        </div>
      </div>
    </section>
  )
}

function OverviewPanel({
  name,
  programId,
  conversationId,
}: {
  name: string
  programId: string
  conversationId: string | null
}) {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [plans, setPlans] = useState<Record<string, unknown>[]>([])
  const [architectArmed, setArchitectArmed] = useState(false)
  const [hypotheses, setHypotheses] = useState<Record<string, unknown>[]>([])
  const [workstreams, setWorkstreams] = useState<Record<string, unknown>[]>([])
  const [experiments, setExperiments] = useState<Record<string, unknown>[]>([])
  const [evidence, setEvidence] = useState<Record<string, unknown>[]>([])
  const [syntheses, setSyntheses] = useState<Record<string, unknown>[]>([])
  const [evaluations, setEvaluations] = useState<Record<string, unknown>[]>([])

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    Promise.all([
      listArchitectPlans(name, programId, controller.signal).catch(() => []),
      getArchitect(name, programId, controller.signal).catch(() => null),
      listHypotheses(name, programId, controller.signal).catch(() => []),
      listWorkstreams(name, programId, controller.signal).catch(() => []),
      listExperiments(name, programId, controller.signal).catch(() => []),
      listProgramEvidence(name, programId, controller.signal).catch(() => []),
      listSyntheses(name, programId, controller.signal).catch(() => []),
      listEvaluations(name, programId, controller.signal).catch(() => []),
    ])
      .then(([p, architect, h, w, e, ev, s, evals]) => {
        if (controller.signal.aborted) return
        setPlans(p as Record<string, unknown>[])
        setArchitectArmed(Boolean(architect && (architect as { armed?: boolean }).armed))
        setHypotheses(h)
        setWorkstreams(w)
        setExperiments(e)
        setEvidence(ev)
        setSyntheses(s)
        setEvaluations(evals)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  const proposed = plans.filter((plan) => statusLabel(plan.status) === "proposed")
  const approved = plans.filter((plan) => statusLabel(plan.status) === "approved")

  return (
    <div className="panel studio-panel" data-testid="studio-overview">
      <h2>Research overview</h2>
      <p className="muted">
        Counts reflect persisted Program records only. Operational completion is not scientific verification.
      </p>
      {loading ? <p className="muted">Loading overview…</p> : null}
      {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}
      {!loading && !error ? (
        <ul className="studio-metric-list">
          <MetricLink
            label="Proposed plans"
            count={proposed.length}
            href={studioHref(name, "architect", { programId, conversationId })}
          />
          <MetricLink
            label="Approved plans"
            count={approved.length}
            href={studioHref(name, "architect", { programId, conversationId })}
          />
          <li className="studio-metric-status" data-testid="studio-architect-armed">
            <a href={studioHref(name, "architect", { programId, conversationId })}>
              <span>Architect session</span>
              <strong className={architectArmed ? "warn" : ""}>
                {architectArmed ? "armed" : "disarmed"}
              </strong>
            </a>
          </li>
          <MetricLink
            label="Hypotheses"
            count={hypotheses.length}
            href={studioHref(name, "hypotheses", { programId, conversationId })}
          />
          <MetricLink
            label="Workstreams"
            count={workstreams.length}
            href={studioHref(name, "workstreams", { programId, conversationId })}
          />
          <MetricLink
            label="Experiments"
            count={experiments.length}
            href={studioHref(name, "experiments", { programId, conversationId })}
          />
          <MetricLink
            label="Evidence records"
            count={evidence.length}
            href={studioHref(name, "evidence", { programId, conversationId })}
          />
          <MetricLink
            label="Syntheses"
            count={syntheses.length}
            href={studioHref(name, "synthesis", { programId, conversationId })}
          />
          <MetricLink
            label="Evaluations"
            count={evaluations.length}
            href={studioHref(name, "evaluations", { programId, conversationId })}
          />
        </ul>
      ) : null}
      <p className="muted studio-footnote">
        Continue in conversation to propose or refine Architect plans. Approval and arming stay
        explicit operator actions.
      </p>
    </div>
  )
}

function MetricLink({ label, count, href }: { label: string; count: number; href: string }) {
  return (
    <li>
      <a href={href}>
        <span>{label}</span>
        <strong>{count}</strong>
      </a>
    </li>
  )
}

function ArchitectPanel({
  name,
  programId,
  planId,
}: {
  name: string
  programId: string
  planId: string | null
}) {
  const [pending, setPending] = useState("")
  const [plans, setPlans] = useState<Record<string, unknown>[]>([])
  const [architect, setArchitect] = useState<Record<string, unknown> | null>(null)
  const [programStatus, setProgramStatus] = useState<string | undefined>(undefined)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([
      listArchitectPlans(name, programId, controller.signal),
      getArchitect(name, programId, controller.signal).catch(() => null),
      getProgram(name, programId, controller.signal).catch(() => null),
    ])
      .then(([nextPlans, session, program]) => {
        if (controller.signal.aborted) return
        setPlans(nextPlans as Record<string, unknown>[])
        setArchitect(session as Record<string, unknown> | null)
        setProgramStatus(program ? str((program as { status?: string }).status) || undefined : undefined)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name, programId])

  const focused = planId
    ? plans.find((plan) => str(plan.plan_id) === planId) || null
    : plans[0] || null

  return (
    <div className="studio-stack" data-testid="studio-architect">
      {error ? <Alert failure={error} /> : null}
      {focused ? (
        <article className="panel studio-panel">
          <h2>Plan detail</h2>
          <dl className="research-card-meta">
            <dt>Plan</dt>
            <dd><code>{str(focused.plan_id)}</code></dd>
            <dt>Status</dt>
            <dd><span className="badge">{statusLabel(focused.status)}</span></dd>
            {str(focused.summary) ? (
              <>
                <dt>Summary</dt>
                <dd>{str(focused.summary)}</dd>
              </>
            ) : null}
            {str(focused.revision_of) ? (
              <>
                <dt>Revision of</dt>
                <dd><code>{str(focused.revision_of)}</code></dd>
              </>
            ) : null}
            {str(focused.objective) ? (
              <>
                <dt>Objective</dt>
                <dd>{str(focused.objective)}</dd>
              </>
            ) : null}
          </dl>
          <p className="muted">
            Lifecycle: proposed → approved → armed (Architect session). Approval and arming are separate
            operator actions. Arming does not create Attempts, issue grants, or start execution —
            Attempt preparation remains an explicit later step.
          </p>
        </article>
      ) : (
        <div className="panel studio-panel">
          <h2>Architect</h2>
          <p className="muted">
            {architect
              ? "No plans yet. Create a proposal from conversation with an explicit research-plan request."
              : "Architect is not enabled for this Program yet."}
          </p>
        </div>
      )}
      <FleetPollRoot name={name} programId={programId}>
        <ArchitectDeck
          name={name}
          programId={programId}
          programStatus={programStatus}
          pending={pending}
          onPending={setPending}
        />
      </FleetPollRoot>
    </div>
  )
}

function ResourceListPanel({
  title,
  loading,
  error,
  empty,
  emptyHint,
  items,
  idKey,
  renderItem,
  detail,
}: {
  title: string
  loading: boolean
  error: ApiFailure | null
  empty: string
  emptyHint?: string
  items: Record<string, unknown>[]
  idKey: string
  renderItem: (item: Record<string, unknown>) => ReactNode
  detail: ReactNode
}) {
  return (
    <div className="studio-stack" data-testid={`studio-${title.toLowerCase()}`}>
      <div className="panel studio-panel">
        <h2>{title}</h2>
        {loading ? <p className="muted">Loading…</p> : null}
        {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}
        {!loading && !error && items.length === 0 ? (
          <div className="studio-empty" data-testid="studio-resource-empty">
            <p>{empty}</p>
            {emptyHint ? <p className="muted">{emptyHint}</p> : null}
          </div>
        ) : null}
        {items.length > 0 ? (
          <ul className="studio-resource-list">
            {items.map((item) => (
              <li key={str(item[idKey]) || JSON.stringify(item)}>{renderItem(item)}</li>
            ))}
          </ul>
        ) : null}
      </div>
      {detail}
    </div>
  )
}

function HypothesesPanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [decisions, setDecisions] = useState<Record<string, unknown>[]>([])
  const [strategies, setStrategies] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    Promise.all([
      listHypotheses(name, programId, controller.signal),
      listReconciliation(name, programId, controller.signal).catch(() => []),
      listStrategies(name, programId, controller.signal).catch(() => []),
    ])
      .then(([hyps, rec, strat]) => {
        if (controller.signal.aborted) return
        setItems(hyps)
        setDecisions(rec)
        setStrategies(strat)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      return
    }
    const controller = new AbortController()
    getHypothesis(name, programId, resourceId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setDetail(body)
      })
      .catch(() => {
        if (!controller.signal.aborted) setDetail(null)
      })
    return () => controller.abort()
  }, [name, programId, resourceId])

  return (
    <ResourceListPanel
      title="Hypotheses"
      loading={loading}
      error={error}
      empty="No hypotheses persisted for this Program."
      emptyHint="Hypotheses appear after research planning and operator-approved design work. Continue in Conversation to propose or refine a plan."
      items={items}
      idKey="hypothesis_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "hypotheses", {
            programId,
            resourceId: str(item.hypothesis_id),
          })}
        >
          <strong>{str(item.statement) || str(item.hypothesis_id)}</strong>
          <span className="muted">
            {" "}
            {statusLabel(item.status)} · {str(item.current_version_id) || "no version"}
          </span>
        </a>
      )}
      detail={
        <>
          {detail ? (
            <article className="panel studio-panel">
              <h3>Hypothesis detail</h3>
              <p>{str(detail.statement)}</p>
              <dl className="research-card-meta">
                <dt>Version</dt>
                <dd><code>{str(detail.current_version_id)}</code></dd>
                <dt>Status</dt>
                <dd>{statusLabel(detail.status)}</dd>
                {str(detail.rationale) ? (
                  <>
                    <dt>Rationale</dt>
                    <dd>{str(detail.rationale)}</dd>
                  </>
                ) : null}
              </dl>
              <p className="muted">HypothesisVersions are immutable; revisions create new versions.</p>
            </article>
          ) : null}
          {decisions.length > 0 ? (
            <div className="panel studio-panel">
              <h3>Reconciliation decisions</h3>
              <ul className="studio-resource-list">
                {decisions.map((item) => (
                  <li key={str(item.decision_id)}>
                    <code>{str(item.decision_id)}</code>{" "}
                    <span className="badge">{statusLabel(item.status || item.state)}</span>
                    <span className="muted"> {str(item.kind || item.decision_kind)}</span>
                  </li>
                ))}
              </ul>
              <p className="muted">LLM suggestions are not accepted decisions unless the durable record says so.</p>
            </div>
          ) : null}
          {strategies.length > 0 ? (
            <div className="panel studio-panel">
              <h3>Strategy context</h3>
              <ul className="studio-resource-list">
                {strategies.map((item) => (
                  <li key={str(item.strategy_proposal_id) || str(item.strategy_id)}>
                    <code>{str(item.strategy_proposal_id) || str(item.strategy_id)}</code>
                    <span className="muted"> {statusLabel(item.status)}</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </>
      }
    />
  )
}

function WorkstreamsPanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listWorkstreams(name, programId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) setItems(next)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      return
    }
    const controller = new AbortController()
    getWorkstream(name, programId, resourceId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setDetail(body)
      })
      .catch(() => undefined)
    return () => controller.abort()
  }, [name, programId, resourceId])

  return (
    <ResourceListPanel
      title="Workstreams"
      loading={loading}
      error={error}
      empty="No workstreams for this Program."
      emptyHint="Workstreams group related experimental effort under a Program. They are created during research execution design — not from ordinary chat."
      items={items}
      idKey="workstream_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "workstreams", {
            programId,
            resourceId: str(item.workstream_id),
          })}
        >
          <strong>{str(item.name) || str(item.title) || str(item.workstream_id)}</strong>
          <span className="muted"> {statusLabel(item.status || item.state)}</span>
        </a>
      )}
      detail={
        detail ? (
          <article className="panel studio-panel">
            <h3>Workstream detail</h3>
            <p>{str(detail.purpose) || str(detail.description) || "No purpose recorded."}</p>
            <dl className="research-card-meta">
              <dt>Id</dt>
              <dd><code>{str(detail.workstream_id)}</code></dd>
              <dt>Status</dt>
              <dd>{statusLabel(detail.status || detail.state)}</dd>
            </dl>
            <p className="muted">Completion is not inferred from arbitrary task counts.</p>
          </article>
        ) : null
      }
    />
  )
}

function ExperimentsPanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [designs, setDesigns] = useState<Record<string, unknown>[]>([])
  const [observations, setObservations] = useState<Record<string, unknown>[]>([])
  const [captures, setCaptures] = useState<Record<string, unknown>[]>([])
  const [detailError, setDetailError] = useState<ApiFailure | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listExperiments(name, programId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) setItems(next)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      setDesigns([])
      setObservations([])
      setCaptures([])
      setDetailError(null)
      return
    }
    const controller = new AbortController()
    setDetailError(null)
    Promise.all([
      getExperiment(name, programId, resourceId, controller.signal),
      listExperimentDesigns(name, programId, resourceId, controller.signal).catch(() => []),
      listExperimentObservations(name, programId, resourceId, controller.signal).catch(() => []),
      listMeasurementCaptures(name, programId, resourceId, controller.signal).catch(() => []),
    ])
      .then(([body, nextDesigns, nextObs, nextCaptures]) => {
        if (controller.signal.aborted) return
        setDetail(body)
        setDesigns(nextDesigns)
        setObservations(nextObs)
        setCaptures(nextCaptures)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setDetail(null)
          setDetailError(asFailure(reason))
        }
      })
    return () => controller.abort()
  }, [name, programId, resourceId])

  return (
    <ResourceListPanel
      title="Experiments"
      loading={loading}
      error={error}
      empty="No experiments registered for this Program."
      emptyHint="Experiments appear after research execution design work — not from conversation alone. Opening this view does not start execution."
      items={items}
      idKey="experiment_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "experiments", {
            programId,
            resourceId: str(item.experiment_id),
          })}
        >
          <strong>{str(item.title) || str(item.experiment_id)}</strong>
          <span className="muted"> {statusLabel(item.status || item.lifecycle_state)}</span>
        </a>
      )}
      detail={
        <>
          {detailError ? <Alert failure={detailError} onRetry={() => location.reload()} /> : null}
          {detail ? (
            <article className="panel studio-panel" data-testid="experiment-detail">
              <h3>Experiment detail</h3>
              <p>{str(detail.purpose) || str(detail.description) || "No purpose recorded."}</p>
              <dl className="research-card-meta">
                <dt>Id</dt>
                <dd><code>{str(detail.experiment_id)}</code></dd>
                <dt>Status</dt>
                <dd>{statusLabel(detail.status || detail.lifecycle_state)}</dd>
                {str(detail.current_design_version_id) ? (
                  <>
                    <dt>Current design</dt>
                    <dd><code>{str(detail.current_design_version_id)}</code></dd>
                  </>
                ) : null}
              </dl>
              <p className="muted">
                Readiness is not authorization. Opening this view does not start execution.
              </p>
            </article>
          ) : null}
          {resourceId && designs.length > 0 ? (
            <article className="panel studio-panel" data-testid="experiment-design-versions">
              <h3>Design versions</h3>
              <p className="muted">Design versions are immutable historical records.</p>
              <ul className="studio-resource-list">
                {designs.map((design) => {
                  const id = str(design.design_version_id) || str(design.version_id)
                  const current = id && id === str(detail?.current_design_version_id)
                  const defs = Array.isArray(design.measurement_definitions)
                    ? (design.measurement_definitions as Record<string, unknown>[])
                    : []
                  return (
                    <li key={id || JSON.stringify(design)}>
                      <strong><code>{id || "unknown"}</code></strong>
                      {current ? <span className="badge">current</span> : null}
                      <span className="muted"> {str(design.created_at)}</span>
                      {defs.length > 0 ? (
                        <ul className="studio-resource-list">
                          {defs.map((def) => (
                            <li key={str(def.measurement_definition_id) || str(def.name)}>
                              <span>{str(def.name) || str(def.measurement_definition_id)}</span>
                              <span className="muted">
                                {" "}
                                {str(def.type) || str(def.value_type)}
                                {str(def.unit) || str(def.expected_unit)
                                  ? ` · ${str(def.unit) || str(def.expected_unit)}`
                                  : ""}
                              </span>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="muted">No measurement definitions on this version.</p>
                      )}
                    </li>
                  )
                })}
              </ul>
            </article>
          ) : null}
          {resourceId ? (
            <article className="panel studio-panel" data-testid="experiment-observations">
              <h3>Measurement observations</h3>
              {observations.length === 0 ? (
                <p className="muted">
                  No observations recorded. Runtime capture requires an instrument producer envelope;
                  operator observations are recorded separately and are not physical instrument readings.
                </p>
              ) : (
                <ul className="studio-resource-list">
                  {observations.map((obs) => (
                    <li key={str(obs.observation_id)}>
                      <code>{str(obs.observation_id)}</code>
                      <span className="muted">
                        {" "}
                        {str(obs.source_type) || "unknown source"}
                        {str(obs.raw_value) !== "" ? ` · raw ${str(obs.raw_value)}` : ""}
                        {str(obs.unit) || str(obs.original_unit)
                          ? ` ${str(obs.unit) || str(obs.original_unit)}`
                          : ""}
                      </span>
                      {str(obs.source_type) === "operator_observation" ? (
                        <p className="muted">Operator-entered — not a physical instrument measurement.</p>
                      ) : null}
                      {str(obs.source_type) === "model_reported" || str(obs.source_type) === "inferred" ? (
                        <p className="muted">Model-reported/inferred — not a physical instrument measurement.</p>
                      ) : null}
                    </li>
                  ))}
                </ul>
              )}
              {captures.length > 0 ? (
                <>
                  <h4>Capture operations</h4>
                  <ul className="studio-resource-list">
                    {captures.map((cap) => (
                      <li key={str(cap.capture_operation_id) || str(cap.operation_id)}>
                        <code>{str(cap.capture_operation_id) || str(cap.operation_id)}</code>
                        <span className="badge">{statusLabel(cap.status || cap.state)}</span>
                      </li>
                    ))}
                  </ul>
                </>
              ) : null}
            </article>
          ) : null}
        </>
      }
    />
  )
}

function EvidencePanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listProgramEvidence(name, programId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) setItems(next)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      return
    }
    const controller = new AbortController()
    getProgramEvidence(name, programId, resourceId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setDetail(body)
      })
      .catch(() => undefined)
    return () => controller.abort()
  }, [name, programId, resourceId])

  return (
    <ResourceListPanel
      title="Evidence"
      loading={loading}
      error={error}
      empty="No evidence records for this Program."
      emptyHint="Evidence records are durable captures linked to research activity. Existence is not F4 scientific verification."
      items={items}
      idKey="evidence_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "evidence", {
            programId,
            resourceId: str(item.evidence_id),
          })}
        >
          <strong>{str(item.evidence_id)}</strong>
          <span className="muted"> {str(item.kind) || str(item.content_type)}</span>
        </a>
      )}
      detail={
        detail ? (
          <article className="panel studio-panel">
            <h3>Evidence detail</h3>
            <dl className="research-card-meta">
              <dt>Evidence</dt>
              <dd><code>{str(detail.evidence_id)}</code></dd>
              <dt>Kind</dt>
              <dd>{str(detail.kind) || "—"}</dd>
            </dl>
            <p className="muted">
              Canonical evidence (`evid-*`), occurrences (`eocc-*`), and attachments (`eatt-*`) are distinct.
              Existence is not F4 verification.
            </p>
            {str(detail.content) || str(detail.summary) ? (
              <p>{str(detail.content) || str(detail.summary)}</p>
            ) : null}
          </article>
        ) : null
      }
    />
  )
}

function SynthesisPanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listSyntheses(name, programId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) setItems(next)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      return
    }
    const controller = new AbortController()
    getSynthesis(name, programId, resourceId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setDetail(body)
      })
      .catch(() => undefined)
    return () => controller.abort()
  }, [name, programId, resourceId])

  return (
    <ResourceListPanel
      title="Synthesis"
      loading={loading}
      error={error}
      empty="No synthesis records for this Program."
      emptyHint="Synthesis aggregates Workstream and evidence references. Agreement across sources is not independent replication or F4 verification."
      items={items}
      idKey="synthesis_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "synthesis", {
            programId,
            resourceId: str(item.synthesis_id),
          })}
        >
          <strong>{str(item.synthesis_id)}</strong>
          <span className="muted"> {statusLabel(item.status)}</span>
        </a>
      )}
      detail={
        detail ? (
          <article className="panel studio-panel">
            <h3>Synthesis detail</h3>
            <dl className="research-card-meta">
              <dt>Id</dt>
              <dd><code>{str(detail.synthesis_id)}</code></dd>
              <dt>Version</dt>
              <dd><code>{str(detail.current_version_id) || str(detail.version_id) || "—"}</code></dd>
            </dl>
            {str(detail.executive_summary) || str(detail.summary) ? (
              <p>{str(detail.executive_summary) || str(detail.summary)}</p>
            ) : null}
            <p className="muted">
              Agreement is not verification. Contradictions remain visible. Historical versions stay immutable.
            </p>
          </article>
        ) : null
      }
    />
  )
}

function EvaluationsPanel({
  name,
  programId,
  resourceId,
}: {
  name: string
  programId: string
  resourceId: string | null
}) {
  const [items, setItems] = useState<Record<string, unknown>[]>([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [detailError, setDetailError] = useState<ApiFailure | null>(null)
  const [capabilities, setCapabilities] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([
      listEvaluations(name, programId, controller.signal),
      getMeasurementCaptureCapabilities(name, programId, controller.signal).catch(() => null),
    ])
      .then(([next, caps]) => {
        if (controller.signal.aborted) return
        setItems(next)
        setCapabilities(caps)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  useEffect(() => {
    if (!resourceId) {
      setDetail(null)
      setDetailError(null)
      return
    }
    const controller = new AbortController()
    setDetailError(null)
    getEvaluation(name, programId, resourceId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setDetail(body)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setDetail(null)
          setDetailError(asFailure(reason))
        }
      })
    return () => controller.abort()
  }, [name, programId, resourceId])

  const verifiedFlag =
    detail && Object.prototype.hasOwnProperty.call(detail, "verified")
      ? Boolean(detail.verified)
      : false

  return (
    <ResourceListPanel
      title="Evaluations"
      loading={loading}
      error={error}
      empty="No evaluations for this Program."
      emptyHint="Evaluations appear after experiment measurement and assessment — not from a proposal alone. An evaluation is not an F4 Verified decision."
      items={items}
      idKey="evaluation_id"
      renderItem={(item) => (
        <a
          href={studioHref(name, "evaluations", {
            programId,
            resourceId: str(item.evaluation_id),
          })}
        >
          <strong>{str(item.evaluation_id)}</strong>
          <span className="muted"> {statusLabel(item.status)}</span>
        </a>
      )}
      detail={
        <>
          {capabilities ? (
            <div className="panel studio-panel" data-testid="measurement-capture-capabilities">
              <h3>Measurement capture capabilities</h3>
              <p className="muted">
                Runtime capture requires an external instrument producer. Absence of a producer is not
                treated as successful capture.
              </p>
              <pre className="studio-json-snippet">{JSON.stringify(capabilities, null, 2)}</pre>
            </div>
          ) : null}
          {detailError ? <Alert failure={detailError} onRetry={() => location.reload()} /> : null}
          {detail ? (
            <article className="panel studio-panel" data-testid="evaluation-detail">
              <h3>Evaluation detail</h3>
              <dl className="research-card-meta">
                <dt>Id</dt>
                <dd><code>{str(detail.evaluation_id)}</code></dd>
                <dt>Version</dt>
                <dd><code>{str(detail.version_id) || str(detail.current_version_id) || "—"}</code></dd>
                <dt>Design version</dt>
                <dd><code>{str(detail.design_version_id) || "—"}</code></dd>
                <dt>Hypothesis version</dt>
                <dd><code>{str(detail.hypothesis_version_id) || "—"}</code></dd>
                <dt>Operational status</dt>
                <dd>{statusLabel(detail.operational_status || detail.status)}</dd>
                <dt>Scientific assessment</dt>
                <dd>{str(detail.scientific_assessment) || str(detail.assessment) || "not claimed"}</dd>
                <dt>F4 verified</dt>
                <dd>
                  <span className={`badge ${verifiedFlag ? "ok" : "muted"}`}>
                    {verifiedFlag ? "verified:true" : "verified:false"}
                  </span>
                </dd>
              </dl>
              <p className="muted">
                Successful evaluation is not F4 verification. Measurement capture success is not scientific proof.
              </p>
            </article>
          ) : null}
        </>
      }
    />
  )
}

function ActivityPanel({ name, programId }: { name: string; programId: string }) {
  const [events, setEvents] = useState<Record<string, unknown>[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listProgramEvents(name, programId, null, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) setEvents(body.events as unknown as Record<string, unknown>[])
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  return (
    <div className="panel studio-panel" data-testid="studio-activity">
      <h2>Activity & governance</h2>
      <p className="muted">
        Events are activity history. Authoritative resource state lives on the resource records.
      </p>
      {loading ? <p className="muted">Loading activity…</p> : null}
      {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}
      {!loading && events.length === 0 ? (
        <div className="studio-empty" data-testid="studio-resource-empty">
          <p>No program events yet.</p>
          <p className="muted">
            Activity appears as operators approve plans, arm Architect, and run governed research steps.
          </p>
        </div>
      ) : null}
      {events.length > 0 ? (
        <ol className="studio-activity-list">
          {events.map((event, index) => (
            <li key={str(event.event_id) || String(index)}>
              <code>{str(event.event_type) || str(event.type)}</code>
              <span className="muted">
                {" "}
                {str(event.created_at)}
                {str(event.event_id) ? ` · ${str(event.event_id)}` : ""}
              </span>
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  )
}
