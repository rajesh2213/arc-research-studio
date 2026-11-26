import { useEffect, useRef, useState, type FormEvent } from "react"
import {
  createProject,
  listProjects,
  openProject,
  projectCapabilities,
  projectHistory,
  projectProviders,
  projectRuns,
  researchBody,
  startRun,
  type ApiFailure,
} from "./api"
import type { Capabilities, HistoryRun, ProblemDraft, ProjectSummary, Providers, RunStatus } from "./types"

const ACTIVITIES = ["literature", "computation", "method_development"] as const

export function WorkspaceList() {
  const [projects, setProjects] = useState<ProjectSummary[] | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  const [reload, setReload] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    setError(null)
    listProjects(controller.signal).then((items) => {
      if (!controller.signal.aborted) setProjects(items)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(asFailure(reason))
    })
    return () => controller.abort()
  }, [reload])

  return (
    <section>
      <div className="home-hero">
        <h1>Your research workspaces</h1>
        <p className="lede">Open a workspace to start in Chat. Experiments and artifacts stay one click away.</p>
        <div className="actions" style={{ marginTop: 0 }}>
          <a className="button" href="#/new">New workspace</a>
          <button type="button" className="quiet" onClick={() => setReload((value) => value + 1)}>Refresh</button>
        </div>
      </div>
      {error ? <Alert failure={error} onRetry={() => setReload((value) => value + 1)} /> : null}
      {projects === null && error === null ? <p>Loading workspaces…</p> : null}
      {projects !== null && projects.length === 0 ? (
        <div className="panel">
          <h2>Nothing here yet</h2>
          <p className="muted">Create a workspace with the lab or invent-lab profile to get started.</p>
        </div>
      ) : null}
      {projects !== null && projects.length > 0 ? (
        <ul className="workspace-rows">
          {projects.map((project) => (
            <li key={project.name}>
              <a
                className="workspace-row"
                href={`#/p/${encodeURIComponent(project.name)}/chat`}
                aria-label={project.name}
              >
                <strong aria-hidden="true">{project.name}</strong>
                <span className="muted" aria-hidden="true">Schema {project.schema_version}</span>
              </a>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  )
}

export function CreateWorkspace() {
  const [name, setName] = useState("")
  const [configText, setConfigText] = useState("")
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [syntax, setSyntax] = useState("")
  const [profile, setProfile] = useState<"" | "lab" | "invent-lab">("lab")

  async function submit(event: FormEvent) {
    event.preventDefault()
    setSyntax("")
    setError(null)
    let config: unknown | undefined
    if (configText.trim()) {
      try {
        config = JSON.parse(configText) as unknown
      } catch {
        setSyntax("Configuration must be a JSON object.")
        return
      }
      if (config === null || typeof config !== "object" || Array.isArray(config)) {
        setSyntax("Configuration must be a JSON object.")
        return
      }
    }
    if (config !== undefined && profile) {
      setSyntax("Choose either a profile or a custom JSON config, not both.")
      return
    }
    setPending(true)
    try {
      const created = await createProject(
        name.trim(),
        config,
        undefined,
        config === undefined && profile ? profile : undefined,
      )
      location.hash = `#/p/${encodeURIComponent(created.name)}/chat`
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section>
      <h1>New workspace</h1>
      <form className="panel" onSubmit={submit}>
        <label htmlFor="workspace-name">Name</label>
        <input id="workspace-name" value={name} onChange={(event) => setName(event.target.value)} autoComplete="off" />
        <p className="muted">A lowercase name. The server decides whether it is accepted.</p>
        <label htmlFor="workspace-profile">Profile</label>
        <select
          id="workspace-profile"
          value={profile}
          onChange={(event) => setProfile(event.target.value as "" | "lab" | "invent-lab")}
          disabled={Boolean(configText.trim())}
        >
          <option value="lab">lab — catalog LabPlan session (default safe)</option>
          <option value="invent-lab">invent-lab — invent-and-run sandbox (flag on for this workspace)</option>
          <option value="">none — server default / custom JSON only</option>
        </select>
        <p className="muted">
          invent-lab seeds invent_and_run_enabled for this workspace only. Still no host exec of model code.
        </p>
        <label htmlFor="workspace-config">Configuration</label>
        <textarea id="workspace-config" value={configText} onChange={(event) => setConfigText(event.target.value)} spellCheck={false} />
        <p className="muted">Leave this empty to use a profile. Do not put secrets or an experiment budget here.</p>
        {syntax ? <p className="alert" role="alert">{syntax}</p> : null}
        {error ? <Alert failure={error} /> : null}
        <div className="actions">
          <button type="submit" disabled={pending}>{pending ? "Creating…" : "Create workspace"}</button>
          <a className="button quiet" href="#/">Cancel</a>
        </div>
      </form>
    </section>
  )
}

export function WorkspaceOverview({ name }: { name: string }) {
  const [reload, setReload] = useState(0)
  const generation = useRef(0)
  const [project, setProject] = useState<ProjectSummary | null>(null)
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null)
  const [providers, setProviders] = useState<Providers | null>(null)
  const [runs, setRuns] = useState<RunStatus[] | null>(null)
  const [history, setHistory] = useState<HistoryRun[] | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const mine = ++generation.current
    const controller = new AbortController()
    setProject(null)
    setCapabilities(null)
    setProviders(null)
    setRuns(null)
    setHistory(null)
    setError(null)
    Promise.allSettled([
      openProject(name, controller.signal),
      projectCapabilities(name, controller.signal),
      projectProviders(name, controller.signal),
      projectRuns(name, controller.signal),
      projectHistory(name, controller.signal),
    ]).then((results) => {
      if (mine !== generation.current || controller.signal.aborted) return
      const [nextProject, nextCapabilities, nextProviders, nextRuns, nextHistory] = results
      if (nextProject.status === "fulfilled") setProject(nextProject.value)
      if (nextCapabilities.status === "fulfilled") setCapabilities(nextCapabilities.value)
      if (nextProviders.status === "fulfilled") setProviders(nextProviders.value)
      if (nextRuns.status === "fulfilled") setRuns(nextRuns.value)
      if (nextHistory.status === "fulfilled") setHistory(nextHistory.value)
      const firstFailure = results.find((item) => item.status === "rejected") as PromiseRejectedResult | undefined
      if (firstFailure) setError(asFailure(firstFailure.reason))
    })
    return () => controller.abort()
  }, [name, reload])

  const runningCount = runs?.filter((run) => run.lifecycle === "running" || run.state === "prepared").length ?? 0
  const scripted = providers?.providers.some((item) => item.kind === "scripted") ?? false

  return (
    <section>
      <div className="home-hero">
        <h1>What shall we research in {name}?</h1>
        <p className="lede">
          Start in chat to shape a question, then move into the laboratory when you are ready to run gated experiments.
        </p>
        <div className="meta-row">
          {project ? <span className="chip">Schema {project.schema_version}</span> : null}
          {runningCount > 0 ? <span className="chip ok">{runningCount} active run{runningCount === 1 ? "" : "s"}</span> : <span className="chip">No active runs</span>}
          {scripted ? <span className="chip warn">Scripted local model — configure a provider for live LLM chat</span> : null}
        </div>
        <div className="action-grid">
          <a className="action-card" href={`#/p/${name}/chat`}>
            <span className="action-icon">C</span>
            <strong>Open chat</strong>
            <span>Discuss ideas, invent plans, and approve research steps.</span>
          </a>
          <a className="action-card" href={`#/p/${name}/lab`}>
            <span className="action-icon">L</span>
            <strong>Enter laboratory</strong>
            <span>Watch jobs, inspect traces, and steer running work.</span>
          </a>
          <a className="action-card" href={`#/p/${name}/experiments`}>
            <span className="action-icon">E</span>
            <strong>Experiments</strong>
            <span>Browse past runs and reopen reports with honesty labels.</span>
          </a>
          <a className="action-card" href={`#/p/${name}/artifacts`}>
            <span className="action-icon">A</span>
            <strong>Browse artifacts</strong>
            <span>Find stored outputs without hunting raw run URLs.</span>
          </a>
          <a className="action-card" href={`#/p/${name}/compare`}>
            <span className="action-icon">≠</span>
            <strong>Compare runs</strong>
            <span>Put two approaches side by side on status and honesty.</span>
          </a>
          <a className="action-card" href={`#/p/${name}/settings`}>
            <span className="action-icon">S</span>
            <strong>Settings</strong>
            <span>Providers, routes, and workspace capabilities.</span>
          </a>
        </div>
      </div>
      {error ? <Alert failure={error} onRetry={() => setReload((value) => value + 1)} /> : null}
      {project === null && error === null ? <p>Loading workspace…</p> : null}
      {capabilities ? (
        <div className="panel">
          <h2>Enabled capabilities</h2>
          {capabilities.enabled.length === 0 ? <p className="muted">None enabled.</p> : (
            <div className="meta-row">
              {capabilities.enabled.map((item) => <span className="chip" key={item}>{item}</span>)}
            </div>
          )}
        </div>
      ) : null}
      {runs && history ? <RunLists name={name} active={runs} history={history} /> : null}
    </section>
  )
}

const EMPTY_DRAFT: ProblemDraft = {
  question: "",
  entryMode: "",
  costMode: "balanced",
  objective: "",
  scope: "",
  domain: "",
  investigation: [],
  assumptions: "",
  constraints: "",
  equations: "",
  predictions: "",
  failureConditions: "",
  gapLimitation: "",
  gapDoi: "",
  gapArxiv: "",
  gapUrl: "",
  recordComputation: false,
}

export function InvestigationForm({ name }: { name: string }) {
  const [draft, setDraft] = useState<ProblemDraft>(EMPTY_DRAFT)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)

  function setField<K extends keyof ProblemDraft>(key: K, value: ProblemDraft[K]) {
    setDraft((current) => ({ ...current, [key]: value }))
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setPending(true)
    try {
      const started = await startRun(name, draft)
      location.hash = `#/p/${name}/run/${started.run_id}`
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  const fields = error?.fields ?? []
  return (
    <section>
      <h1>New investigation</h1>
      <p className="muted">Idea-driven and gap-driven research share one engine. This does not authorize execution or live network access.</p>
      <form className="panel" onSubmit={submit}>
        <Field label="Question" id="question" value={draft.question} error={fields.includes("problem.question") || fields.includes("question")} onChange={(value) => setField("question", value)} />
        <label htmlFor="entryMode">Entry mode</label>
        <select
          id="entryMode"
          value={draft.entryMode}
          onChange={(event) => setField("entryMode", event.target.value as ProblemDraft["entryMode"])}
        >
          <option value="">Infer from fields (default idea)</option>
          <option value="idea">Idea — investigate a theory, algorithm, or mechanism</option>
          <option value="gap">Gap — investigate a claimed limitation in prior work</option>
          <option value="hybrid">Hybrid — idea and gap together</option>
        </select>
        <label htmlFor="costMode">Cost mode</label>
        <select
          id="costMode"
          value={draft.costMode}
          onChange={(event) => setField("costMode", event.target.value as ProblemDraft["costMode"])}
        >
          <option value="economical">Economical — fewer sources, cheaper models, lower labelled coverage</option>
          <option value="balanced">Balanced — default depth (not high-rigor equivalent)</option>
          <option value="high_rigor">High rigor — deeper retrieval and refinement; higher cost visible</option>
        </select>
        <p className="muted">Cost modes change depth. Reports must disclose coverage differences — modes are never silently rigor-equivalent.</p>
        <Field label="Objective" id="objective" value={draft.objective} error={fields.includes("problem.objective")} onChange={(value) => setField("objective", value)} />
        <Field label="Scope" id="scope" value={draft.scope} error={fields.includes("problem.scope")} onChange={(value) => setField("scope", value)} />
        <Field label="Domain" id="domain" value={draft.domain} error={fields.includes("problem.domain")} onChange={(value) => setField("domain", value)} />
        <fieldset>
          <legend>Investigation</legend>
          <div className="checks">
            {ACTIVITIES.map((activity) => (
              <label key={activity}>
                <input
                  type="checkbox"
                  checked={draft.investigation.includes(activity)}
                  onChange={(event) => {
                    const next = event.target.checked
                      ? [...draft.investigation, activity]
                      : draft.investigation.filter((item) => item !== activity)
                    setField("investigation", next)
                  }}
                /> {activity}
              </label>
            ))}
          </div>
        </fieldset>
        <label>
          <input type="checkbox" checked={draft.recordComputation} onChange={(event) => setField("recordComputation", event.target.checked)} />
          Record an unauthenticated local-operator decision for in-process computation. This does not raise the experiment budget or enable a refused execution class.
        </label>
        <label htmlFor="assumptions">Assumptions</label>
        <textarea id="assumptions" value={draft.assumptions} onChange={(event) => setField("assumptions", event.target.value)} />
        <label htmlFor="constraints">Constraints</label>
        <textarea id="constraints" value={draft.constraints} onChange={(event) => setField("constraints", event.target.value)} />
        <h2>Idea fields</h2>
        <label htmlFor="equations">Equations</label>
        <textarea id="equations" value={draft.equations} onChange={(event) => setField("equations", event.target.value)} />
        <label htmlFor="predictions">Predictions / testable claims</label>
        <textarea id="predictions" value={draft.predictions} onChange={(event) => setField("predictions", event.target.value)} />
        <label htmlFor="failureConditions">Failure conditions</label>
        <textarea id="failureConditions" value={draft.failureConditions} onChange={(event) => setField("failureConditions", event.target.value)} />
        <h2>Gap fields</h2>
        <Field label="Claimed limitation" id="gapLimitation" value={draft.gapLimitation} error={fields.includes("problem.gap") || fields.includes("gap")} onChange={(value) => setField("gapLimitation", value)} />
        <Field label="DOI" id="gapDoi" value={draft.gapDoi} onChange={(value) => setField("gapDoi", value)} />
        <Field label="arXiv id" id="gapArxiv" value={draft.gapArxiv} onChange={(value) => setField("gapArxiv", value)} />
        <Field label="Source URL" id="gapUrl" value={draft.gapUrl} onChange={(value) => setField("gapUrl", value)} />
        {error ? <Alert failure={error} /> : null}
        <div className="actions">
          <button type="submit" disabled={pending}>{pending ? "Submitting…" : "Submit question"}</button>
          <a className="button quiet" href={`#/p/${name}`}>Back</a>
        </div>
      </form>
    </section>
  )
}

function RunLists({ name, active, history }: { name: string; active: RunStatus[]; history: HistoryRun[] }) {
  const running = active.filter((run) => run.lifecycle === "running" || run.lifecycle === null || run.state === "prepared" || run.state === "cancellation_requested")
  const attention = active.filter((run) => run.lifecycle === "paused" || run.lifecycle === "interrupted")
  const completed = history.filter((run) => run.lifecycle === "completed")
  const stopped = history.filter((run) => run.lifecycle === "limited" || run.lifecycle === "failed" || run.lifecycle === "rejected")
  const empty = running.length + attention.length + completed.length + stopped.length === 0
  return (
    <div className="panel">
      <h2>Runs</h2>
      {empty ? <p>No research runs yet.</p> : null}
      <RunGroup title="Running" empty="No run is in progress." runs={running} />
      <RunGroup title="Needs attention" empty="No paused or interrupted run." runs={attention} />
      <RunGroup title="Completed" empty="No completed run is stored." runs={completed} />
      <RunGroup title="Stopped" empty="No limited, failed, or rejected run is stored." runs={stopped} />
    </div>
  )

  function RunGroup({ title, empty: emptyLabel, runs }: { title: string; empty: string; runs: Array<RunStatus | HistoryRun> }) {
    return (
      <section>
        <h3>{title}</h3>
        {runs.length === 0 ? <p className="muted">{emptyLabel}</p> : null}
        <ul>
          {runs.map((run) => (
            <li key={`${title}-${run.run_id}`}>
              <a href={`#/p/${name}/run/${run.run_id}`}>{run.run_id}</a>
              {" · "}
              <a href={`#/p/${name}/lab/run/${run.run_id}`}>lab</a>
              {"question" in run && run.question ? <span> · {run.question}</span> : null}
              {" · "}
              <span className={`badge ${badgeClass(run)}`}>{runLabel(run)}</span>
              {run.stop_reason ? <span className="muted"> · {run.stop_reason}</span> : null}
            </li>
          ))}
        </ul>
      </section>
    )
  }
}

export function runLabel(run: Pick<RunStatus, "state" | "lifecycle">): string {
  if (run.state === "cancelled" && run.lifecycle === "limited") return "cancelled"
  return run.lifecycle ?? run.state
}

export function badgeClass(run: Pick<RunStatus, "state" | "lifecycle">): string {
  if (run.state === "cancelled") return "limited"
  return run.lifecycle ?? "running"
}

export function Alert({ failure, onRetry }: { failure: ApiFailure; onRetry?: () => void }) {
  return (
    <div className="alert" role="alert">
      <p>{failure.message}</p>
      {failure.fields.length > 0 ? <p>Fields: {failure.fields.join(", ")}</p> : null}
      {onRetry ? <button type="button" className="quiet" onClick={onRetry}>Retry</button> : null}
    </div>
  )
}

function Field({ label, id, value, error = false, onChange }: { label: string; id: string; value: string; error?: boolean; onChange: (value: string) => void }) {
  return (
    <>
      <label htmlFor={id}>{label}</label>
      <input id={id} value={value} aria-invalid={error} onChange={(event) => onChange(event.target.value)} />
    </>
  )
}

export function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason && "message" in reason) {
    return reason as ApiFailure
  }
  return { status: 0, code: "unavailable", message: "The local ARC process is not responding.", fields: [] }
}

export function submittedProblem(draft: ProblemDraft): Record<string, unknown> {
  return researchBody(draft).problem
}
