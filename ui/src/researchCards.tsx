import type { ConversationMessage } from "./types"
import { labHref } from "./routes"
import {
  executionResultsPresentationKey,
  planLifecycleBadgeClass,
  planLifecycleFootnote,
  planLifecycleLabel,
} from "./research/results"

export type ResearchCardKind =
  | "architect"
  | "clarification"
  | "plan"
  | "invent"
  | "gate"
  | "execution_results"
  | "prose"

export { executionResultsPresentationKey, shouldSkipDuplicateExecutionResultsMessage } from "./research/results"

type PlanStep = { title?: string; kind?: string; source?: string; risk_tier?: string }

export function classifyMessage(message: ConversationMessage): ResearchCardKind {
  const meta = message.metadata || {}
  if (executionResultsPresentationKey(meta as Record<string, unknown>)) {
    return "execution_results"
  }
  if (meta.c1 && (meta.plan_id || meta.architect_proposal || meta.intent === "research_plan_request" || meta.intent === "plan_refinement")) {
    return "architect"
  }
  if (meta.c1 && (meta.intent === "clarification_required" || meta.status === "clarification_required")) {
    return "clarification"
  }
  if (meta.c1 && (meta.intent === "unsupported_action" || meta.status === "blocked")) {
    return "gate"
  }
  if (meta.c1 && meta.intent === "research_exploration") {
    return "prose"
  }
  if (meta.invent_proposal || meta.proposal_id || meta.lab_plan) return "invent"
  if (meta.gate || meta.approval_required || meta.policy_refused) return "gate"
  if (meta.formalisation || meta.entry_mode || meta.abstentions) return "plan"
  if (message.role === "assistant" && /\b(plan|investigate|literature|gap-driven|idea-driven)\b/i.test(message.text)) {
    return "plan"
  }
  return "prose"
}

export function MessageBody({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project?: string
  conversationId?: string
}) {
  const kind = classifyMessage(message)
  if (kind === "execution_results") {
    return <CoordinatorExecutionResultsCard message={message} />
  }
  if (kind === "architect") {
    return <ArchitectProposalCard message={message} project={project} conversationId={conversationId} />
  }
  if (kind === "clarification") {
    return <ClarificationCard message={message} />
  }
  if (kind === "plan") return <ResearchPlanCard message={message} project={project} conversationId={conversationId} />
  if (kind === "invent") return <InventProposalCard message={message} project={project} conversationId={conversationId} />
  if (kind === "gate") return <GateCard message={message} project={project} conversationId={conversationId} />
  return (
    <>
      <p>{message.text}</p>
      <ExecutionLinkChip project={project} runId={stringMeta(message.metadata, "run_id")} conversationId={conversationId} />
    </>
  )
}

export function ClarificationCard({ message }: { message: ConversationMessage }) {
  return (
    <article className="research-card research-card-clarification" data-testid="c1-clarification-card">
      <header className="research-card-header">
        <h3>Clarification needed</h3>
        <span className="badge badge-pending">awaiting input</span>
      </header>
      <p>{message.text}</p>
    </article>
  )
}

export function ArchitectProposalCard({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project?: string
  conversationId?: string
}) {
  const meta = message.metadata || {}
  const objective = asRecord(meta.objective)
  const proposal = asRecord(meta.architect_proposal)
  const planId = stringMeta(meta, "plan_id") || stringMeta(proposal, "plan_id")
  const planStatus = stringMeta(meta, "plan_status") || "proposed"
  const lifecycleLabel = planLifecycleLabel(planStatus)
  const lifecycleClass = planLifecycleBadgeClass(planStatus)
  const lifecycleNote = planLifecycleFootnote(planStatus)
  const decision = stringMeta(meta, "decision")
  const revisionOf = stringMeta(meta, "revision_of")
  const programId = stringMeta(meta, "program_id")
  const normalized =
    stringMeta(objective, "normalized_objective")
    || (asRecord(objective?.fields)?.normalized_objective
      ? stringMeta(asRecord(asRecord(objective?.fields)?.normalized_objective), "value")
      : "")
  const original = stringMeta(objective, "original_objective")
  const studioHref =
    project && programId && planId
      ? `#/p/${encodeURIComponent(project)}/studio/architect?program=${encodeURIComponent(programId)}&plan=${encodeURIComponent(planId)}${
          conversationId ? `&conversation=${encodeURIComponent(conversationId)}` : ""
        }`
      : project && programId
        ? `#/p/${encodeURIComponent(project)}/studio/architect?program=${encodeURIComponent(programId)}`
        : undefined

  return (
    <article className="research-card research-card-architect" data-testid="c1-proposal-card">
      <header className="research-card-header">
        <h3>Architect proposal</h3>
        <span className={`badge ${lifecycleClass}`} data-testid="plan-lifecycle-badge">
          {lifecycleLabel}
        </span>
      </header>
      <p>{message.text}</p>
      {lifecycleNote ? <p className="muted research-card-note">{lifecycleNote}</p> : null}
      <dl className="research-card-meta">
        {normalized ? (
          <>
            <dt>Objective</dt>
            <dd>{normalized}</dd>
          </>
        ) : null}
        {original && original !== normalized ? (
          <>
            <dt>As stated</dt>
            <dd className="muted">{original}</dd>
          </>
        ) : null}
        {planId ? (
          <>
            <dt>Plan</dt>
            <dd><code>{planId}</code></dd>
          </>
        ) : null}
        {revisionOf ? (
          <>
            <dt>Revision of</dt>
            <dd><code>{revisionOf}</code></dd>
          </>
        ) : null}
        {decision ? (
          <>
            <dt>Decision</dt>
            <dd><code>{decision}</code></dd>
          </>
        ) : null}
      </dl>
      <p className="muted research-card-note">
        Proposal remains proposed until separately approved and armed.
        Conversation cannot execute Attempts or issue grants.
      </p>
      {studioHref ? (
        <div className="actions">
          <a className="button quiet" href={studioHref} data-testid="c1-open-proposal">
            Open in Architect workspace
          </a>
        </div>
      ) : null}
    </article>
  )
}

export function ResearchPlanCard({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project?: string
  conversationId?: string
}) {
  const meta = message.metadata || {}
  const formalisation = asRecord(meta.formalisation)
  const abstentions = Array.isArray(meta.abstentions) ? meta.abstentions : []
  const entryMode = stringMeta(meta, "entry_mode") || stringMeta(formalisation, "entry_mode")
  const domain = stringMeta(formalisation, "domain")
  const runId = stringMeta(meta, "run_id")
  const steps = extractPlanSteps(formalisation)

  return (
    <article className="research-card research-card-plan" data-testid="research-plan-card">
      <header className="research-card-header">
        <h3>Research plan</h3>
        <span className="badge">generate framing</span>
      </header>
      <p>{message.text}</p>
      <dl className="research-card-meta">
        {entryMode ? (
          <>
            <dt>Entry</dt>
            <dd><code>{entryMode}</code></dd>
          </>
        ) : null}
        {domain ? (
          <>
            <dt>Domain</dt>
            <dd>{domain}</dd>
          </>
        ) : null}
      </dl>
      {steps.length > 0 ? (
        <ol className="research-card-steps">
          {steps.map((step, index) => (
            <li key={`${step.title || "step"}-${index}`}>
              {step.title || step.kind || `Step ${index + 1}`}
              {step.source ? <span className="muted"> · {step.source}</span> : null}
            </li>
          ))}
        </ol>
      ) : (
        <p className="muted">Framing only — this is not an execution grant.</p>
      )}
      {abstentions.length > 0 ? (
        <ul className="research-card-notes">
          {abstentions.slice(0, 4).map((item, index) => (
            <li key={index} className="muted">{formatAbstention(item)}</li>
          ))}
        </ul>
      ) : null}
      <ExecutionLinkChip project={project} runId={runId} conversationId={conversationId} />
    </article>
  )
}

export function InventProposalCard({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project?: string
  conversationId?: string
}) {
  const meta = message.metadata || {}
  const proposal = asRecord(meta.invent_proposal) || asRecord(meta.summary) || meta
  const honesty = arrayOfStrings(proposal.honesty || meta.honesty)
  const steps = extractPlanSteps(asRecord(proposal.lab_plan) || proposal)
  const proposalId = stringMeta(proposal, "proposal_id") || stringMeta(meta, "proposal_id")
  const runId = stringMeta(meta, "run_id") || stringMeta(proposal, "run_id")

  return (
    <article className="research-card research-card-invent" data-testid="invent-proposal-card">
      <header className="research-card-header">
        <h3>Invent proposal</h3>
        <span className="badge">generate ≠ run</span>
      </header>
      <p>{message.text}</p>
      {proposalId ? <p className="muted">Proposal <code>{proposalId}</code></p> : null}
      {steps.length > 0 ? (
        <ol className="research-card-steps">
          {steps.map((step, index) => (
            <li key={`${step.title || "invent"}-${index}`}>
              {step.title || step.kind || `Step ${index + 1}`}
              {step.risk_tier ? <span className="muted"> · {step.risk_tier}</span> : null}
            </li>
          ))}
        </ol>
      ) : null}
      <ul className="research-card-notes">
        {(honesty.length > 0 ? honesty : [
          "Generate ≠ run: proposing a plan does not execute invented code.",
          "Sandbox success is not discovery.",
        ]).map((line) => (
          <li key={line} className="muted">{line}</li>
        ))}
      </ul>
      <ExecutionLinkChip project={project} runId={runId} conversationId={conversationId} label="Review in laboratory" />
    </article>
  )
}

export function GateCard({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project?: string
  conversationId?: string
}) {
  const meta = message.metadata || {}
  const runId = stringMeta(meta, "run_id")
  const reason = stringMeta(meta, "policy_refused") || stringMeta(meta, "gate") || "Awaiting an explicit grant or approval."

  return (
    <article className="research-card research-card-gate" data-testid="gate-card">
      <header className="research-card-header">
        <h3>Execution gate</h3>
        <span className="badge">approval required</span>
      </header>
      <p>{message.text}</p>
      <p className="muted">{reason}</p>
      <ExecutionLinkChip project={project} runId={runId} conversationId={conversationId} label="Open gate in laboratory" />
    </article>
  )
}

export function CoordinatorExecutionResultsCard({ message }: { message: ConversationMessage }) {
  const meta = message.metadata || {}
  const synthesis = asRecord(meta.architect_synthesis) || asRecord(meta.synthesis)
  const summary = stringMeta(synthesis, "summary") || stringMeta(meta, "summary") || message.text
  const uncertainty = stringMeta(synthesis, "uncertainty") || stringMeta(meta, "uncertainty")
  const fleetOutcome = stringMeta(synthesis, "fleet_outcome") || stringMeta(meta, "fleet_outcome")
  const planId = stringMeta(meta, "plan_id") || stringMeta(synthesis, "plan_id")
  const opKey = executionResultsPresentationKey(meta as Record<string, unknown>)

  return (
    <article className="research-card research-card-architect" data-testid="c1-execution-results-card">
      <header className="research-card-header">
        <h3>Execution-results draft</h3>
        <span className="badge muted">coordinator synthesis</span>
        {fleetOutcome ? <span className="badge warn">{fleetOutcome}</span> : null}
      </header>
      <p>{summary}</p>
      {uncertainty ? <p className="muted">{uncertainty}</p> : null}
      <dl className="research-card-meta">
        {planId ? (
          <>
            <dt>Plan</dt>
            <dd><code>{planId}</code></dd>
          </>
        ) : null}
        {opKey ? (
          <>
            <dt>Persisted op</dt>
            <dd><code>{opKey}</code></dd>
          </>
        ) : null}
      </dl>
      <p className="muted research-card-note">
        Coordinator synthesis after terminal Attempts. verified:false — not F4 Verified. Operational fleet outcome
        is not scientific success.
      </p>
    </article>
  )
}

export function ExecutionLinkChip({
  project,
  runId,
  conversationId,
  label = "Open laboratory",
}: {
  project?: string
  runId?: string | null
  conversationId?: string
  label?: string
}) {
  if (!project || !runId) return null
  return (
    <p className="execution-link">
      <a className="button quiet" href={labHref(project, runId, conversationId)}>
        {label}
      </a>
    </p>
  )
}

function extractPlanSteps(source: Record<string, unknown> | null): PlanStep[] {
  if (!source) return []
  const steps = source.steps
  if (!Array.isArray(steps)) return []
  return steps
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object")
    .map((item) => ({
      title: typeof item.title === "string" ? item.title : undefined,
      kind: typeof item.kind === "string" ? item.kind : undefined,
      source: typeof item.source === "string" ? item.source : undefined,
      risk_tier: typeof item.risk_tier === "string" ? item.risk_tier : undefined,
    }))
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null
}

function stringMeta(source: Record<string, unknown> | null | undefined, key: string): string | null {
  if (!source) return null
  const value = source[key]
  return typeof value === "string" && value.trim() ? value : null
}

function arrayOfStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is string => typeof item === "string" && item.trim() !== "")
}

function formatAbstention(item: unknown): string {
  if (!item || typeof item !== "object") return String(item)
  const record = item as Record<string, unknown>
  return String(record.message || record.code || record.field || "More detail needed")
}
