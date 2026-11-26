import type { AttemptRef, AttemptStatus, LineageBranch, RunEvent, RunStatus } from "./types"
import { ACTIVE_ATTEMPT_STATUSES, TERMINAL_ATTEMPT_STATUSES } from "./types"
import { badgeClass, runLabel } from "./views"
import { deliveryBadge, summarizeLiveOps } from "./liveOps"
import { fleetContextForAttemptOpen, LabEntryChip, readFleetContextFromHash } from "./labBridge"
import { labHref } from "./routes"
import { Icon, NavIcons } from "./icons"
import { ClaimsPanel } from "./integrity"
import { ProgramOperator } from "./programOperator"
import { ResultsPanel } from "./research/results"
import { ResearchCyclePanel } from "./research/cycle"

const RAIL_COLLAPSED_KEY = "arc.chat.railCollapsed"

export function readContextRailCollapsed(): boolean | null {
  try {
    const value = localStorage.getItem(RAIL_COLLAPSED_KEY)
    if (value === "1") return true
    if (value === "0") return false
  } catch {
    
  }
  return null
}

export function persistContextRailCollapsed(collapsed: boolean) {
  try {
    localStorage.setItem(RAIL_COLLAPSED_KEY, collapsed ? "1" : "0")
  } catch {
    
  }
}

type ContextRailProps = {
  name: string
  conversationId?: string
  runId: string | null
  collapsed: boolean
  onToggle: () => void
  status: RunStatus | null
  events: RunEvent[]
  artifacts: Record<string, unknown> | null
  stored: { artifact_id: string; kind: string; media_type: string }[]
  connection: string
  branches: LineageBranch[]
  controlPending: string
  canControlRun: (status: RunStatus) => boolean
  pendingApprovals: (events: RunEvent[]) => { action_id: string; action_type: string }[]
  onPause: () => void
  onResume: () => void
  onCancel: () => void
  onBranch: () => void
  onApprove: () => void
  
  attempt?: AttemptStatus | null
  attemptPending?: string
  onCancelAttempt?: () => void
  onRetryAttempt?: () => void
  
  programId?: string | null
  selectedSeatId?: string | null
  conversationProgramId?: string | null
  onOpenProgram?: (programId: string) => void
  onProgramLinked?: (programId: string) => void
  onSelectSeat?: (seatId: string | null) => void
  onFocusAttempt?: (ref: AttemptRef) => void
  showProgramOperator?: boolean
}

export function ContextRail({
  name,
  conversationId,
  runId,
  collapsed,
  onToggle,
  status,
  events,
  artifacts,
  stored,
  connection,
  branches,
  controlPending,
  canControlRun,
  pendingApprovals,
  onPause,
  onResume,
  onCancel,
  onBranch,
  onApprove,
  attempt = null,
  attemptPending = "",
  onCancelAttempt,
  onRetryAttempt,
  programId = null,
  selectedSeatId = null,
  conversationProgramId = null,
  onOpenProgram,
  onProgramLinked,
  onSelectSeat,
  onFocusAttempt,
  showProgramOperator = false,
}: ContextRailProps) {
  return (
    <aside
      className={`chat-context-rail${collapsed ? " chat-context-rail-collapsed" : ""}`}
      data-testid="chat-context-rail"
      aria-label="Run and attempt context"
    >
      <button
        type="button"
        className="icon-button chat-rail-toggle"
        onClick={onToggle}
        aria-label={collapsed ? "Expand context panel" : "Collapse context panel"}
        aria-expanded={!collapsed}
        title={collapsed ? "Expand context" : "Collapse context"}
      >
        <Icon icon={collapsed ? NavIcons.panelOpen : NavIcons.panelClose} aria-hidden />
      </button>
      {collapsed ? null : (
        <div className="chat-context-rail-body">
          {showProgramOperator && onOpenProgram && onSelectSeat && onFocusAttempt ? (
            <ProgramOperator
              name={name}
              programId={programId}
              selectedSeatId={selectedSeatId}
              conversationId={conversationId}
              conversationProgramId={conversationProgramId}
              onOpenProgram={onOpenProgram}
              onProgramLinked={onProgramLinked}
              onSelectSeat={onSelectSeat}
              onFocusAttempt={onFocusAttempt}
            />
          ) : null}
          {showProgramOperator && programId ? (
            <ResultsPanel name={name} programId={programId} />
          ) : null}
          {showProgramOperator && programId ? (
            <ResearchCyclePanel name={name} programId={programId} />
          ) : null}
          {showProgramOperator ? (
            <ClaimsPanel name={name} programId={programId ?? null} />
          ) : null}
          {attempt ? (
            <div className="panel" data-testid="attempt-status-panel">
              <h2>Task Attempt</h2>
              <p className="muted">
                One try of a Task. Distinct from the Research Run mechanism below
                {attempt.run_id ? ` (linked run ${attempt.run_id})` : ""}.
              </p>
              <p>
                <code data-testid="attempt-id">{attempt.attempt_id}</code>
                {" "}
                <span className={`badge ${attemptBadgeClass(attempt.status)}`} data-testid="attempt-status">
                  {attempt.status}
                </span>
              </p>
              <p className="muted">
                Attempt #{attempt.attempt_number}
                {attempt.retry_of ? ` · retry of ${attempt.retry_of}` : ""}
                {" · "}
                {attempt.execution_kind}
              </p>
              {attempt.seat_id ? (
                <p className="muted" data-testid="attempt-seat-label">
                  Seat <code>{attempt.seat_id}</code>
                </p>
              ) : null}
              {attempt.error ? (
                <p className="muted" data-testid="attempt-error">
                  {attempt.error.code}: {attempt.error.message}
                </p>
              ) : null}
              <LabEntryChip
                project={name}
                mode="to-lab"
                className="button"
                attempt={attempt}
                conversationId={conversationId}
                fleetContext={fleetContextForAttemptOpen({
                  programId: programId ?? attempt.program_id,
                  seatId: attempt.seat_id ?? selectedSeatId,
                  attempt,
                  conversationId,
                  hashContext: readFleetContextFromHash(),
                })}
              />
              <div className="actions">
                {ACTIVE_ATTEMPT_STATUSES.has(attempt.status) && onCancelAttempt ? (
                  <button
                    type="button"
                    className="quiet"
                    disabled={attemptPending !== ""}
                    onClick={onCancelAttempt}
                    data-testid="attempt-cancel"
                  >
                    {attemptPending === "cancel" ? "Cancelling…" : "Cancel attempt"}
                  </button>
                ) : null}
                {TERMINAL_ATTEMPT_STATUSES.has(attempt.status) && onRetryAttempt ? (
                  <button
                    type="button"
                    className="quiet"
                    disabled={attemptPending !== ""}
                    onClick={onRetryAttempt}
                    data-testid="attempt-retry"
                  >
                    {attemptPending === "retry" ? "Retrying…" : "Retry attempt"}
                  </button>
                ) : null}
              </div>
            </div>
          ) : null}
          <div className="panel">
            <h2>Research Run</h2>
            <p className="muted">Graph execution for this chat turn — not an Attempt id.</p>
            {!runId ? (
              <p className="muted">
                No run linked yet. Send a message to start an investigation — activity and controls appear here when ARC begins a run.
              </p>
            ) : null}
            {runId && status ? (
              <>
                <p>
                  <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}`}>{runId}</a>
                  {" "}
                  <span className={`badge ${badgeClass(status)}`}>{runLabel(status)}</span>
                </p>
                <p>
                  <a className="button" href={labHref(name, runId, conversationId)}>
                    Open laboratory
                  </a>
                </p>
                <p className="muted">{connection || "Waiting for stored events…"}</p>
                <p className="muted">Stage {status.stage || "—"} · {status.stop_reason || "in progress"}</p>
                <LiveOpsPanel events={events} />
                <div className="actions">
                  {canControlRun(status) ? (
                    <button type="button" className="quiet" disabled={controlPending !== ""} onClick={onPause}>
                      {controlPending === "pause" ? "Pausing…" : "Pause"}
                    </button>
                  ) : null}
                  {status.recoverable && status.checkpoint_id ? (
                    <button type="button" className="quiet" disabled={controlPending !== ""} onClick={onResume}>
                      {controlPending === "resume" ? "Resuming…" : "Resume"}
                    </button>
                  ) : null}
                  {canControlRun(status) ? (
                    <button type="button" className="quiet" disabled={controlPending !== ""} onClick={onCancel}>
                      {controlPending === "cancel" ? "Cancelling…" : "Cancel"}
                    </button>
                  ) : null}
                  <button type="button" className="quiet" disabled={controlPending !== "" || !runId} onClick={onBranch}>
                    {controlPending === "branch" ? "Branching…" : "Branch"}
                  </button>
                  {pendingApprovals(events).length > 0 ? (
                    <button type="button" className="quiet" disabled={controlPending !== ""} onClick={onApprove}>
                      {controlPending === "approve" ? "Approving…" : "Approve"}
                    </button>
                  ) : null}
                </div>
                <ul className="event-snip">
                  {events.slice(-8).map((event) => (
                    <li key={event.event_id}>
                      <span className={`badge ${deliveryBadge(event.delivery)}`}>{deliveryBadge(event.delivery)}</span>
                      {" "}
                      <code>{event.event_type}</code> {event.stage || event.operation || ""}
                      {event.ops?.query ? ` · ${event.ops.query}` : ""}
                    </li>
                  ))}
                </ul>
                <p className="muted">Events are stored run telemetry — not fabricated live experiments.</p>
                {(branches || []).length > 0 ? (
                  <>
                    <h3>Lineage</h3>
                    <ul className="event-snip">
                      {(branches || []).slice(-6).map((branch) => (
                        <li key={branch.branch_id}>
                          <code>{branch.branch_id}</code>
                          {branch.parent_id ? ` ← ${branch.parent_id}` : ""}
                          {" "}{branch.label}
                        </li>
                      ))}
                    </ul>
                  </>
                ) : null}
              </>
            ) : runId ? (
              <p className="muted">Loading run status…</p>
            ) : null}
          </div>
          <div className="panel">
            <h2>Artifacts</h2>
            {!runId ? (
              <p className="muted">Reports and stored artifacts land here once a run is active.</p>
            ) : null}
            {runId ? (
              <>
                <p><a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}/report`}>Open report</a></p>
                {artifacts ? (
                  <ul>
                    {Object.keys(artifacts).slice(0, 12).map((key) => (
                      <li key={key}><code>{key}</code></li>
                    ))}
                  </ul>
                ) : null}
                {(stored || []).length > 0 ? (
                  <ul>
                    {(stored || []).map((item) => (
                      <li key={item.artifact_id}>
                        <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(runId)}/stored/${encodeURIComponent(item.artifact_id)}`}>
                          {item.kind} · {item.artifact_id}
                        </a>
                      </li>
                    ))}
                  </ul>
                ) : <p className="muted">No stored artifacts yet.</p>}
              </>
            ) : null}
          </div>
        </div>
      )}
    </aside>
  )
}

function attemptBadgeClass(status: string): string {
  if (status === "completed") return "ok"
  if (status === "failed" || status === "interrupted") return "danger"
  if (status === "cancelled" || status === "cancel_requested") return "warn"
  if (status === "running" || status === "starting") return "info"
  return "muted"
}

function LiveOpsPanel({ events }: { events: RunEvent[] }) {
  const summary = summarizeLiveOps(events)
  if (events.length === 0) return null
  return (
    <div className="live-ops">
      {summary.subquestion ? <p className="muted">Subquestion {summary.subquestion}</p> : null}
      {summary.queries.length > 0 ? <p className="muted">Queries {summary.queries.join(" · ")}</p> : null}
      {summary.sources.length > 0 ? <p className="muted">Sources {summary.sources.join(" · ")}</p> : null}
      {summary.blockers.length > 0 ? <p className="muted">Blockers {summary.blockers.join(" · ")}</p> : null}
      {(summary.totalTokens > 0 || summary.inputTokens > 0 || summary.outputTokens > 0) ? (
        <p className="muted">
          Tokens in {summary.inputTokens} / out {summary.outputTokens} / total {summary.totalTokens}
          {summary.spendUsd ? ` · ~$${summary.spendUsd}` : ""}
        </p>
      ) : (
        <p className="muted">Token burn appears when Usage is reported on model calls.</p>
      )}
      {summary.tokensByStage.length > 0 ? (
        <ul className="event-snip">
          {summary.tokensByStage.map((row) => (
            <li key={row.stage}>
              <code>{row.stage}</code> in {row.inputTokens} / out {row.outputTokens} / Σ {row.totalTokens}
            </li>
          ))}
        </ul>
      ) : null}
      {summary.experimentNote ? <p className="muted">{summary.experimentNote}</p> : null}
    </div>
  )
}