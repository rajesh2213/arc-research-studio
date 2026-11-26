export function SteeringToolbar({
  pending,
  hasAsyncJob,
  onAdvance,
  onApprove,
  onSkip,
  onPauseSession,
  onDrainJobs,
  onKillJob,
  onReviseTail,
  onPauseRun,
  onResumeRun,
  onCancelRun,
  onIntervene,
}: {
  pending: boolean
  hasAsyncJob: boolean
  onAdvance: () => void
  onApprove: () => void
  onSkip: () => void
  onPauseSession: () => void
  onDrainJobs: () => void
  onKillJob: () => void
  onReviseTail: () => void
  onPauseRun?: () => void
  onResumeRun?: () => void
  onCancelRun?: () => void
  onIntervene?: () => void
}) {
  return (
    <div className="steering-toolbar" data-testid="steering-toolbar">
      <div className="steering-group">
        <p className="steering-label">Immediate</p>
        <div className="actions">
          <button type="button" className="quiet" onClick={onPauseSession} disabled={pending}>
            Pause session
          </button>
          <button type="button" className="quiet" onClick={onKillJob} disabled={pending || !hasAsyncJob}>
            Kill job
          </button>
          <button type="button" className="quiet" onClick={onDrainJobs} disabled={pending}>
            Drain jobs
          </button>
          {onPauseRun ? (
            <button type="button" className="quiet" onClick={onPauseRun} disabled={pending}>
              Pause run
            </button>
          ) : null}
          {onResumeRun ? (
            <button type="button" className="quiet" onClick={onResumeRun} disabled={pending}>
              Resume run
            </button>
          ) : null}
          {onCancelRun ? (
            <button type="button" className="quiet" onClick={onCancelRun} disabled={pending}>
              Cancel run
            </button>
          ) : null}
        </div>
      </div>
      <div className="steering-group">
        <p className="steering-label">Approval-gated</p>
        <div className="actions">
          <button type="button" onClick={onAdvance} disabled={pending}>
            {pending ? "Working…" : "Run next step"}
          </button>
          <button type="button" className="quiet" onClick={onApprove} disabled={pending}>
            Approve step
          </button>
          <button type="button" className="quiet" onClick={onSkip} disabled={pending}>
            Skip step
          </button>
          <button type="button" className="quiet" onClick={onReviseTail} disabled={pending}>
            Revise tail
          </button>
          {onIntervene ? (
            <button type="button" className="quiet" onClick={onIntervene} disabled={pending}>
              Revise hypothesis
            </button>
          ) : null}
        </div>
      </div>
    </div>
  )
}
