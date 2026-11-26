import { useMemo, useState } from "react"
import { Alert } from "../../views"
import type { ProposedNextAction } from "./types"
import { useResearchCycle } from "./useResearchCycle"
import "./cycle.css"

export type ResearchCyclePanelProps = {
  name: string
  programId: string
  experimentId?: string | null
}

function formatRefs(refs: Record<string, unknown> | undefined): string | null {
  if (!refs) return null
  const hver = refs.hypothesis_version_ids
  if (Array.isArray(hver) && hver.length > 0) {
    return hver.slice(0, 3).map(String).join(", ")
  }
  const dvid = refs.design_version_id
  if (typeof dvid === "string" && dvid) return dvid
  const evid = refs.evaluation_version_id
  if (typeof evid === "string" && evid) return evid
  return null
}

function ProposalsBlock({
  actions,
  replanCount,
  nextGateOk,
  replanGateOk,
  onNextGate,
  onReplanGate,
}: {
  actions: ProposedNextAction[]
  replanCount: number
  nextGateOk: boolean
  replanGateOk: boolean
  onNextGate: (v: boolean) => void
  onReplanGate: (v: boolean) => void
}) {
  return (
    <section className="research-cycle-actions" data-testid="research-cycle-proposals">
      <h3>Proposed next actions (advisory)</h3>
      <p className="muted research-cycle-gate-note">
        Evaluation and M9 outputs are proposals only. No auto-loop, no fabricated measurements, no Verified.
      </p>
      {actions.length === 0 ? (
        <p className="muted">No proposals yet — complete measurement and evaluation first.</p>
      ) : (
        <ul className="research-cycle-action-list">
          {actions.map((action) => (
            <li key={`${action.action_id}-${action.round_id || "eval"}`}>
              <strong>{action.label || action.action_id}</strong>
              {action.rationale ? <p className="muted">{action.rationale}</p> : null}
              {action.suggested_operator_steps && action.suggested_operator_steps.length > 0 ? (
                <p className="research-cycle-refs">
                  {action.suggested_operator_steps.join(" → ")}
                </p>
              ) : null}
            </li>
          ))}
        </ul>
      )}

      <div className="research-cycle-gate" data-testid="gate-next-experiment">
        <label>
          <input
            type="checkbox"
            checked={nextGateOk}
            onChange={(e) => onNextGate(e.target.checked)}
            data-testid="gate-next-experiment-input"
          />
          <span>
            I acknowledge these proposals and will manually propose the next experiment or design
            revision (no automatic execution).
          </span>
        </label>
        {!nextGateOk ? (
          <p className="research-cycle-gate-note">Required before treating “Next experiment” as ready.</p>
        ) : (
          <p className="research-cycle-gate-note">Gate satisfied — use Experiments / Architect APIs when ready.</p>
        )}
      </div>

      {replanCount > 0 ? (
        <div className="research-cycle-gate" data-testid="gate-replan-accept">
          <label>
            <input
              type="checkbox"
              checked={replanGateOk}
              onChange={(e) => onReplanGate(e.target.checked)}
              data-testid="gate-replan-accept-input"
            />
            <span>
              I reviewed {replanCount} replan round(s) awaiting operator accept/reject — M9 will not
              auto-accept.
            </span>
          </label>
        </div>
      ) : null}
    </section>
  )
}

export function ResearchCyclePanel({ name, programId, experimentId }: ResearchCyclePanelProps) {
  const { loading, error, activeCycle, reload } = useResearchCycle(name, programId, experimentId)
  const [nextGateOk, setNextGateOk] = useState(false)
  const [replanGateOk, setReplanGateOk] = useState(false)

  const steps = useMemo(() => activeCycle?.steps ?? [], [activeCycle])
  const actions = useMemo(() => activeCycle?.proposed_next_actions ?? [], [activeCycle])
  const replanPending = activeCycle?.replan_pending_review?.length ?? 0

  if (loading) {
    return (
      <div className="panel studio-panel research-cycle-panel" data-testid="research-cycle-panel">
        <h2>Research cycle</h2>
        <p className="muted">Loading closed-loop projection…</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="panel studio-panel research-cycle-panel" data-testid="research-cycle-panel">
        <h2>Research cycle</h2>
        <Alert failure={error} onRetry={reload} />
        {error.code === "unknown_route" ? (
          <p className="muted">
            Integration lead: register <code>dispatch_research_cycle_routes</code> in{" "}
            <code>src/api/http.py</code> before M7 experiment dispatch.
          </p>
        ) : null}
      </div>
    )
  }

  if (!activeCycle) {
    return (
      <div className="panel studio-panel research-cycle-panel" data-testid="research-cycle-panel">
        <h2>Research cycle</h2>
        <p className="muted">No experiments in this program yet. Propose a hypothesis-linked experiment to begin.</p>
      </div>
    )
  }

  return (
    <div className="panel studio-panel research-cycle-panel" data-testid="research-cycle-panel">
      <header>
        <h2>Research cycle</h2>
        <p className="research-cycle-lead">
          Hypothesis → Experiment → Execution → Measurement → Evaluation → Revision proposal → Next
          experiment. Immutable design and evaluation versions; operator gates on follow-up.
        </p>
        <p className="research-cycle-refs">
          <span className="badge pending">{activeCycle.experiment_status}</span>{" "}
          <code>{activeCycle.experiment_id}</code>
          {activeCycle.design_version_id ? (
            <>
              {" "}
              design <code>{activeCycle.design_version_id}</code>
            </>
          ) : null}
          {activeCycle.hypothesis_version_ids?.length ? (
            <>
              {" "}
              hver{" "}
              {activeCycle.hypothesis_version_ids.slice(0, 2).map((id) => (
                <code key={id}>{id}</code>
              ))}
            </>
          ) : null}
        </p>
      </header>

      <div className="research-cycle-stepper" data-testid="research-cycle-stepper">
        {steps.map((step, index) => {
          const refLine = formatRefs(step.refs as Record<string, unknown> | undefined)
          const isNext = step.step_id === "next_experiment"
          const status =
            isNext && !nextGateOk && step.status === "active" ? "blocked" : step.status
          return (
            <div
              key={step.step_id}
              className="research-cycle-step"
              data-status={status}
              data-step={step.step_id}
              data-testid={`cycle-step-${step.step_id}`}
              aria-current={index === activeCycle.active_step_index ? "step" : undefined}
            >
              <div className="research-cycle-step-index">{String(index + 1).padStart(2, "0")}</div>
              <div className="research-cycle-step-body">
                <h4>
                  <span className="research-cycle-status-dot" aria-hidden />
                  {step.label}
                </h4>
                {step.detail ? <p>{step.detail}</p> : null}
                {refLine ? <p className="research-cycle-refs">{refLine}</p> : null}
                {step.blocking_reasons && step.blocking_reasons.length > 0 ? (
                  <p className="muted">{step.blocking_reasons.join("; ")}</p>
                ) : null}
              </div>
            </div>
          )
        })}
      </div>

      {activeCycle.latest_evaluation ? (
        <p className="muted" data-testid="cycle-latest-eval">
          Latest evaluation outcome: <code>{activeCycle.latest_evaluation.outcome}</code> (
          evalv <code>{activeCycle.latest_evaluation.evaluation_version_id}</code>, verified always
          false)
        </p>
      ) : null}

      <ProposalsBlock
        actions={actions}
        replanCount={replanPending}
        nextGateOk={nextGateOk}
        replanGateOk={replanGateOk}
        onNextGate={setNextGateOk}
        onReplanGate={setReplanGateOk}
      />
    </div>
  )
}