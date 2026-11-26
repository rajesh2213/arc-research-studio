import type { ArchitectPlan } from "../types"

export type ArchitectPlanListProps = {
  proposed: ArchitectPlan[]
  approved: ArchitectPlan[]
  programActive: boolean
  pending: string
  onApprove: (planId: string) => void
  onReject: (planId: string) => void
  onArm: (planId: string) => void
}

export function ArchitectPlanList({
  proposed,
  approved,
  programActive,
  pending,
  onApprove,
  onReject,
  onArm,
}: ArchitectPlanListProps) {
  return (
    <>
      {proposed.length > 0 ? (
        <ul data-testid="architect-proposed-plans" role="list">
          {proposed.map((plan) => (
            <li key={plan.plan_id}>
              <code>{plan.plan_id}</code> — {plan.summary}
              <div className="actions">
                <button
                  type="button"
                  disabled={pending !== ""}
                  onClick={() => onApprove(plan.plan_id)}
                  data-testid={`architect-approve-${plan.plan_id}`}
                >
                  Approve
                </button>
                <button
                  type="button"
                  className="quiet"
                  disabled={pending !== ""}
                  onClick={() => onReject(plan.plan_id)}
                  data-testid={`architect-reject-${plan.plan_id}`}
                >
                  Reject
                </button>
              </div>
            </li>
          ))}
        </ul>
      ) : null}

      {approved.length > 0 ? (
        <ul data-testid="architect-approved-plans" role="list">
          {approved.map((plan) => {
            const armBlocked = pending !== "" || !programActive
            const armReason = !programActive
              ? "Program must be active before arming"
              : pending !== ""
                ? "Another Architect action is in progress"
                : "Arm this approved plan. Arming does not start an Attempt or execute research."
            return (
              <li key={plan.plan_id}>
                <code>{plan.plan_id}</code> — approved
                <div className="actions">
                  <button
                    type="button"
                    disabled={armBlocked}
                    title={armReason}
                    aria-label={`Arm plan ${plan.plan_id}`}
                    onClick={() => onArm(plan.plan_id)}
                    data-testid={`architect-arm-${plan.plan_id}`}
                  >
                    Arm plan
                  </button>
                </div>
                <p className="muted research-card-note">
                  Arming authorizes the approved plan only. It does not prepare an Attempt, issue an
                  execution grant, or start runtime work.
                </p>
              </li>
            )
          })}
        </ul>
      ) : null}
    </>
  )
}