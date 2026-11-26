import { useState } from "react"
import {
  approveArchitectPlan,
  armArchitect,
  disarmArchitect,
  enableArchitect,
  proposeArchitectPlan,
  rejectArchitectPlan,
  terminateArchitect,
} from "../api"
import { useFleetPoll } from "../fleet"
import { Alert, asFailure } from "../views"
import {
  ArchitectPlanForm,
  DEFAULT_SEAT_INTENTS_JSON,
  parseSeatIntentsJson,
} from "./ArchitectPlanForm"
import { ArchitectPlanList } from "./ArchitectPlanList"
import { FleetOpsPanel } from "./FleetOpsPanel"
import { SynthesisList } from "./SynthesisList"

export type ArchitectDeckProps = {
  name: string
  programId: string
  programStatus?: string
  pending: string
  onPending: (value: string) => void
}

export function ArchitectDeck({
  name,
  programId,
  programStatus,
  pending,
  onPending,
}: ArchitectDeckProps) {
  const {
    architect,
    architectPlans,
    architectEvents,
    synthesis,
    error,
    refresh,
    setError,
  } = useFleetPoll()

  const [architectMandate, setArchitectMandate] = useState("")
  const [planSummary, setPlanSummary] = useState("")
  const [planPattern, setPlanPattern] = useState("independent_exploration")
  const [planIntentsJson, setPlanIntentsJson] = useState(DEFAULT_SEAT_INTENTS_JSON)

  const proposedPlans = architectPlans.filter((plan) => plan.status === "proposed")
  const executedPlans = architectPlans.filter((plan) => plan.status === "executed")
  const approvedPlans = architectPlans.filter((plan) => plan.status === "approved")
  const programActive = programStatus === "active"

  async function onEnableArchitect() {
    if (architectMandate.trim() === "") return
    onPending("architect-enable")
    setError(null)
    try {
      await enableArchitect(name, programId, { mandate: architectMandate.trim() })
      setArchitectMandate("")
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onProposePlan() {
    if (planSummary.trim() === "") return
    onPending("architect-plan")
    setError(null)
    try {
      const parsed = parseSeatIntentsJson(planIntentsJson)
      if ("error" in parsed) {
        setError(parsed.error)
        return
      }
      await proposeArchitectPlan(name, programId, {
        summary: planSummary.trim(),
        seat_intents: parsed,
        coordination_pattern: planPattern,
      })
      setPlanSummary("")
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onApprovePlan(planId: string) {
    onPending(`architect-approve-${planId}`)
    setError(null)
    try {
      await approveArchitectPlan(name, programId, planId)
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onRejectPlan(planId: string) {
    onPending(`architect-reject-${planId}`)
    setError(null)
    try {
      await rejectArchitectPlan(name, programId, planId, "operator_reject")
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onArmArchitect(planId: string) {
    const confirmed = window.confirm(
      `Arm plan ${planId}?\n\nArming authorizes this approved plan on the Architect session. It does not prepare an Attempt, issue an execution grant, or start runtime work.`,
    )
    if (!confirmed) return
    onPending("architect-arm")
    setError(null)
    try {
      await armArchitect(name, programId, { plan_id: planId })
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onDisarmArchitect() {
    onPending("architect-disarm")
    setError(null)
    try {
      await disarmArchitect(name, programId)
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onTerminateArchitect() {
    onPending("architect-terminate")
    setError(null)
    try {
      await terminateArchitect(name, programId)
      await refresh()
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  return (
    <div className="panel-section" data-testid="architect-panel">
      <h3>Research Architect</h3>
      <p className="muted">
        Coordinates seats and drafts synthesis proposals. Never marks claims Verified. Governed path:
        enable → approve plan → arm plan. Arming does not start Attempts. Plans are operator-authored only.
      </p>
      {error ? (
        <div data-testid="architect-error">
          <Alert failure={error} />
        </div>
      ) : null}
      {architect ? (
        <p data-testid="architect-status">
          <span className={`badge ${architect.enabled ? "ok" : "warn"}`}>
            {architect.enabled ? "enabled" : "off"}
          </span>{" "}
          <span className={`badge ${architect.armed ? "warn" : "muted"}`}>
            {architect.armed ? "armed" : "disarmed"}
          </span>
          {" · round "}
          {architect.round}/{architect.max_rounds ?? "?"}
          {architect.termination_reason ? ` · ${architect.termination_reason}` : ""}
        </p>
      ) : (
        <p className="muted" data-testid="architect-status-missing">
          Architect session not loaded.
        </p>
      )}

      {!architect?.enabled ? (
        <div className="actions" data-testid="architect-enable-form">
          <label className="sr-only" htmlFor="architect-mandate">
            Architect mandate
          </label>
          <input
            id="architect-mandate"
            value={architectMandate}
            onChange={(event) => setArchitectMandate(event.target.value)}
            placeholder="Architect mandate"
          />
          <button
            type="button"
            disabled={pending !== "" || architectMandate.trim() === ""}
            onClick={() => void onEnableArchitect()}
            data-testid="architect-enable"
          >
            Enable Architect
          </button>
        </div>
      ) : (
        <div className="actions">
          <button
            type="button"
            className="quiet"
            disabled={pending !== ""}
            onClick={() => void onDisarmArchitect()}
            data-testid="architect-disarm"
          >
            Disarm
          </button>
          <button
            type="button"
            className="quiet"
            disabled={pending !== ""}
            onClick={() => void onTerminateArchitect()}
            data-testid="architect-terminate"
          >
            Terminate
          </button>
        </div>
      )}

      {architect?.enabled && !architect.termination_reason ? (
        <ArchitectPlanForm
          planSummary={planSummary}
          planPattern={planPattern}
          planIntentsJson={planIntentsJson}
          disabled={pending !== ""}
          onPlanSummary={setPlanSummary}
          onPlanPattern={setPlanPattern}
          onPlanIntentsJson={setPlanIntentsJson}
          onPropose={() => void onProposePlan()}
        />
      ) : null}

      <ArchitectPlanList
        proposed={proposedPlans}
        approved={approvedPlans}
        programActive={programActive}
        pending={pending}
        onApprove={(planId) => void onApprovePlan(planId)}
        onReject={(planId) => void onRejectPlan(planId)}
        onArm={(planId) => void onArmArchitect(planId)}
      />

      <FleetOpsPanel
        name={name}
        programId={programId}
        executedPlans={executedPlans}
        pending={pending}
        onPending={onPending}
        onRefresh={refresh}
        onError={(reason) => setError(asFailure(reason))}
      />

      <SynthesisList items={synthesis} />

      {architectEvents.length > 0 ? (
        <ul data-testid="architect-event-feed" className="event-feed" role="list">
          {architectEvents.map((event) => (
            <li key={event.event_id}>
              <code>{event.event_type}</code>
              {event.created_at ? ` · ${event.created_at}` : ""}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}