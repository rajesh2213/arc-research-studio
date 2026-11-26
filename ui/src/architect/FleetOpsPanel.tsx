import { useState } from "react"
import {
  issueAttemptGrant,
  prepareArchitectFleet,
  refreshArchitectExecutionResults,
  startAttempt,
} from "../api"
import type { ArchitectPlan, AttemptStatus } from "../types"
import { asFailure } from "../views"

export type FleetOpsPanelProps = {
  name: string
  programId: string
  executedPlans: ArchitectPlan[]
  pending: string
  onPending: (value: string) => void
  onRefresh: () => Promise<void> | void
  onError: (reason: unknown) => void
}

export function FleetOpsPanel({
  name,
  programId,
  executedPlans,
  pending,
  onPending,
  onRefresh,
  onError,
}: FleetOpsPanelProps) {
  const [note, setNote] = useState("")

  if (executedPlans.length === 0) return null

  async function onPrepareFleet(planId: string) {
    onPending("fleet-prepare")
    setNote("")
    try {
      const result = await prepareArchitectFleet(name, programId, planId, {
        
        fleet_idempotency_key: `fleet-prep-${planId}-${Date.now()}`,
      })
      setNote(
        result.partial
          ? `Partial prepare: ${result.prepared_count} ok, ${result.failed_count} failed.`
          : result.all_prepared
            ? `Prepared ${result.prepared_count} Attempts (queued). Grants and start remain separate.`
            : result.note || "Prepare finished.",
      )
      await onRefresh()
    } catch (reason: unknown) {
      onError(reason)
    } finally {
      onPending("")
    }
  }

  async function onAuthorizeAndStart(planId: string) {
    onPending("fleet-start")
    setNote("")
    try {
      
      const prep = await prepareArchitectFleet(name, programId, planId, {
        fleet_idempotency_key: `fleet-prep-${planId}-${Date.now()}`,
      })
      const rows = (prep.prepared || []) as Array<Record<string, unknown>>
      const outcomes: string[] = []
      for (const row of rows) {
        const attempt = row.attempt as AttemptStatus | undefined
        if (!attempt?.attempt_id || !attempt.task_id) continue
        if (attempt.status !== "queued") {
          outcomes.push(`${attempt.attempt_id}: skipped (${attempt.status})`)
          continue
        }
        const grant = await issueAttemptGrant(
          name,
          programId,
          attempt.task_id,
          attempt.attempt_id,
          { idempotency_key: `fleet-grant-${attempt.attempt_id}` },
        )
        const started = await startAttempt(
          name,
          programId,
          attempt.task_id,
          attempt.attempt_id,
          {
            grant_id: grant.grant_id,
            idempotency_key: `fleet-start-${attempt.attempt_id}`,
          },
        )
        const prov = started.metadata?.runtime_provider as
          | { provider?: string; model?: string }
          | undefined
        outcomes.push(
          `${started.attempt_id}: ${started.status}` +
            (prov ? ` · ${prov.provider || "Unknown"}/${prov.model || "Unknown"}` : ""),
        )
      }
      setNote(
        outcomes.length > 0
          ? `Started with per-Attempt grants: ${outcomes.join("; ")}`
          : "No queued Attempts to start. Prepare the fleet first.",
      )
      await refreshArchitectExecutionResults(name, programId, planId, {})
      await onRefresh()
    } catch (reason: unknown) {
      onError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  async function onRefreshResults(planId: string) {
    onPending("fleet-results")
    try {
      await refreshArchitectExecutionResults(name, programId, planId, { force: true })
      setNote("Execution-results coordinator draft refreshed (verified:false).")
      await onRefresh()
    } catch (reason: unknown) {
      onError(reason)
    } finally {
      onPending("")
    }
  }

  return (
    <div className="panel-section" data-testid="fleet-ops-panel">
      <h4>Fleet operations</h4>
      <p className="muted">
        Arm materializes seats only. Prepare queued Attempts, then issue a separate grant and start
        each Attempt. Default workspace concurrency stays 1 unless this workspace raises
        max_concurrent_runs.
      </p>
      {executedPlans.map((plan) => (
        <div key={plan.plan_id} className="actions" data-testid={`fleet-ops-${plan.plan_id}`}>
          <code>{plan.plan_id}</code>
          <button
            type="button"
            className="quiet"
            disabled={pending !== ""}
            onClick={() => void onPrepareFleet(plan.plan_id)}
            data-testid={`fleet-prepare-${plan.plan_id}`}
          >
            Prepare fleet
          </button>
          <button
            type="button"
            disabled={pending !== ""}
            onClick={() => void onAuthorizeAndStart(plan.plan_id)}
            data-testid={`fleet-start-${plan.plan_id}`}
          >
            Grant &amp; start prepared
          </button>
          <button
            type="button"
            className="quiet"
            disabled={pending !== ""}
            onClick={() => void onRefreshResults(plan.plan_id)}
            data-testid={`fleet-results-${plan.plan_id}`}
          >
            Refresh execution results
          </button>
        </div>
      ))}
      {note ? (
        <p className="muted" data-testid="fleet-ops-note">
          {note}
        </p>
      ) : null}
    </div>
  )
}
