import { useEffect, useState, type FormEvent } from "react"
import {
  assignTaskToSeat,
  createAttempt,
  getAttemptOutputs,
  issueAttemptGrant,
  listAttemptEvents,
  listSeats,
  listTasks,
  startAttempt,
  type ApiFailure,
} from "../api"
import type { AttemptRef, AttemptStatus, ResearchSeat, ResearchTask, RunEvent } from "../types"
import { CONCURRENCY_ERROR_CODES, SEAT_ROLES, type SeatRole } from "../types"
import { AttemptLaboratoryLink } from "../labBridge"
import { Alert } from "../views"
import { attemptBadgeClass, primaryTaskId } from "./fleetUtils"

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}

export type SeatInspectorProps = {
  name: string
  programId: string
  seat: ResearchSeat
  tasks: ResearchTask[]
  selectedAttempt: AttemptStatus | null
  onFocusAttempt: (ref: AttemptRef) => void
  onSeatAttemptsPatch: (seatId: string, attempt: AttemptStatus | null) => void
  onTasksSeatsRefresh: (tasks: ResearchTask[], seats: ResearchSeat[]) => void
  externalError: ApiFailure | null
  onClearExternalError: () => void
}

export function SeatInspector({
  name,
  programId,
  seat,
  tasks,
  selectedAttempt,
  onFocusAttempt,
  onSeatAttemptsPatch,
  onTasksSeatsRefresh,
  externalError,
  onClearExternalError,
}: SeatInspectorProps) {
  const [assignTaskId, setAssignTaskId] = useState("")
  const [pending, setPending] = useState("")
  const [error, setError] = useState<ApiFailure | null>(null)
  const [inspectEvents, setInspectEvents] = useState<RunEvent[]>([])
  const [inspectOutputs, setInspectOutputs] = useState<{ kind: string; ref: string }[]>([])

  const displayError = error || externalError
  const unassignedTasks = tasks.filter((task) => !task.seat_id || task.seat_id === seat.seat_id)

  useEffect(() => {
    if (!selectedAttempt) {
      setInspectEvents([])
      setInspectOutputs([])
      return
    }
    const controller = new AbortController()
    listAttemptEvents(
      name,
      programId,
      selectedAttempt.task_id,
      selectedAttempt.attempt_id,
      null,
      controller.signal,
    )
      .then((batch) => {
        if (!controller.signal.aborted) setInspectEvents(batch.events || [])
      })
      .catch(() => {
        if (!controller.signal.aborted) setInspectEvents([])
      })
    getAttemptOutputs(
      name,
      programId,
      selectedAttempt.task_id,
      selectedAttempt.attempt_id,
      controller.signal,
    )
      .then((body) => {
        if (!controller.signal.aborted) setInspectOutputs(body.output_refs || [])
      })
      .catch(() => {
        if (!controller.signal.aborted) setInspectOutputs([])
      })
    return () => controller.abort()
  }, [name, programId, selectedAttempt?.attempt_id, selectedAttempt?.task_id, selectedAttempt?.status])

  async function onAssign() {
    if (!assignTaskId) return
    setPending("assign")
    setError(null)
    onClearExternalError()
    try {
      await assignTaskToSeat(name, programId, assignTaskId, seat.seat_id)
      const [nextTasks, nextSeats] = await Promise.all([
        listTasks(name, programId),
        listSeats(name, programId),
      ])
      onTasksSeatsRefresh(nextTasks, nextSeats)
      setAssignTaskId("")
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      setPending("")
    }
  }

  async function onStartExecution() {
    const taskId = primaryTaskId(seat, tasks)
    if (!taskId) {
      setError({
        status: 0,
        code: "no_assigned_task",
        message: "Assign a Task to this Seat before starting an Attempt.",
        fields: ["task_id"],
      })
      return
    }
    setPending("start")
    setError(null)
    onClearExternalError()
    try {
      
      let attempt =
        selectedAttempt && selectedAttempt.task_id === taskId && selectedAttempt.status === "queued"
          ? selectedAttempt
          : await createAttempt(name, programId, taskId, { start: false })
      if (attempt.status !== "queued") {
        throw {
          status: 409,
          code: "invalid_status_transition",
          message: `Attempt ${attempt.attempt_id} is ${attempt.status}; only queued Attempts can start.`,
          fields: ["status"],
        } satisfies ApiFailure
      }
      const grant = await issueAttemptGrant(name, programId, taskId, attempt.attempt_id, {
        idempotency_key: `ui-grant-${attempt.attempt_id}`,
        seat_id: seat.seat_id,
      })
      attempt = await startAttempt(name, programId, taskId, attempt.attempt_id, {
        grant_id: grant.grant_id,
        idempotency_key: `ui-start-${attempt.attempt_id}`,
      })
      onSeatAttemptsPatch(seat.seat_id, attempt)
      onFocusAttempt({
        programId: attempt.program_id,
        taskId: attempt.task_id,
        attemptId: attempt.attempt_id,
      })
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      setPending("")
    }
  }

  return (
    <div data-testid="seat-detail">
      <h3>Seat detail</h3>
      <p>
        <code data-testid="selected-seat-id">{seat.seat_id}</code>
        {" · "}
        {seat.role}
      </p>
      <p className="muted">{seat.mandate}</p>
      <p className="muted">
        Assigned tasks:{" "}
        {(seat.assigned_task_ids || []).length > 0 ? seat.assigned_task_ids.join(", ") : "none"}
      </p>

      <div className="actions" data-testid="seat-assign">
        <label className="sr-only" htmlFor="assign-task">
          Assign task
        </label>
        <select
          id="assign-task"
          value={assignTaskId}
          onChange={(event) => setAssignTaskId(event.target.value)}
          disabled={pending !== "" || seat.status !== "active"}
        >
          <option value="">Assign existing Task…</option>
          {unassignedTasks.map((task) => (
            <option key={task.task_id} value={task.task_id}>
              {task.title} ({task.task_id})
            </option>
          ))}
        </select>
        <button
          type="button"
          className="quiet"
          disabled={pending !== "" || !assignTaskId || seat.status !== "active"}
          onClick={() => void onAssign()}
          data-testid="seat-assign-submit"
        >
          {pending === "assign" ? "Assigning…" : "Assign task"}
        </button>
      </div>

      <div className="actions">
        <button
          type="button"
          className="quiet"
          disabled={pending !== "" || seat.status !== "active"}
          onClick={() => void onStartExecution()}
          data-testid="seat-start"
        >
          {pending === "start" ? "Starting…" : "Start attempt"}
        </button>
      </div>

      {displayError ? (
        <div data-testid="seat-inspector-error">
          <Alert failure={displayError} />
          {CONCURRENCY_ERROR_CODES.has(displayError.code) ? (
            <p className="muted" data-testid="concurrency-refuse">
              Capacity refused ({displayError.code}). Raise workspace max_concurrent_runs or wait for an
              Attempt to finish — ARC does not queue starts.
            </p>
          ) : null}
        </div>
      ) : null}

      {selectedAttempt ? (
        <div data-testid="seat-attempt-status">
          <h3>Attempt</h3>
          <p>
            <code>{selectedAttempt.attempt_id}</code>{" "}
            <span className={`badge ${attemptBadgeClass(selectedAttempt.status)}`}>
              {selectedAttempt.status}
            </span>
          </p>
          <AttemptLaboratoryLink
            project={name}
            programId={programId}
            seatId={seat.seat_id}
            attempt={selectedAttempt}
          />
          {selectedAttempt.seat_id ? (
            <p className="muted">
              Bound to seat <code>{selectedAttempt.seat_id}</code>
            </p>
          ) : null}
          {(() => {
            const prov = selectedAttempt.metadata?.runtime_provider as
              | { provider?: string; model?: string; source?: string }
              | undefined
            const provider = prov?.provider || "Unknown"
            const model = prov?.model || "Unknown"
            return (
              <p className="muted" data-testid="seat-attempt-provider">
                Provider/model: <code>{provider}</code> / <code>{model}</code>
                {prov?.source ? ` · ${prov.source}` : ""}
                {provider === "Unknown" ? " (workspace_default is not a model identity)" : ""}
              </p>
            )
          })()}
          {selectedAttempt.error ? (
            <p className="muted" data-testid="seat-attempt-error">
              {selectedAttempt.error.code}: {selectedAttempt.error.message}
            </p>
          ) : null}
          {inspectEvents.length > 0 ? (
            <>
              <h3>Attempt events</h3>
              <ul className="event-snip" data-testid="seat-attempt-events">
                {inspectEvents.slice(-8).map((event) => (
                  <li key={event.event_id}>
                    <code>{event.event_type}</code> {event.stage || event.operation || ""}
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="muted">No attempt events yet.</p>
          )}
          {inspectOutputs.length > 0 ? (
            <>
              <h3>Outputs</h3>
              <ul className="event-snip" data-testid="seat-attempt-outputs">
                {inspectOutputs.map((item) => (
                  <li key={`${item.kind}:${item.ref}`}>
                    <code>{item.kind}</code> {item.ref}
                  </li>
                ))}
              </ul>
            </>
          ) : null}
        </div>
      ) : (
        <p className="muted" data-testid="seat-no-attempt">
          No active Attempt on this seat.
        </p>
      )}
    </div>
  )
}

export type SeatCreateFormProps = {
  name: string
  programId: string
  pending: string
  onPending: (value: string) => void
  onCreated: (seat: ResearchSeat) => void
  onError: (failure: ApiFailure) => void
  disabled: boolean
}

export function SeatCreateForm({
  name,
  programId,
  pending,
  onPending,
  onCreated,
  onError,
  disabled,
}: SeatCreateFormProps) {
  const [role, setRole] = useState<SeatRole>("researcher")
  const [title, setTitle] = useState("")
  const [mandate, setMandate] = useState("")

  async function onCreateSeat(event: FormEvent) {
    event.preventDefault()
    if (mandate.trim() === "") return
    onPending("create-seat")
    try {
      const { createSeat } = await import("../api")
      const seat = await createSeat(name, programId, {
        role,
        mandate: mandate.trim(),
        title: title.trim() || undefined,
        status: "active",
      })
      setMandate("")
      setTitle("")
      onCreated(seat)
    } catch (reason: unknown) {
      onError(asFailure(reason))
    } finally {
      onPending("")
    }
  }

  return (
    <form className="seat-create" onSubmit={onCreateSeat} data-testid="seat-create-form">
      <h3>Create seat</h3>
      <label htmlFor="seat-role">Role</label>
      <select
        id="seat-role"
        value={role}
        onChange={(event) => setRole(event.target.value as SeatRole)}
        disabled={disabled}
      >
        {SEAT_ROLES.map((item) => (
          <option key={item} value={item}>
            {item}
          </option>
        ))}
      </select>
      <label htmlFor="seat-title">Title (optional)</label>
      <input
        id="seat-title"
        value={title}
        onChange={(event) => setTitle(event.target.value)}
        disabled={disabled}
        maxLength={200}
      />
      <label htmlFor="seat-mandate">Mandate</label>
      <textarea
        id="seat-mandate"
        rows={3}
        value={mandate}
        onChange={(event) => setMandate(event.target.value)}
        disabled={disabled}
        required
      />
      <div className="actions">
        <button
          type="submit"
          className="quiet"
          disabled={disabled || mandate.trim() === ""}
          data-testid="seat-create-submit"
        >
          {pending === "create-seat" ? "Creating…" : "Create seat"}
        </button>
      </div>
    </form>
  )
}