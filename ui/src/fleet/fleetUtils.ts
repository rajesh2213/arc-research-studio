import { getAttempt, listAttempts } from "../api"
import type { AttemptStatus, ResearchSeat, ResearchTask } from "../types"
import { ACTIVE_ATTEMPT_STATUSES } from "../types"

export const FLEET_POLL_ACTIVE_MS = 2500
export const FLEET_POLL_IDLE_MS = 12000
export const FLEET_FOCUS_BOOST_MS = 60_000

export async function resolveSeatAttempts(
  name: string,
  programId: string,
  seats: ResearchSeat[],
  tasks: ResearchTask[],
  signal: AbortSignal,
): Promise<Record<string, AttemptStatus | null>> {
  const taskById = new Map(tasks.map((task) => [task.task_id, task]))
  const entries = await Promise.all(
    seats.map(async (seat) => {
      if (seat.active_attempt) return [seat.seat_id, seat.active_attempt] as const
      const summary = seat.active_attempts?.[0]
      if (summary?.attempt_id && summary.task_id) {
        try {
          const attempt = await getAttempt(
            name,
            programId,
            summary.task_id,
            summary.attempt_id,
            signal,
          )
          return [seat.seat_id, attempt] as const
        } catch {
          
        }
      }
      if (seat.active_attempt_id) {
        const taskId =
          (seat.assigned_task_ids || []).find((id) => {
            const task = taskById.get(id)
            return task?.attempt_ids?.includes(seat.active_attempt_id!)
          }) || seat.assigned_task_ids?.[0]
        if (taskId) {
          try {
            const attempt = await getAttempt(name, programId, taskId, seat.active_attempt_id, signal)
            return [seat.seat_id, attempt] as const
          } catch {
            
          }
        }
      }
      for (const taskId of seat.assigned_task_ids || []) {
        try {
          const attempts = await listAttempts(name, programId, taskId, signal)
          const active = attempts.find((item) => ACTIVE_ATTEMPT_STATUSES.has(item.status))
          if (active) return [seat.seat_id, active] as const
          const latest = attempts[attempts.length - 1]
          if (latest) return [seat.seat_id, latest] as const
        } catch {
          
        }
      }
      return [seat.seat_id, null] as const
    }),
  )
  return Object.fromEntries(entries)
}

export function primaryTaskId(seat: ResearchSeat, tasks: ResearchTask[]): string | null {
  const assigned = seat.assigned_task_ids || []
  if (assigned.length > 0) return assigned[assigned.length - 1]
  const match = tasks.find((task) => task.seat_id === seat.seat_id)
  return match?.task_id ?? null
}

export function programStatusBadge(status: string): string {
  if (status === "active") return "ok"
  if (status === "archived") return "muted"
  if (status === "paused") return "warn"
  return "info"
}

export function attemptBadgeClass(status: string): string {
  if (status === "completed") return "ok"
  if (status === "failed" || status === "interrupted") return "danger"
  if (status === "cancelled" || status === "cancel_requested") return "warn"
  if (status === "running" || status === "starting") return "info"
  return "muted"
}

export function seatIsBusy(
  seat: ResearchSeat,
  attempt: AttemptStatus | null | undefined,
): boolean {
  if (seat.busy) return true
  return attempt ? ACTIVE_ATTEMPT_STATUSES.has(attempt.status) : false
}

export function fleetPollIsActive(
  architectArmed: boolean,
  seats: ResearchSeat[],
  seatAttempts: Record<string, AttemptStatus | null>,
  focusBoostUntil: number,
): boolean {
  if (Date.now() < focusBoostUntil) return true
  if (architectArmed) return true
  for (const seat of seats) {
    const attempt = seatAttempts[seat.seat_id]
    if (seatIsBusy(seat, attempt)) return true
  }
  return false
}