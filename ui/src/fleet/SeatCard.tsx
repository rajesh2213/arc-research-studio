import type { AttemptRef, AttemptStatus, ResearchSeat } from "../types"
import { attemptBadgeClass, seatIsBusy } from "./fleetUtils"

export type SeatCardProps = {
  seat: ResearchSeat
  attempt: AttemptStatus | null
  selected: boolean
  onSelect: (seatId: string | null) => void
  onFocusAttempt: (ref: AttemptRef) => void
}

export function SeatCard({ seat, attempt, selected, onSelect, onFocusAttempt }: SeatCardProps) {
  const busy = seatIsBusy(seat, attempt)
  return (
    <li data-testid={`seat-row-${seat.seat_id}`}>
      <button
        type="button"
        className="quiet"
        aria-pressed={selected}
        onClick={() => onSelect(selected ? null : seat.seat_id)}
        data-testid={`seat-select-${seat.seat_id}`}
      >
        {seat.role}
        {seat.title ? ` · ${seat.title}` : ""}
      </button>
      {" "}
      <span className={`badge ${busy ? "info" : "muted"}`} data-testid={`seat-busy-${seat.seat_id}`}>
        {busy ? "busy" : "idle"}
      </span>
      {" "}
      <span className="muted">{seat.status}</span>
      {attempt ? (
        <>
          {" · Attempt "}
          <button
            type="button"
            className="quiet"
            onClick={() =>
              onFocusAttempt({
                programId: attempt.program_id,
                taskId: attempt.task_id,
                attemptId: attempt.attempt_id,
              })
            }
            data-testid={`seat-attempt-${seat.seat_id}`}
          >
            {attempt.attempt_id}
          </button>
          {" "}
          <span className={`badge ${attemptBadgeClass(attempt.status)}`}>{attempt.status}</span>
        </>
      ) : null}
    </li>
  )
}