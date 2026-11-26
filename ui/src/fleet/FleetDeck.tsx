import type { AttemptRef } from "../types"
import { CONCURRENCY_ERROR_CODES } from "../types"
import { Alert } from "../views"
import { useFleetPoll } from "./FleetPollContext"
import { SeatCard } from "./SeatCard"
import { SeatCreateForm, SeatInspector } from "./SeatInspector"

export type FleetDeckProps = {
  name: string
  programId: string
  selectedSeatId: string | null
  onSelectSeat: (seatId: string | null) => void
  onFocusAttempt: (ref: AttemptRef) => void
  pending: string
  onPending: (value: string) => void
}

export function FleetDeck({
  name,
  programId,
  selectedSeatId,
  onSelectSeat,
  onFocusAttempt,
  pending,
  onPending,
}: FleetDeckProps) {
  const { seats, tasks, seatAttempts, error, setSeats, setTasks, setSeatAttempts, setError } =
    useFleetPoll()

  const selectedSeat = (seats || []).find((seat) => seat.seat_id === selectedSeatId) || null
  const selectedAttempt = selectedSeatId ? seatAttempts[selectedSeatId] || null : null

  return (
    <div data-testid="fleet-deck">
      {error && !CONCURRENCY_ERROR_CODES.has(error.code) ? (
        <div data-testid="fleet-deck-error">
          <Alert failure={error} />
        </div>
      ) : null}

      <h3>Seats</h3>
      <p className="muted">Role + mandate slots. A Seat is not an Attempt or a Run.</p>
      {seats === null && !error ? <p className="muted">Loading seats…</p> : null}
      {seats !== null && seats.length === 0 ? (
        <p className="muted" data-testid="seats-empty">
          No seats yet. Create one below.
        </p>
      ) : null}
      {seats !== null && seats.length > 0 ? (
        <ul className="event-snip" role="list" data-testid="seat-list">
          {seats.map((seat) => (
            <SeatCard
              key={seat.seat_id}
              seat={seat}
              attempt={seatAttempts[seat.seat_id] || null}
              selected={seat.seat_id === selectedSeatId}
              onSelect={onSelectSeat}
              onFocusAttempt={onFocusAttempt}
            />
          ))}
        </ul>
      ) : null}

      <SeatCreateForm
        name={name}
        programId={programId}
        pending={pending}
        onPending={onPending}
        onCreated={(seat) => {
          setSeats((prev) => [...(prev || []).filter((item) => item.seat_id !== seat.seat_id), seat])
          onSelectSeat(seat.seat_id)
        }}
        onError={setError}
        disabled={pending !== ""}
      />

      {selectedSeat && tasks ? (
        <SeatInspector
          name={name}
          programId={programId}
          seat={selectedSeat}
          tasks={tasks}
          selectedAttempt={selectedAttempt}
          onFocusAttempt={onFocusAttempt}
          onSeatAttemptsPatch={(seatId, attempt) =>
            setSeatAttempts((prev) => ({ ...prev, [seatId]: attempt }))
          }
          onTasksSeatsRefresh={(nextTasks, nextSeats) => {
            setTasks(nextTasks)
            setSeats(nextSeats)
          }}
          externalError={error && CONCURRENCY_ERROR_CODES.has(error.code) ? error : null}
          onClearExternalError={() => setError(null)}
        />
      ) : (
        <p className="muted">Select a seat to assign a Task or start an Attempt.</p>
      )}
    </div>
  )
}