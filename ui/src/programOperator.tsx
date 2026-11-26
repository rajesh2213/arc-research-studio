import { useEffect, useState } from "react"
import { bindConversationProgram, listPrograms, type ApiFailure } from "./api"
import type { AttemptRef } from "./types"
import { CONCURRENCY_ERROR_CODES } from "./types"
import { ArchitectDeck } from "./architect"
import { FleetDeck, FleetPollRoot, useFleetPoll, programStatusBadge } from "./fleet"
import { Alert } from "./views"

type ProgramOperatorProps = {
  name: string
  programId: string | null
  selectedSeatId: string | null
  conversationId?: string | null
  conversationProgramId?: string | null
  onOpenProgram: (programId: string) => void
  onProgramLinked?: (programId: string) => void
  onSelectSeat: (seatId: string | null) => void
  onFocusAttempt: (ref: AttemptRef) => void
}

export function ProgramOperator(props: ProgramOperatorProps) {
  const {
    name,
    programId,
    selectedSeatId,
    conversationId,
    conversationProgramId,
    onOpenProgram,
    onProgramLinked,
    onSelectSeat,
    onFocusAttempt,
  } = props

  const [programs, setPrograms] = useState<Awaited<ReturnType<typeof listPrograms>> | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [picker, setPicker] = useState("")
  const [pending, setPending] = useState("")
  const [linkPending, setLinkPending] = useState(false)

  useEffect(() => {
    if (programId) return
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    listPrograms(name, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setPrograms(items)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [name, programId])

  if (!programId) {
    return (
      <div className="panel" data-testid="program-operator">
        <h2>Research Program</h2>
        <p className="muted">
          Operator-directed seats live inside a Program. Open one to view Seats, assign Tasks, and start
          Attempts.
        </p>
        {loading && programs === null && error === null ? (
          <p className="muted" data-testid="program-operator-loading">
            Loading programs…
          </p>
        ) : null}
        {error ? <Alert failure={error} /> : null}
        {programs !== null && programs.length === 0 ? (
          <p className="muted" data-testid="program-operator-empty">
            No Research Programs in this workspace yet.
          </p>
        ) : null}
        {programs !== null && programs.length > 0 ? (
          <div className="actions" data-testid="program-operator-picker">
            <label className="sr-only" htmlFor="program-picker">
              Program
            </label>
            <select
              id="program-picker"
              value={picker}
              onChange={(event) => setPicker(event.target.value)}
            >
              <option value="">Select program…</option>
              {programs.map((item) => (
                <option key={item.program_id} value={item.program_id}>
                  {item.title} ({item.status})
                </option>
              ))}
            </select>
            <button
              type="button"
              className="quiet"
              disabled={!picker}
              onClick={() => onOpenProgram(picker)}
              data-testid="program-open"
            >
              Open program
            </button>
            {conversationId && !conversationProgramId ? (
              <button
                type="button"
                disabled={!picker || linkPending}
                onClick={() => {
                  if (!picker || !conversationId) return
                  setLinkPending(true)
                  setError(null)
                  bindConversationProgram(name, conversationId, picker)
                    .then(() => {
                      onOpenProgram(picker)
                      onProgramLinked?.(picker)
                    })
                    .catch((reason: unknown) => setError(asFailure(reason)))
                    .finally(() => setLinkPending(false))
                }}
                data-testid="program-link-conversation"
              >
                {linkPending ? "Linking…" : "Link conversation"}
              </button>
            ) : null}
          </div>
        ) : null}
        {conversationId && conversationProgramId ? (
          <p className="muted" data-testid="program-bound-note">
            Bound to <code>{conversationProgramId}</code>
          </p>
        ) : null}
        {conversationId && !conversationProgramId ? (
          <p className="muted">
            This conversation is unbound. Open a Program for this session, or Link conversation to
            persist the association.
          </p>
        ) : null}
      </div>
    )
  }

  return (
    <FleetPollRoot name={name} programId={programId}>
      <ProgramOperatorProgramBody
        name={name}
        programId={programId}
        selectedSeatId={selectedSeatId}
        onSelectSeat={onSelectSeat}
        onFocusAttempt={onFocusAttempt}
        pending={pending}
        onPending={setPending}
      />
    </FleetPollRoot>
  )
}

type ProgramOperatorProgramBodyProps = {
  name: string
  programId: string
  selectedSeatId: string | null
  onSelectSeat: (seatId: string | null) => void
  onFocusAttempt: (ref: AttemptRef) => void
  pending: string
  onPending: (value: string) => void
}

function ProgramOperatorProgramBody({
  name,
  programId,
  selectedSeatId,
  onSelectSeat,
  onFocusAttempt,
  pending,
  onPending,
}: ProgramOperatorProgramBodyProps) {
  const { program, loading, error } = useFleetPoll()

  return (
    <div className="panel" data-testid="program-operator">
      <h2>Research Program</h2>
      {loading && !program ? (
        <p className="muted" data-testid="program-operator-loading">
          Loading program…
        </p>
      ) : null}
      {program ? (
        <>
          <p data-testid="program-title">
            <strong>{program.title}</strong>{" "}
            <span className={`badge ${programStatusBadge(program.status)}`}>{program.status}</span>
          </p>
          <p className="muted">
            <code data-testid="program-id">{program.program_id}</code>
            {program.coordination_mode ? ` · ${program.coordination_mode}` : ""}
          </p>
          <p className="muted concept-chain" data-testid="concept-chain">
            Program → Seat → Task → Attempt
            {" · "}
            <a href={`#/p/${encodeURIComponent(name)}/chat`}>Chat</a>
            {" · "}
            Lab opens from a linked Research Run
          </p>
        </>
      ) : null}

      <ArchitectDeck
        name={name}
        programId={programId}
        programStatus={program?.status}
        pending={pending}
        onPending={onPending}
      />

      {error && CONCURRENCY_ERROR_CODES.has(error.code) ? (
        <div data-testid="program-operator-error">
          <Alert failure={error} />
            <p className="muted" data-testid="concurrency-refuse">
            Capacity refused ({error.code}). Raise workspace max_concurrent_runs or wait for an Attempt to
            finish — ARC does not queue starts.
            </p>
        </div>
      ) : null}

      <FleetDeck
        name={name}
        programId={programId}
        selectedSeatId={selectedSeatId}
        onSelectSeat={onSelectSeat}
        onFocusAttempt={onFocusAttempt}
        pending={pending}
        onPending={onPending}
      />
    </div>
  )
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}


export { programStatusBadge as statusBadge } from "./fleet"