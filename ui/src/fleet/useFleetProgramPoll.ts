import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react"
import {
  getArchitect,
  getProgram,
  listArchitectPlans,
  listArchitectSynthesis,
  listProgramEvents,
  listSeats,
  listTasks,
  type ApiFailure,
} from "../api"
import type {
  ArchitectPlan,
  ArchitectSession,
  ArchitectSynthesis,
  AttemptStatus,
  ProgramEvent,
  ResearchProgram,
  ResearchSeat,
  ResearchTask,
} from "../types"
import {
  FLEET_FOCUS_BOOST_MS,
  FLEET_POLL_ACTIVE_MS,
  FLEET_POLL_IDLE_MS,
  fleetPollIsActive,
  resolveSeatAttempts,
} from "./fleetUtils"

export type FleetProgramPollState = {
  program: ResearchProgram | null
  seats: ResearchSeat[] | null
  tasks: ResearchTask[] | null
  seatAttempts: Record<string, AttemptStatus | null>
  architect: ArchitectSession | null
  architectPlans: ArchitectPlan[]
  architectEvents: ProgramEvent[]
  synthesis: ArchitectSynthesis[]
  loading: boolean
  error: ApiFailure | null
}

export type UseFleetProgramPollArgs = {
  name: string
  programId: string | null
}

export type UseFleetProgramPollResult = FleetProgramPollState & {
  refresh: () => Promise<void>
  setSeats: Dispatch<SetStateAction<ResearchSeat[] | null>>
  setTasks: Dispatch<SetStateAction<ResearchTask[] | null>>
  setSeatAttempts: Dispatch<SetStateAction<Record<string, AttemptStatus | null>>>
  setError: Dispatch<SetStateAction<ApiFailure | null>>
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}

export function useFleetProgramPoll({ name, programId }: UseFleetProgramPollArgs): UseFleetProgramPollResult {
  const [program, setProgram] = useState<ResearchProgram | null>(null)
  const [seats, setSeats] = useState<ResearchSeat[] | null>(null)
  const [tasks, setTasks] = useState<ResearchTask[] | null>(null)
  const [seatAttempts, setSeatAttempts] = useState<Record<string, AttemptStatus | null>>({})
  const [architect, setArchitect] = useState<ArchitectSession | null>(null)
  const [architectPlans, setArchitectPlans] = useState<ArchitectPlan[]>([])
  const [architectEvents, setArchitectEvents] = useState<ProgramEvent[]>([])
  const [synthesis, setSynthesis] = useState<ArchitectSynthesis[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)

  const programIdRef = useRef(programId)
  programIdRef.current = programId

  const seatsRef = useRef(seats)
  seatsRef.current = seats
  const seatAttemptsRef = useRef(seatAttempts)
  seatAttemptsRef.current = seatAttempts
  const architectRef = useRef(architect)
  architectRef.current = architect

  const eventsCursorRef = useRef<number | null>(null)
  const refreshInFlightRef = useRef(false)
  const focusBoostUntilRef = useRef(0)
  const abortRef = useRef<AbortController | null>(null)

  const clearFleetState = useCallback(() => {
    setProgram(null)
    setSeats(null)
    setTasks(null)
    setSeatAttempts({})
    setArchitect(null)
    setArchitectPlans([])
    setArchitectEvents([])
    setSynthesis([])
    eventsCursorRef.current = null
  }, [])

  const applyIfCurrent = useCallback((forProgramId: string, apply: () => void) => {
    if (programIdRef.current === forProgramId) apply()
  }, [])

  const runRefresh = useCallback(
    async (forProgramId: string, signal: AbortSignal, opts?: { showLoading?: boolean }) => {
      if (refreshInFlightRef.current) return
      refreshInFlightRef.current = true
      if (opts?.showLoading) {
        applyIfCurrent(forProgramId, () => setLoading(true))
      }
      try {
        const cursor = eventsCursorRef.current
        const [nextProgram, nextSeats, nextTasks, nextArchitect, nextPlans, nextEvents, nextSyn] =
          await Promise.all([
            getProgram(name, forProgramId, signal),
            listSeats(name, forProgramId, signal),
            listTasks(name, forProgramId, signal),
            getArchitect(name, forProgramId, signal).catch(() => null),
            listArchitectPlans(name, forProgramId, signal).catch(() => []),
            listProgramEvents(name, forProgramId, cursor, signal).catch(() => ({
              events: [] as ProgramEvent[],
              next_cursor: cursor ?? 0,
              has_more: false,
            })),
            listArchitectSynthesis(name, forProgramId, signal).catch(() => []),
          ])
        if (signal.aborted || programIdRef.current !== forProgramId) return

        const attemptMap = await resolveSeatAttempts(name, forProgramId, nextSeats, nextTasks, signal)
        if (signal.aborted || programIdRef.current !== forProgramId) return

        if (typeof nextEvents.next_cursor === "number") {
          eventsCursorRef.current = nextEvents.next_cursor
        }

        applyIfCurrent(forProgramId, () => {
          setProgram(nextProgram)
          setSeats(nextSeats)
          setTasks(nextTasks)
          setArchitect(nextArchitect)
          setArchitectPlans(nextPlans)
          setArchitectEvents(
            (nextEvents.events || [])
              .filter((event) => String(event.event_type || "").startsWith("architect_"))
              .slice(-12)
              .reverse(),
          )
          setSynthesis(nextSyn)
          setSeatAttempts(attemptMap)
          setError(null)
        })
      } catch (reason: unknown) {
        if (!signal.aborted && programIdRef.current === forProgramId) {
          applyIfCurrent(forProgramId, () => setError(asFailure(reason)))
        }
      } finally {
        refreshInFlightRef.current = false
        if (!signal.aborted && programIdRef.current === forProgramId) {
          applyIfCurrent(forProgramId, () => setLoading(false))
        }
      }
    },
    [name, applyIfCurrent],
  )

  const refresh = useCallback(async () => {
    const id = programIdRef.current
    if (!id) return
    const controller = abortRef.current
    if (!controller || controller.signal.aborted) return
    await runRefresh(id, controller.signal)
  }, [runRefresh])

  useEffect(() => {
    if (!programId) {
      abortRef.current?.abort()
      abortRef.current = null
      clearFleetState()
      return
    }

    const forProgramId = programId
    eventsCursorRef.current = null
    const controller = new AbortController()
    abortRef.current = controller
    let cancelled = false
    let timer: number | undefined

    const pollDelay = () => {
      const seatList = seatsRef.current || []
      return fleetPollIsActive(
        architectRef.current?.armed === true,
        seatList,
        seatAttemptsRef.current,
        focusBoostUntilRef.current,
      )
        ? FLEET_POLL_ACTIVE_MS
        : FLEET_POLL_IDLE_MS
    }

    const schedule = () => {
      if (cancelled) return
      timer = window.setTimeout(() => void tick(), pollDelay())
    }

    const tick = async () => {
      if (cancelled || controller.signal.aborted) return
      if (refreshInFlightRef.current) {
        schedule()
        return
      }
      await runRefresh(forProgramId, controller.signal)
      if (!cancelled && !controller.signal.aborted && programIdRef.current === forProgramId) {
        schedule()
      }
    }

    void runRefresh(forProgramId, controller.signal, { showLoading: true }).then(() => {
      if (!cancelled && programIdRef.current === forProgramId) schedule()
    })

    const onVisibility = () => {
      if (document.visibilityState !== "visible") return
      focusBoostUntilRef.current = Date.now() + FLEET_FOCUS_BOOST_MS
      if (!cancelled && programIdRef.current === forProgramId) void tick()
    }
    document.addEventListener("visibilitychange", onVisibility)

    return () => {
      cancelled = true
      controller.abort()
      abortRef.current = null
      if (timer !== undefined) window.clearTimeout(timer)
      document.removeEventListener("visibilitychange", onVisibility)
    }
  }, [name, programId, clearFleetState, runRefresh])

  return {
    program,
    seats,
    tasks,
    seatAttempts,
    architect,
    architectPlans,
    architectEvents,
    synthesis,
    loading,
    error,
    refresh,
    setSeats,
    setTasks,
    setSeatAttempts,
    setError,
  }
}