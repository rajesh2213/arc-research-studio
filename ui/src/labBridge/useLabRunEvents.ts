import { useEffect, useState } from "react"
import { followRunEvents, type ApiFailure } from "../api"
import type { RunEvent } from "../types"

export type LabRunConnectionState = "connected" | "reconnecting" | "closed" | ""

export type UseLabRunEventsOptions = {
  project: string
  /** Must be attempt-bound or route param run id — never fabricated. */
  runId: string | null | undefined
}

export type UseLabRunEventsResult = {
  events: RunEvent[]
  connection: LabRunConnectionState
  traceNote: string
  replayFailure: ApiFailure | null
}


export function useLabRunEvents({ project, runId }: UseLabRunEventsOptions): UseLabRunEventsResult {
  const [events, setEvents] = useState<RunEvent[]>([])
  const [connection, setConnection] = useState<LabRunConnectionState>("")
  const [traceNote, setTraceNote] = useState("")
  const [replayFailure, setReplayFailure] = useState<ApiFailure | null>(null)

  useEffect(() => {
    if (!runId) {
      setEvents([])
      setConnection("")
      setTraceNote("")
      setReplayFailure(null)
      return
    }
    const controller = new AbortController()
    const cursor = { id: null as string | null }
    setEvents([])
    setReplayFailure(null)
    void followRunEvents({
      project,
      runId,
      signal: controller.signal,
      cursor: () => cursor.id,
      onEvent: (event) => {
        cursor.id = event.event_id
        setEvents((current) => [...current, event].sort((left, right) => left.sequence - right.sequence))
      },
      onCaughtUp: () => setTraceNote("Event history is caught up"),
      onReplayUnavailable: (failure) => {
        setReplayFailure(failure)
        setTraceNote("Event history cannot be replayed from the last event")
      },
      onConnection: (state) => {
        setConnection(state)
        if (state === "connected") setTraceNote("Receiving stored events")
        if (state === "reconnecting") setTraceNote("Reconnecting to stored events")
        if (state === "closed") setTraceNote("Event stream closed")
      },
    })
    return () => controller.abort()
  }, [project, runId])

  return { events, connection, traceNote, replayFailure }
}