import { useCallback, useEffect, useState } from "react"
import type { ApiFailure } from "../../api"
import { asFailure } from "../../views"
import { fetchProgramResearchCycle } from "./client"
import type { ExperimentCyclePayload, ProgramCyclePayload } from "./types"

export type ResearchCycleState = {
  loading: boolean
  error: ApiFailure | null
  program: ProgramCyclePayload | null
  activeCycle: ExperimentCyclePayload | null
  reload: () => void
}

export function useResearchCycle(
  name: string,
  programId: string,
  experimentId?: string | null,
): ResearchCycleState {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [program, setProgram] = useState<ProgramCyclePayload | null>(null)
  const [tick, setTick] = useState(0)

  const reload = useCallback(() => setTick((n) => n + 1), [])

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    setProgram(null)

    fetchProgramResearchCycle(name, programId, {
      experimentId: experimentId || undefined,
      signal: controller.signal,
    })
      .then((payload) => {
        if (controller.signal.aborted) return
        setProgram(payload)
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setError(asFailure(err))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })

    return () => controller.abort()
  }, [name, programId, experimentId, tick])

  const activeCycle =
    program?.cycles?.find((c) => c.experiment_id === (experimentId || program?.primary_experiment_id)) ??
    program?.cycles?.[0] ??
    null

  return { loading, error, program, activeCycle, reload }
}