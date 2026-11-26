import { useEffect, useMemo, useState } from "react"
import {
  getProgram,
  listArchitectPlans,
  listAttempts,
  listClaims,
  listEvaluations,
  listExperiments,
  listHypotheses,
  listMeasurementCaptures,
  listProgramEvidence,
  listReconciliation,
  listStrategies,
  listSyntheses,
  listTasks,
} from "../../api"
import type { ApiFailure } from "../../api"
import { asFailure } from "../../views"
import type { ArchitectPlan, ArchitectSynthesis, FleetClaim, ResearchProgram } from "../../types"
import { aggregateProgramResults, type AggregateProgramResultsInput } from "./aggregate"
import type { ProgramResultsAggregate, ResultsMeasurementRow } from "./types"

type FetchState = {
  loading: boolean
  error: ApiFailure | null
  aggregate: ProgramResultsAggregate | null
}

export function useProgramResults(name: string, programId: string): FetchState {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [input, setInput] = useState<AggregateProgramResultsInput | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    setInput(null)

    async function load() {
      try {
        const [
          program,
          plans,
          strategies,
          hypotheses,
          experiments,
          evidence,
          synthesesRaw,
          evaluations,
          claimsPage,
          reconciliation,
          tasks,
        ] = await Promise.all([
          getProgram(name, programId, controller.signal).catch(() => null),
          listArchitectPlans(name, programId, controller.signal).catch(() => []),
          listStrategies(name, programId, controller.signal).catch(() => []),
          listHypotheses(name, programId, controller.signal).catch(() => []),
          listExperiments(name, programId, controller.signal).catch(() => []),
          listProgramEvidence(name, programId, controller.signal).catch(() => []),
          listSyntheses(name, programId, controller.signal).catch(() => []),
          listEvaluations(name, programId, controller.signal).catch(() => []),
          listClaims(name, programId, {}, controller.signal).catch(() => ({ claims: [] as FleetClaim[] })),
          listReconciliation(name, programId, controller.signal).catch(() => []),
          listTasks(name, programId, controller.signal).catch(() => []),
        ])
        if (controller.signal.aborted) return

        const measurementBatches = await Promise.all(
          experiments.slice(0, 12).map(async (exp) => {
            const experimentId = String((exp as Record<string, unknown>).experiment_id || "")
            if (!experimentId) return [] as ResultsMeasurementRow[]
            const captures = await listMeasurementCaptures(name, programId, experimentId, controller.signal).catch(
              () => [],
            )
            return captures.map((cap) => ({
              captureId: String((cap as Record<string, unknown>).capture_id || (cap as Record<string, unknown>).measurement_capture_id || "unknown"),
              experimentId,
              status: String((cap as Record<string, unknown>).status || "unknown"),
              provenance: "measurements" as const,
            }))
          }),
        )

        const attemptLists = await Promise.all(
          tasks.slice(0, 24).map(async (task) => {
            try {
              return await listAttempts(name, programId, task.task_id, controller.signal)
            } catch {
              return []
            }
          }),
        )
        if (controller.signal.aborted) return

        const attemptsById = new Map<string, Record<string, unknown>>()
        for (const list of attemptLists) {
          for (const attempt of list) {
            const row = attempt as unknown as Record<string, unknown>
            const id = String(row.attempt_id || "")
            if (id) attemptsById.set(id, row)
          }
        }

        setInput({
          programId,
          program: program as ResearchProgram | null,
          plans: plans as ArchitectPlan[],
          strategies: strategies as Record<string, unknown>[],
          hypotheses: hypotheses as Record<string, unknown>[],
          experiments: experiments as Record<string, unknown>[],
          measurementCaptures: measurementBatches.flat(),
          evidence: evidence as Record<string, unknown>[],
          syntheses: synthesesRaw as ArchitectSynthesis[],
          evaluations: evaluations as Record<string, unknown>[],
          claims: claimsPage.claims || [],
          reconciliation: reconciliation as Record<string, unknown>[],
          attemptsById,
        })
      } catch (reason: unknown) {
        if (!controller.signal.aborted) {
          setError(asFailure(reason))
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }

    void load()
    return () => controller.abort()
  }, [name, programId])

  const aggregate = useMemo(
    () => (input ? aggregateProgramResults(input) : null),
    [input],
  )

  return { loading, error, aggregate }
}