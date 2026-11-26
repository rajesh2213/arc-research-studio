import { useCallback, useEffect, useMemo, useState } from "react"
import {
  authorizeFleetRun,
  fetchFleetGraph,
  getArchitect,
  listArchitectPlans,
  listPrograms,
} from "../api"
import { parseHashQuery } from "../routes"
import { FleetStudio } from "../fleet/viz"
import type { FleetGraph } from "../fleet/viz"
import "../fleet/viz/fleetViz.css"

function readProgramFromHash(): string | null {
  const value = parseHashQuery().get("program")
  if (!value || !value.startsWith("prog-")) return null
  return value
}

function readPlanFromHash(): string | null {
  const value = parseHashQuery().get("plan")
  if (!value || !value.startsWith("aplan-")) return null
  return value
}

export function FleetPlaceholder({ name }: { name: string }) {
  const [programId, setProgramId] = useState(() => readProgramFromHash() || "")
  const [planId, setPlanId] = useState(() => readPlanFromHash() || "")
  const [notice, setNotice] = useState<string | null>(null)
  const [bootstrapping, setBootstrapping] = useState(true)

  const architectHref = useMemo(() => {
    const base = `#/p/${encodeURIComponent(name)}/studio/architect`
    return programId ? `${base}?program=${encodeURIComponent(programId)}` : base
  }, [name, programId])

  const researchHref = useMemo(() => {
    const base = `#/p/${encodeURIComponent(name)}/chat`
    return programId ? `${base}?program=${encodeURIComponent(programId)}` : base
  }, [name, programId])

  const labHref = useMemo(() => {
    const base = `#/p/${encodeURIComponent(name)}/lab`
    return programId ? `${base}?program=${encodeURIComponent(programId)}` : base
  }, [name, programId])

  useEffect(() => {
    const onHash = () => {
      const nextProgram = readProgramFromHash()
      const nextPlan = readPlanFromHash()
      if (nextProgram) setProgramId(nextProgram)
      if (nextPlan) setPlanId(nextPlan)
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  useEffect(() => {
    let cancelled = false
    async function bootstrap() {
      setBootstrapping(true)
      setNotice(null)
      try {
        let nextProgram = programId.trim() || readProgramFromHash() || ""
        if (!nextProgram) {
          const programs = await listPrograms(name)
          const id = programs[0]?.program_id || ""
          if (id.startsWith("prog-")) nextProgram = id
        }
        if (!nextProgram || cancelled) return
        setProgramId(nextProgram)
        let nextPlan = planId.trim() || readPlanFromHash() || ""
        if (!nextPlan) {
          const session = await getArchitect(name, nextProgram)
          const active = (session as { active_plan_id?: string }).active_plan_id
          if (typeof active === "string" && active.startsWith("aplan-")) {
            nextPlan = active
          } else {
            const plans = await listArchitectPlans(name, nextProgram)
            const first = Array.isArray(plans) ? plans[0] : null
            const id =
              first && typeof first === "object"
                ? String((first as { plan_id?: string }).plan_id || "")
                : ""
            if (id.startsWith("aplan-")) nextPlan = id
          }
        }
        if (!cancelled && nextPlan) setPlanId(nextPlan)
        if (!cancelled && nextProgram) {
          const params = parseHashQuery()
          params.set("program", nextProgram)
          if (nextPlan) params.set("plan", nextPlan)
          const hash = location.hash.replace(/^#/, "")
          const path = hash.split("?")[0] || `/p/${encodeURIComponent(name)}/fleet`
          const query = params.toString()
          const next = query ? `#${path}?${query}` : `#${path}`
          if (location.hash !== next) location.replace(next)
        }
      } catch (error) {
        if (!cancelled) {
          setNotice(error instanceof Error ? error.message : String(error))
        }
      } finally {
        if (!cancelled) setBootstrapping(false)
      }
    }
    void bootstrap()
    return () => {
      cancelled = true
    }
    
    
  }, [name])

  const fetchGraph = useCallback(async (): Promise<FleetGraph> => {
    if (!programId.trim() || !planId.trim()) {
      return {
        program_id: programId || "prog-pending",
        plan_id: planId || "aplan-pending",
        nodes: [],
        edges: [],
        connection: "offline",
      }
    }
    return fetchFleetGraph(name, programId.trim(), planId.trim())
  }, [name, programId, planId])

  const enabled = Boolean(programId.trim() && planId.trim())

  const onAuthorize = useCallback(async () => {
    if (!programId.trim() || !planId.trim()) return
    setNotice(null)
    try {
      const key = `fleet-auth-${Date.now()}`
      const result = await authorizeFleetRun(name, programId.trim(), planId.trim(), {
        fleet_idempotency_key: key,
      })
      setNotice(
        `Fleet authorized · started ${String(result.started_count ?? 0)} · failed ${String(result.failed_count ?? 0)}`,
      )
    } catch (error) {
      setNotice(error instanceof Error ? error.message : String(error))
    }
  }, [name, programId, planId])

  return (
    <section className="fleet-shell" data-testid="fleet-placeholder">
      <header className="bar fleet-shell-bar">
        <div>
          <h1>Fleet</h1>
          <p className="muted fleet-shell-sub">
            Live multi-agent topology from program events — seats, tasks, and attempts.
          </p>
        </div>
        <span className="actions">
          <a className="button quiet" href={researchHref}>
            Research
          </a>
          <a className="button quiet" href={labHref}>
            Lab
          </a>
          <a className="button quiet" href={architectHref}>
            Architect
          </a>
          <button type="button" className="button" onClick={() => void onAuthorize()} disabled={!enabled}>
            Authorize fleet
          </button>
        </span>
      </header>

      <div className="fleet-shell-context" aria-live="polite">
        {bootstrapping ? <span className="muted">Resolving program and plan…</span> : null}
        {!bootstrapping && enabled ? (
          <>
            <code>{programId}</code>
            <span className="muted">·</span>
            <code>{planId}</code>
          </>
        ) : null}
        {!bootstrapping && !enabled ? (
          <span className="muted">
            No Research Program yet. Start from Research chat, then return here for the live graph.
          </span>
        ) : null}
        {notice ? <span className="muted">{notice}</span> : null}
      </div>

      <FleetStudio enabled={enabled} fetchGraph={fetchGraph} />
    </section>
  )
}
