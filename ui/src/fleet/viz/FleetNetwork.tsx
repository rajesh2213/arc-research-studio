

import { useEffect, useId, useMemo, useState } from "react"

export type FleetProviderProvenance = {
  provider?: string
  model?: string
  locality?: string
  provider_kind?: string
  source?: string
  captured_at?: string
}

export type FleetGraphNode = {
  id: string
  kind: string
  role?: string | null
  title?: string | null
  mandate?: string | null
  status?: string | null
  run_id?: string | null
  
  runtime_provider?: string | FleetProviderProvenance | null
  model?: string | null
  seat_id?: string | null
  task_id?: string | null
}

export type FleetGraphEdge = {
  kind: string
  from: string
  to: string
  at_sequence?: number | null
  event_type?: string | null
}

export type FleetGraph = {
  program_id: string
  plan_id: string
  coordination_pattern?: string | null
  architect?: {
    seat_id?: string | null
    armed?: boolean
    mandate?: string | null
  }
  nodes: FleetGraphNode[]
  edges: FleetGraphEdge[]
  live?: {
    attempt_by_seat?: Record<string, { attempt_id?: string; status?: string; run_id?: string }>
    event_sequence?: number
    stale?: boolean
  }
  as_of_sequence?: number
  event_count?: number
  connection?: "live" | "polling" | "stale" | "offline"
}

type Props = {
  graph: FleetGraph | null
  loading?: boolean
  error?: string | null
  onSelectNode?: (node: FleetGraphNode | null) => void
  selectedId?: string | null
}

type Point = { x: number; y: number }

const VB = { w: 960, h: 720 }
const CX = VB.w / 2
const CY = VB.h * 0.62

const FLOW_EDGE_KINDS = new Set([
  "architect_assigns_seat",
  "seat_assigned_task",
  "attempt_bound",
  "attempt_transition",
  "produces_evidence",
  "agent_communication",
])

function shortLabel(node: FleetGraphNode, max = 22): string {
  const raw = (node.title || node.role || node.kind || node.id).trim()
  return raw.length > max ? `${raw.slice(0, max - 1)}…` : raw
}

function isActiveStatus(status?: string | null): boolean {
  const value = String(status || "").toLowerCase()
  return value.includes("run") || value.includes("active") || value.includes("work") || value.includes("progress")
}

function formatProvider(node: FleetGraphNode): string | null {
  const raw = node.runtime_provider
  if (raw && typeof raw === "object") {
    const provider = raw.provider || raw.provider_kind || ""
    const model = raw.model || node.model || ""
    const parts = [provider, model].filter(Boolean)
    return parts.length ? parts.join(" / ") : null
  }
  if (typeof raw === "string" && raw.trim()) {
    return node.model ? `${raw} / ${node.model}` : raw
  }
  if (node.model) return String(node.model)
  return null
}


function dedupeEdges(edges: FleetGraphEdge[]): FleetGraphEdge[] {
  const best = new Map<string, FleetGraphEdge>()
  for (const edge of edges) {
    const key = `${edge.from}|${edge.to}|${edge.kind}`
    const prev = best.get(key)
    if (!prev) {
      best.set(key, edge)
      continue
    }
    const prevSeq = prev.at_sequence == null ? -1 : Number(prev.at_sequence)
    const nextSeq = edge.at_sequence == null ? -1 : Number(edge.at_sequence)
    if (nextSeq >= prevSeq) best.set(key, edge)
  }
  return [...best.values()]
}

function layout(nodes: FleetGraphNode[]): Map<string, Point> {
  const positions = new Map<string, Point>()
  const architect = nodes.find((n) => n.kind === "architect")
  const seats = nodes.filter((n) => n.kind === "seat")
  const tasks = nodes.filter((n) => n.kind === "task")
  const attempts = nodes.filter((n) => n.kind === "attempt")
  const evidence = nodes.filter((n) => n.kind === "evidence")
  const others = nodes.filter(
    (n) => !["architect", "seat", "attempt", "evidence", "task"].includes(n.kind),
  )

  
  if (architect) positions.set(architect.id, { x: CX, y: CY })

  const seatRadius = 250
  seats.forEach((seat, index) => {
    const t = seats.length === 1 ? 0.5 : index / Math.max(seats.length - 1, 1)
    const angle = -Math.PI * 0.92 + t * Math.PI * 0.84
    positions.set(seat.id, {
      x: CX + Math.cos(angle) * seatRadius,
      y: CY + Math.sin(angle) * seatRadius * 0.78 - 30,
    })
  })

  
  const taskIndexBySeat = new Map<string, number>()
  tasks.forEach((node) => {
    const seatId = node.seat_id || ""
    const seatPos = seatId ? positions.get(seatId) : null
    const nth = taskIndexBySeat.get(seatId) || 0
    taskIndexBySeat.set(seatId, nth + 1)
    if (seatPos && architect) {
      const arch = positions.get(architect.id)!
      const vx = seatPos.x - arch.x
      const vy = seatPos.y - arch.y
      const len = Math.hypot(vx, vy) || 1
      const ux = vx / len
      const uy = vy / len
      const px = -uy
      const py = ux
      positions.set(node.id, {
        x: seatPos.x + ux * 78 + px * (nth - 0.35) * 36,
        y: seatPos.y + uy * 78 + py * (nth - 0.35) * 28,
      })
      return
    }
    positions.set(node.id, { x: CX + nth * 80 - 40, y: 120 })
  })

  
  const attemptIndexByParent = new Map<string, number>()
  attempts.forEach((node) => {
    const parentId = node.task_id || node.seat_id || ""
    const parentPos = parentId ? positions.get(parentId) : null
    const nth = attemptIndexByParent.get(parentId) || 0
    attemptIndexByParent.set(parentId, nth + 1)
    if (parentPos) {
      positions.set(node.id, {
        x: parentPos.x + 54 + nth * 18,
        y: parentPos.y - 42 - nth * 12,
      })
      return
    }
    positions.set(node.id, { x: 120 + nth * 90, y: 90 })
  })

  evidence.forEach((node, index) => {
    const arch = architect ? positions.get(architect.id) : null
    if (arch) {
      const angle = Math.PI * 0.15 + index * 0.55
      positions.set(node.id, {
        x: arch.x + Math.cos(angle) * 110,
        y: arch.y + 70 + Math.sin(angle) * 36,
      })
      return
    }
    positions.set(node.id, { x: CX + index * 60, y: CY + 120 })
  })

  others.forEach((node, index) => {
    positions.set(node.id, {
      x: 70 + (index % 5) * 170,
      y: 48 + Math.floor(index / 5) * 44,
    })
  })

  return positions
}

function curvePath(from: Point, to: Point, lift = 0.14): string {
  const mx = (from.x + to.x) / 2
  const my = (from.y + to.y) / 2
  const dx = to.x - from.x
  const dy = to.y - from.y
  const cx = mx - dy * lift
  const cy = my + dx * lift
  return `M ${from.x} ${from.y} Q ${cx} ${cy} ${to.x} ${to.y}`
}

function nodeFill(kind: string): string {
  switch (kind) {
    case "architect":
      return "url(#fleet-fill-architect)"
    case "seat":
      return "url(#fleet-fill-seat)"
    case "attempt":
      return "url(#fleet-fill-attempt)"
    case "evidence":
      return "url(#fleet-fill-evidence)"
    case "task":
      return "url(#fleet-fill-task)"
    default:
      return "#2a3344"
  }
}

function nodeRadius(kind: string): number {
  switch (kind) {
    case "architect":
      return 46
    case "seat":
      return 28
    case "attempt":
      return 14
    case "evidence":
      return 12
    case "task":
      return 16
    default:
      return 12
  }
}

function edgeClass(kind: string): string {
  if (kind === "agent_communication") return "fleet-edge fleet-edge-comm"
  if (FLOW_EDGE_KINDS.has(kind)) return "fleet-edge fleet-edge-flow"
  return "fleet-edge"
}

export function FleetNetwork({
  graph,
  loading,
  error,
  onSelectNode,
  selectedId,
}: Props) {
  const uid = useId().replace(/:/g, "")
  const positions = useMemo(() => layout(graph?.nodes || []), [graph?.nodes])
  const displayEdges = useMemo(() => dedupeEdges(graph?.edges || []), [graph?.edges])
  const connection = graph?.connection || (graph?.live?.stale ? "stale" : "polling")
  const reducedMotion = usePrefersReducedMotion()

  const seatsWorking = useMemo(() => {
    if (!graph) return 0
    return graph.nodes.filter((n) => n.kind === "seat" && isActiveStatus(n.status)).length
  }, [graph])

  const attemptCount = useMemo(
    () => (graph?.nodes || []).filter((n) => n.kind === "attempt").length,
    [graph],
  )

  if (loading) {
    return <div className="fleet-network fleet-network-empty">Summoning fleet topology…</div>
  }
  if (error) {
    return (
      <div className="fleet-network fleet-network-empty" role="alert">
        Fleet graph unavailable: {error}
      </div>
    )
  }
  if (!graph || graph.nodes.length === 0) {
    return (
      <div className="fleet-network fleet-network-empty">
        No fleet topology yet. Arm a plan and prepare Attempts — seats and evidence will
        constellation here from persisted events.
      </div>
    )
  }

  const architect = graph.nodes.find((n) => n.kind === "architect")
  const architectPos = architect ? positions.get(architect.id) : null
  const rayCount = 16

  return (
    <div className="fleet-network fleet-network-live" data-connection={connection}>
      <div className="fleet-network-hero">
        <p className="fleet-network-stats">
          <strong>{graph.event_count ?? 0}</strong> events ·{" "}
          <strong>{seatsWorking}</strong> seats active ·{" "}
          <strong>{attemptCount}</strong> attempts ·{" "}
          <span data-connection={connection}>{connection}</span>
        </p>
        <div className="fleet-network-plan">
          <code>{graph.plan_id}</code>
          {graph.coordination_pattern ? <span>{graph.coordination_pattern}</span> : null}
        </div>
      </div>

      <svg
        className="fleet-network-canvas"
        viewBox={`0 0 ${VB.w} ${VB.h}`}
        role="img"
        aria-label="Fleet agent network"
      >
        <defs>
          <radialGradient id={`fleet-bg-${uid}`} cx="50%" cy="62%" r="68%">
            <stop offset="0%" stopColor="#1a2436" stopOpacity="0.95" />
            <stop offset="55%" stopColor="#0c1018" stopOpacity="0.9" />
            <stop offset="100%" stopColor="#07090e" stopOpacity="1" />
          </radialGradient>
          <radialGradient id="fleet-fill-architect" cx="35%" cy="30%" r="75%">
            <stop offset="0%" stopColor="#d8e7ff" />
            <stop offset="45%" stopColor="#7aa2e8" />
            <stop offset="100%" stopColor="#2f4f8a" />
          </radialGradient>
          <radialGradient id="fleet-fill-seat" cx="30%" cy="28%" r="75%">
            <stop offset="0%" stopColor="#f3efe6" />
            <stop offset="50%" stopColor="#c4b496" />
            <stop offset="100%" stopColor="#6b5a3e" />
          </radialGradient>
          <radialGradient id="fleet-fill-attempt" cx="35%" cy="30%" r="70%">
            <stop offset="0%" stopColor="#d8ffe8" />
            <stop offset="100%" stopColor="#2f7a52" />
          </radialGradient>
          <radialGradient id="fleet-fill-evidence" cx="35%" cy="30%" r="70%">
            <stop offset="0%" stopColor="#ffe9b8" />
            <stop offset="100%" stopColor="#9a6b1f" />
          </radialGradient>
          <radialGradient id="fleet-fill-task" cx="35%" cy="30%" r="70%">
            <stop offset="0%" stopColor="#e4ddff" />
            <stop offset="100%" stopColor="#4a3f7a" />
          </radialGradient>
          <marker
            id={`fleet-arrow-${uid}`}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="5"
            markerHeight="5"
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#8eb6ff" opacity="0.85" />
          </marker>
          <filter id={`fleet-glow-${uid}`} x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id={`fleet-soft-${uid}`} x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="14" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
            </feMerge>
          </filter>
        </defs>

        <rect width={VB.w} height={VB.h} fill={`url(#fleet-bg-${uid})`} />

        {graph.nodes
          .filter((n) => n.kind === "seat")
          .map((seat) => {
            const pos = positions.get(seat.id)
            if (!pos) return null
            return (
              <circle
                key={`nebula-${seat.id}`}
                cx={pos.x}
                cy={pos.y}
                r={78}
                className="fleet-nebula"
                filter={`url(#fleet-soft-${uid})`}
              />
            )
          })}

        {architectPos
          ? Array.from({ length: rayCount }).map((_, index) => {
              const angle = -Math.PI + (index / Math.max(rayCount - 1, 1)) * Math.PI
              const len = 90 + (index % 3) * 22
              return (
                <line
                  key={`ray-${index}`}
                  x1={architectPos.x}
                  y1={architectPos.y}
                  x2={architectPos.x + Math.cos(angle) * len}
                  y2={architectPos.y + Math.sin(angle) * len * 0.85}
                  className="fleet-ray"
                />
              )
            })
          : null}

        {displayEdges.map((edge, index) => {
          const from = positions.get(edge.from)
          const to = positions.get(edge.to)
          if (!from || !to) return null
          const isFlow = FLOW_EDGE_KINDS.has(edge.kind)
          const path = curvePath(from, to, edge.kind === "agent_communication" ? 0.28 : 0.1)
          const pathId = `edge-${uid}-${index}`
          return (
            <g key={pathId}>
              <path
                id={pathId}
                d={path}
                className={edgeClass(edge.kind)}
                fill="none"
                markerEnd={isFlow ? `url(#fleet-arrow-${uid})` : undefined}
              />
              {isFlow && !reducedMotion ? (
                <circle r="2.6" className="fleet-packet">
                  <animateMotion
                    dur={`${2.4 + (index % 4) * 0.4}s`}
                    repeatCount="indefinite"
                    begin={`${(index % 6) * 0.25}s`}
                    path={path}
                  />
                </circle>
              ) : null}
            </g>
          )
        })}

        {graph.nodes.map((node) => {
          const pos = positions.get(node.id)
          if (!pos) return null
          const selected = selectedId === node.id
          const running = isActiveStatus(node.status) || Boolean(graph.live?.attempt_by_seat?.[node.id])
          const r = nodeRadius(node.kind)
          const live = graph.live?.attempt_by_seat?.[node.id]
          const statusLine =
            live?.status ||
            node.status ||
            (node.kind === "architect" ? (graph.architect?.armed ? "armed" : "coordinating") : null)

          return (
            <g
              key={node.id}
              transform={`translate(${pos.x}, ${pos.y})`}
              className={[
                "fleet-node",
                `fleet-node-${node.kind}`,
                selected ? "is-selected" : "",
                running ? "is-running" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onClick={() => onSelectNode?.(node)}
              role="button"
              tabIndex={0}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault()
                  onSelectNode?.(node)
                }
              }}
            >
              {(running || node.kind === "architect") && (
                <circle
                  r={r + (node.kind === "architect" ? 22 : 14)}
                  className="fleet-node-halo"
                  filter={`url(#fleet-glow-${uid})`}
                />
              )}
              {node.kind === "architect" || node.kind === "seat" ? (
                <circle r={r + 6} className="fleet-node-rim" />
              ) : null}
              <circle r={r} fill={nodeFill(node.kind)} className="fleet-node-core" />
              {(node.kind === "architect" || node.kind === "seat") &&
                Array.from({ length: node.kind === "architect" ? 28 : 14 }).map((_, i) => {
                  const a = (Math.PI * 2 * i) / (node.kind === "architect" ? 28 : 14) + i * 0.2
                  const d = r * (0.25 + (i % 5) * 0.12)
                  return (
                    <circle
                      key={`speckle-${i}`}
                      cx={Math.cos(a) * d}
                      cy={Math.sin(a) * d}
                      r={0.7 + (i % 3) * 0.25}
                      className="fleet-speckle"
                    />
                  )
                })}
              <text
                y={r + 16}
                textAnchor="middle"
                className={node.kind === "architect" ? "fleet-node-title" : "fleet-node-label"}
              >
                {shortLabel(node, node.kind === "architect" ? 28 : 20)}
              </text>
              {statusLine ? (
                <text y={r + 30} textAnchor="middle" className="fleet-node-status">
                  {String(statusLine).slice(0, 28)}
                </text>
              ) : null}
            </g>
          )
        })}
      </svg>

      <div className="fleet-legend" aria-hidden="true">
        <span data-kind="architect">Architect</span>
        <span data-kind="seat">Seat</span>
        <span data-kind="attempt">Attempt</span>
        <span data-kind="evidence">Evidence</span>
        <span data-kind="comm">Flow direction</span>
      </div>
    </div>
  )
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false)
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)")
    const sync = () => setReduced(mq.matches)
    sync()
    mq.addEventListener("change", sync)
    return () => mq.removeEventListener("change", sync)
  }, [])
  return reduced
}

export function FleetAgentInspector({
  node,
  graph,
}: {
  node: FleetGraphNode | null
  graph: FleetGraph | null
}) {
  if (!node) {
    return (
      <aside className="fleet-inspector">
        <h3>Agent inspector</h3>
        <p>Select a node to inspect mandate, attempt, provenance and evidence.</p>
      </aside>
    )
  }
  const live =
    node.kind === "seat" || node.kind === "architect"
      ? graph?.live?.attempt_by_seat?.[node.id]
      : null
  const providerLine = formatProvider(node)

  return (
    <aside className="fleet-inspector" data-testid="fleet-agent-inspector">
      <h3>{node.title || node.role || node.kind}</h3>
      <dl>
        <div>
          <dt>ID</dt>
          <dd>
            <code>{node.id}</code>
          </dd>
        </div>
        <div>
          <dt>Kind</dt>
          <dd>{node.kind}</dd>
        </div>
        {node.role ? (
          <div>
            <dt>Role</dt>
            <dd>{node.role}</dd>
          </div>
        ) : null}
        {node.status ? (
          <div>
            <dt>Status</dt>
            <dd>{node.status}</dd>
          </div>
        ) : null}
        {node.mandate ? (
          <div>
            <dt>Mandate</dt>
            <dd>{node.mandate}</dd>
          </div>
        ) : null}
        {providerLine ? (
          <div>
            <dt>Provider / model</dt>
            <dd>{providerLine}</dd>
          </div>
        ) : null}
        {node.task_id ? (
          <div>
            <dt>Task</dt>
            <dd>
              <code>{node.task_id}</code>
            </dd>
          </div>
        ) : null}
        {node.seat_id ? (
          <div>
            <dt>Seat</dt>
            <dd>
              <code>{node.seat_id}</code>
            </dd>
          </div>
        ) : null}
        {live?.attempt_id ? (
          <div>
            <dt>Live attempt</dt>
            <dd>
              <code>{live.attempt_id}</code> ({live.status || "unknown"})
            </dd>
          </div>
        ) : null}
        {node.run_id ? (
          <div>
            <dt>Run</dt>
            <dd>
              <code>{node.run_id}</code>
            </dd>
          </div>
        ) : null}
      </dl>
    </aside>
  )
}

export function FleetActivityStream({
  edges,
  sequence,
}: {
  edges: FleetGraphEdge[]
  sequence?: number
}) {
  const recent = useMemo(
    () =>
      [...edges]
        .filter((edge) => edge.at_sequence != null)
        .sort((a, b) => Number(b.at_sequence) - Number(a.at_sequence))
        .slice(0, 40),
    [edges],
  )
  return (
    <div className="fleet-activity">
      <h3>Activity</h3>
      <p className="fleet-activity-seq">as_of sequence {sequence ?? "—"}</p>
      {recent.length === 0 ? (
        <p>No sequenced edges yet. Communication edges appear only from real events.</p>
      ) : (
        <ul>
          {recent.map((edge, index) => (
            <li key={`${edge.at_sequence}-${edge.kind}-${index}`}>
              <code>{edge.at_sequence}</code> {edge.kind}
              {edge.event_type ? ` · ${edge.event_type}` : ""} · {edge.from} → {edge.to}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function useFleetGraphPoll(
  fetcher: () => Promise<FleetGraph>,
  enabled: boolean,
  intervalMs = 2500,
) {
  const [graph, setGraph] = useState<FleetGraph | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    let timer: number | undefined
    const tick = async () => {
      setLoading((prev) => prev || graph == null)
      try {
        const next = await fetcher()
        if (cancelled) return
        setGraph({ ...next, connection: "polling" })
        setError(null)
      } catch (err) {
        if (cancelled) return
        setError(err instanceof Error ? err.message : String(err))
        setGraph((prev) =>
          prev ? { ...prev, connection: "stale", live: { ...prev.live, stale: true } } : prev,
        )
      } finally {
        if (!cancelled) setLoading(false)
        if (!cancelled) timer = window.setTimeout(tick, intervalMs)
      }
    }
    void tick()
    return () => {
      cancelled = true
      if (timer) window.clearTimeout(timer)
    }
    
  }, [enabled, fetcher, intervalMs])

  return { graph, error, loading }
}
