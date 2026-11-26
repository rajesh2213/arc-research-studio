import { useEffect, useMemo, useRef, useState } from "react"
import { storedArtifact, type ApiFailure } from "./api"
import { MODE_BADGE_COPY, resolveViewKind, type VisualizationMode } from "./labRegistry"
import { asFailure } from "./views"

type Atom = { index: number; element: string; x: number; y: number; z: number }
type Bond = { a: number; b: number; order: number }
type Document = {
  representation: string
  title: string
  evidence_class: string
  coordinate_system: string | null
  units: Record<string, string>
  limitations: string[]
  provenance: { capability_id: string; capability_version: string; input_fingerprint: string; producer: string }
  content_fingerprint: string
  payload: Record<string, unknown>
}

type StoredBody = {
  artifact: { artifact_id: string; digest: string; media_type: string; kind: string; fingerprint: string | null }
  document: Document | null
  unsupported: boolean
  text: string | null
}

const COLORS: Record<string, string> = { H: "#d9d3c7", C: "#3d3a34", N: "#243f8f", O: "#9b2c2c", P: "#c47b16", S: "#c4b000" }

export function projectPoint(atom: Atom, yaw: number, pitch: number, scale: number, panX: number, panY: number): { x: number; y: number; depth: number } {
  const cosYaw = Math.cos(yaw)
  const sinYaw = Math.sin(yaw)
  const cosPitch = Math.cos(pitch)
  const sinPitch = Math.sin(pitch)
  const x = atom.x * cosYaw + atom.z * sinYaw
  const z = -atom.x * sinYaw + atom.z * cosYaw
  const y = atom.y * cosPitch - z * sinPitch
  const depth = atom.y * sinPitch + z * cosPitch
  return { x: 160 + panX + x * scale, y: 140 + panY - y * scale, depth }
}

export function structureProblems(document: Document): string[] {
  if (document.representation !== "molecular_structure") return []
  const payload = document.payload
  const atoms = Array.isArray(payload.atoms) ? payload.atoms as Atom[] : []
  const bonds = Array.isArray(payload.bonds) ? payload.bonds as Bond[] : []
  const indexes = new Set(atoms.map((atom) => atom.index))
  const problems: string[] = []
  if (document.units.length !== "angstrom") problems.push("Coordinates are not labeled in angstroms.")
  if (document.coordinate_system !== "right_handed_cartesian") problems.push("The coordinate system is not the declared right-handed frame.")
  if (indexes.size !== atoms.length) problems.push("Atom indexes are not unique.")
  for (const bond of bonds) {
    if (!indexes.has(bond.a) || !indexes.has(bond.b) || bond.a === bond.b) problems.push("A bond does not reference the stored atoms.")
  }
  return problems
}

export function ScientificView({ name, runId, artifactId }: { name: string; runId: string; artifactId: string }) {
  const [body, setBody] = useState<StoredBody | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setBody(null)
    setError(null)
    storedArtifact(name, runId, artifactId, controller.signal).then((value) => {
      if (!controller.signal.aborted) setBody(value as StoredBody)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(asFailure(reason))
    })
    return () => controller.abort()
  }, [name, runId, artifactId])

  return (
    <section>
      <div className="bar">
        <h1>Scientific artifact</h1>
        <a className="button quiet" href={`#/p/${name}/run/${runId}`}>Back to run</a>
      </div>
      <p><code>{artifactId}</code></p>
      {error ? <p className="alert" role="alert">{error.message}</p> : null}
      {body === null && error === null ? <p>Loading artifact…</p> : null}
      {body ? <Renderer body={body} /> : null}
    </section>
  )
}

export function ModeBadge({ mode }: { mode: VisualizationMode | string }) {
  const key = (mode in MODE_BADGE_COPY ? mode : "inspect") as VisualizationMode
  const copy = MODE_BADGE_COPY[key]
  return (
    <span className="mode-badge" title={copy.honesty} data-mode={key}>
      <strong>{copy.label}</strong>
      <span className="muted"> · {copy.honesty}</span>
    </span>
  )
}

function Renderer({ body }: { body: StoredBody }) {
  const document = body.document
  if (!document || body.unsupported) {
    return (
      <div className="panel">
        <h2>Unsupported format</h2>
        <p className="muted">{body.artifact.media_type} · {body.artifact.kind}</p>
        <p>No renderer is registered for this artifact. The digest is <code>{body.artifact.digest}</code>.</p>
        {body.text ? <button type="button" onClick={() => download(body.text || "", "artifact.txt")}>Download text</button> : <p className="muted">This artifact has no text download.</p>}
      </div>
    )
  }
  const viewKind = resolveViewKind({ representation: document.representation })
  return (
    <div>
      <p><ModeBadge mode="inspect" /></p>
      <Metadata document={document} digest={body.artifact.digest} />
      {viewKind === "molecule_3d" ? <MoleculeView document={document} /> : null}
      {viewKind === "table" || document.representation === "table" ? <TableView document={document} /> : null}
      {viewKind === "chart_2d" ? <ChartView document={document} /> : null}
      {viewKind === "equation" ? <EquationView document={document} /> : null}
      {document.representation === "program" ? <ProgramView document={document} /> : null}
      {viewKind === "unsupported" && document.representation !== "program" && document.representation !== "table" ? (
        <div className="panel"><h2>Unsupported format</h2><p>No renderer is registered for {document.representation}.</p></div>
      ) : null}
    </div>
  )
}

function Metadata({ document, digest }: { document: Document; digest: string }) {
  const length = document.units.length
  return (
    <div className="panel">
      <h2>{document.title}</h2>
      <p>Evidence class <code>{document.evidence_class}</code>. A rendered figure is not a scientific conclusion.</p>
      <p>Coordinate system {document.coordinate_system || "not declared"}{length ? ` · length unit ${length}` : ""}.</p>
      <p className="muted">Producer {document.provenance.producer} · {document.provenance.capability_id} {document.provenance.capability_version}</p>
      <p className="muted">Content fingerprint <code>{document.content_fingerprint}</code></p>
      <p className="muted">Artifact digest <code>{digest}</code></p>
      <ul>{document.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
    </div>
  )
}

export function MoleculeView({ document }: { document: Document }) {
  const atoms = (document.payload.atoms as Atom[]) || []
  const bonds = (document.payload.bonds as Bond[]) || []
  const problems = structureProblems(document)
  const [yaw, setYaw] = useState(0.4)
  const [pitch, setPitch] = useState(0.3)
  const [scale, setScale] = useState(80)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [selected, setSelected] = useState<number | null>(atoms[0]?.index ?? null)
  const drag = useRef<{ x: number; y: number; yaw: number; pitch: number; pan: boolean } | null>(null)
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const projected = useMemo(() => atoms.map((atom) => ({ atom, point: projectPoint(atom, yaw, pitch, scale, pan.x, pan.y) })), [atoms, yaw, pitch, scale, pan])

  useEffect(() => {
    const node = canvas.current
    if (!node) return
    const context = node.getContext("2d")
    if (!context) return
    context.clearRect(0, 0, node.width, node.height)
    context.fillStyle = "#fffdf8"
    context.fillRect(0, 0, node.width, node.height)
    const byIndex = new Map(projected.map((item) => [item.atom.index, item.point]))
    context.strokeStyle = "#5e584e"
    context.lineWidth = 2
    for (const bond of bonds) {
      const left = byIndex.get(bond.a)
      const right = byIndex.get(bond.b)
      if (!left || !right) continue
      context.beginPath()
      context.moveTo(left.x, left.y)
      context.lineTo(right.x, right.y)
      context.stroke()
    }
    for (const item of projected) {
      context.beginPath()
      context.fillStyle = COLORS[item.atom.element] || "#6b655c"
      context.arc(item.point.x, item.point.y, item.atom.index === selected ? 12 : 9, 0, Math.PI * 2)
      context.fill()
      context.strokeStyle = "#1c1915"
      context.stroke()
    }
  }, [projected, bonds, selected])

  const chosen = atoms.find((atom) => atom.index === selected) || null
  return (
    <div className="panel">
      <h2>Structure</h2>
      {problems.map((item) => <p key={item} className="alert" role="alert">{item}</p>)}
      <canvas
        ref={canvas}
        width={320}
        height={280}
        aria-label="Molecular structure"
        onPointerDown={(event) => { drag.current = { x: event.clientX, y: event.clientY, yaw, pitch, pan: event.shiftKey } }}
        onPointerMove={(event) => {
          const start = drag.current
          if (!start) return
          const dx = event.clientX - start.x
          const dy = event.clientY - start.y
          if (start.pan) setPan({ x: dx, y: dy })
          else { setYaw(start.yaw + dx * 0.01); setPitch(start.pitch + dy * 0.01) }
        }}
        onPointerUp={(event) => {
          drag.current = null
          const hit = projected.find((item) => Math.hypot(item.point.x - event.nativeEvent.offsetX, item.point.y - event.nativeEvent.offsetY) < 14)
          if (hit) setSelected(hit.atom.index)
        }}
      />
      <div className="actions">
        <button type="button" onClick={() => setScale((value) => Math.min(160, value + 10))}>Zoom in</button>
        <button type="button" onClick={() => setScale((value) => Math.max(30, value - 10))}>Zoom out</button>
        <button type="button" onClick={() => setYaw((value) => value + 0.5)}>Rotate</button>
        <button type="button" onClick={() => setPan((value) => ({ x: value.x + 10, y: value.y }))}>Pan</button>
        <button type="button" onClick={() => { setYaw(0.4); setPitch(0.3); setScale(80); setPan({ x: 0, y: 0 }) }}>Reset view</button>
      </div>
      <p>View scale {scale}. Pan {pan.x}, {pan.y}. Yaw {yaw.toFixed(1)}.</p>
      <p className="muted">Drag to rotate. Hold Shift and drag to pan. The length unit stays {document.units.length || "unlabeled"}.</p>
      <div className="actions">
        {atoms.map((atom) => (
          <button key={atom.index} type="button" onClick={() => setSelected(atom.index)}>Inspect {atom.element} {atom.index}</button>
        ))}
      </div>
      {chosen ? (
        <p>Atom {chosen.index} · {chosen.element} · {chosen.x}, {chosen.y}, {chosen.z} {document.units.length}</p>
      ) : <p className="muted">No atom is selected.</p>}
      <ul>
        {bonds.map((bond) => <li key={`${bond.a}-${bond.b}`}>Bond {bond.a}–{bond.b} · order {bond.order}</li>)}
      </ul>
    </div>
  )
}

export function TableView({ document }: { document: Document }) {
  const columns = document.payload.columns as string[]
  const rows = document.payload.rows as (string | number)[][]
  return (
    <div className="panel">
      <h2>Table</h2>
      <table>
        <thead><tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, cellIndex) => <td key={cellIndex}>{String(cell)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

type ChartPoint = { label: string; value: number }
type ChartCurve = { id?: string; label: string; points: ChartPoint[]; color?: string }

const CHART_COLORS = ["#0f4c4a", "#9b2c2c", "#243f8f", "#c47b16"]

function chartCurvesFromPayload(payload: Record<string, unknown>): ChartCurve[] {
  if (Array.isArray(payload.curves)) {
    return (payload.curves as ChartCurve[]).filter((item) => Array.isArray(item.points) && item.points.length > 0)
  }
  const metrics = payload.metrics
  if (metrics && typeof metrics === "object" && !Array.isArray(metrics)) {
    return Object.entries(metrics as Record<string, unknown>)
      .filter(([, values]) => Array.isArray(values) && values.length > 0)
      .map(([label, values], index) => ({
        id: label,
        label,
        color: CHART_COLORS[index % CHART_COLORS.length],
        points: (values as number[]).map((value, pointIndex) => ({
          label: `e${pointIndex + 1}`,
          value: Number(value),
        })),
      }))
  }
  const series = payload.series
  if (Array.isArray(series) && series.length > 0) {
    return [{ id: "series", label: "series", points: series as ChartPoint[] }]
  }
  return []
}

export function ChartView({ document }: { document: Document }) {
  const curves = chartCurvesFromPayload(document.payload)
  const flat = curves.flatMap((curve) => curve.points)
  const peak = Math.max(...flat.map((item) => Math.abs(item.value)), 1)

  if (curves.length === 0) {
    return (
      <div className="panel">
        <h2>Chart</h2>
        <p className="muted">No chart points in this document. ARC does not fabricate curve data.</p>
      </div>
    )
  }

  const width = 320
  const height = 160
  const plotBottom = 130

  return (
    <div className="panel">
      <h2>Chart</h2>
      {curves.length > 1 ? <p className="muted">{curves.length} series · multi-metric training view</p> : null}
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Chart">
        {curves.map((curve, curveIndex) => {
          const step = Math.max(4, (width - 40) / Math.max(curve.points.length, 1))
          const color = curve.color || CHART_COLORS[curveIndex % CHART_COLORS.length]
          return curve.points.map((item, index) => {
            const barHeight = Math.abs(item.value) / peak * 100
            const x = 20 + index * step + curveIndex * 2
            return (
              <rect
                key={`${curve.id || curve.label}-${item.label}`}
                x={x}
                y={plotBottom - barHeight}
                width={Math.max(2, step * 0.35)}
                height={barHeight}
                fill={color}
                opacity={curves.length > 1 ? 0.85 : 1}
              />
            )
          })
        })}
      </svg>
      <ul>
        {curves.map((curve) => (
          <li key={curve.id || curve.label}>
            {curve.label}
            {curve.points.length > 0 ? `: ${curve.points[0].value} … ${curve.points[curve.points.length - 1].value}` : ""}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function EquationView({ document }: { document: Document }) {
  return (
    <div className="panel">
      <h2>Equation</h2>
      <pre>{String(document.payload.expression)}</pre>
      <p className="muted">This view does not evaluate the expression.</p>
    </div>
  )
}

export function ProgramView({ document }: { document: Document }) {
  return (
    <div className="panel">
      <h2>Program</h2>
      <p className="muted">{String(document.payload.language)}. This view does not execute the program.</p>
      <pre>{String(document.payload.source)}</pre>
    </div>
  )
}

export function TrajectoryView({
  payload,
  rendererId,
}: {
  payload: Record<string, unknown>
  rendererId?: string | null
}) {
  const series = Array.isArray(payload.series) ? payload.series as { t?: number; x?: number; y?: number; v?: number }[] : []
  const rid = rendererId || String(payload.renderer_id || "")
  const modelId = String(payload.model_id || "model")
  const phaseMode =
    rid === "physics.oscillator_phase"
    || modelId.includes("harmonic")
    || (series.length > 0 && series.some((row) => row.v !== undefined) && series.every((row) => row.y === undefined))

  const xs = series.map((row) => Number(row.x ?? 0))
  const ys = series.map((row) => Number(row.y ?? row.v ?? 0))
  const peakX = Math.max(...xs.map((value) => Math.abs(value)), 1)
  const peakY = Math.max(...ys.map((value) => Math.abs(value)), 1)

  return (
    <div className="panel">
      <h2>{phaseMode ? "Phase trajectory" : "Trajectory"}</h2>
      <p className="muted">
        {modelId} · {series.length} samples · {phaseMode ? "x–v phase view" : "time series"} · simulation ≠ physical experiment
      </p>
      <svg viewBox="0 0 320 120" role="img" aria-label={phaseMode ? "Phase plot" : "Trajectory"}>
        {phaseMode ? (
          series.map((row, index) => {
            const px = 20 + (Number(row.x ?? 0) / peakX + 1) * 0.5 * 280
            const py = 110 - (Number(row.v ?? 0) / peakY + 1) * 0.5 * 90
            return <circle key={index} cx={px} cy={py} r={2} fill="#0f4c4a" />
          })
        ) : (
          series.map((row, index) => {
            const height = Math.abs(Number(row.x ?? 0)) / peakX * 90
            return <rect key={index} x={10 + index * Math.max(4, 300 / Math.max(series.length, 1))} y={110 - height} width="3" height={height} fill="#0f4c4a" />
          })
        )}
      </svg>
      <ul>
        {series.slice(0, 5).map((row, index) => (
          <li key={index}>
            t={String(row.t)} · x={String(row.x)}
            {row.y !== undefined ? ` · y=${String(row.y)}` : ""}
            {row.v !== undefined ? ` · v=${String(row.v)}` : ""}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function AlgorithmReplayView({ payload }: { payload: Record<string, unknown> }) {
  const frames = Array.isArray(payload.frames) ? payload.frames as { array?: number[]; event?: string }[] : []
  const [index, setIndex] = useState(0)
  const frame = frames[Math.min(index, Math.max(frames.length - 1, 0))] || { array: [], event: "empty" }
  const values = Array.isArray(frame.array) ? frame.array : []
  return (
    <div className="panel">
      <h2>Algorithm replay</h2>
      <p className="muted">Frame {index + 1}/{frames.length || 0} · {String(frame.event || "")}. Visualization aid only.</p>
      <p><code>[{values.join(", ")}]</code></p>
      <div className="actions">
        <button type="button" onClick={() => setIndex((value) => Math.max(0, value - 1))} disabled={index <= 0}>Previous</button>
        <button type="button" onClick={() => setIndex((value) => Math.min(frames.length - 1, value + 1))} disabled={index >= frames.length - 1}>Next</button>
        <button type="button" onClick={() => setIndex(0)}>Reset</button>
      </div>
    </div>
  )
}

function download(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }))
  const link = window.document.createElement("a")
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
