import { getRendererPlugin, resolveViewKind, type VisualizationMode } from "../../labRegistry"
import {
  AlgorithmReplayView,
  ChartView,
  EquationView,
  ModeBadge,
  MoleculeView,
  TableView,
  TrajectoryView,
} from "../../visualize"
import { StructuredReportView } from "./StructuredReportView"
import { UnsupportedPanel } from "./UnsupportedPanel"

export type LabPanelProps = {
  panel: {
    panel_id: string
    title: string
    renderer_id: string
    visualization_mode: string
    artifact_ref?: Record<string, unknown> | null
    document?: Record<string, unknown> | null
    payload?: Record<string, unknown> | null
    honesty?: string[]
    unsupported?: boolean
    view_kind?: string
  }
  showChrome?: boolean
  onResim?: () => void
  pending?: boolean
}

type PanelDocument = {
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

export function LabPanelRenderer({ panel, showChrome = true, onResim, pending }: LabPanelProps) {
  const mode = (panel.visualization_mode || "inspect") as VisualizationMode
  const plugin = getRendererPlugin(panel.renderer_id)
  const viewKind = panel.view_kind || resolveViewKind({
    renderer_id: panel.renderer_id,
    representation: panel.document ? String((panel.document as { representation?: string }).representation || "") : null,
    payload_kind: panel.payload ? String((panel.payload as { kind?: string }).kind || "") : null,
  })

  const document = panel.document as PanelDocument | null
  const hasBody = Boolean(document) || Boolean(panel.payload)
  const unsupported = Boolean(panel.unsupported) || viewKind === "unsupported" || !hasBody

  if (unsupported || viewKind === "unsupported") {
    return (
      <UnsupportedPanel
        title={panel.title}
        rendererId={panel.renderer_id}
        detail={panel.honesty?.[0]}
      />
    )
  }

  return (
    <div data-testid={`lab-panel-${panel.panel_id}`}>
      {showChrome ? (
        <div className="panel">
          <h2>{panel.title}</h2>
          <p><ModeBadge mode={mode} /></p>
          <p className="muted">
            Renderer <code>{panel.renderer_id}</code>
            {plugin ? ` · ${plugin.domain}` : ""} · view {viewKind}
          </p>
          {panel.artifact_ref ? (
            <p className="muted">Artifact ref <code>{JSON.stringify(panel.artifact_ref)}</code></p>
          ) : null}
          <ul>{(panel.honesty || []).map((item) => <li key={item}>{item}</li>)}</ul>
          {onResim ? (
            <button type="button" onClick={onResim} disabled={pending}>{pending ? "Resimming…" : "Resim"}</button>
          ) : null}
        </div>
      ) : null}
      {viewKind === "molecule_3d" && document ? <MoleculeView document={document} /> : null}
      {viewKind === "table" && document ? <TableView document={document} /> : null}
      {viewKind === "chart_2d" && document ? <ChartView document={document} /> : null}
      {viewKind === "equation" && document ? <EquationView document={document} /> : null}
      {viewKind === "trajectory_2d" && panel.payload ? (
        <TrajectoryView
          payload={panel.payload}
          rendererId={panel.renderer_id}
        />
      ) : null}
      {viewKind === "algorithm_steps" && panel.payload ? <AlgorithmReplayView payload={panel.payload} /> : null}
      {viewKind === "structured_report" && (panel.payload || document) ? (
        <StructuredReportView payload={(panel.payload || document?.payload || {}) as Record<string, unknown>} />
      ) : null}
    </div>
  )
}