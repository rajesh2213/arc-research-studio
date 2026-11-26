

import { getRendererPlugin, resolveViewKind, type VisualizationMode } from "../labRegistry"

export type LabPanelDraft = {
  panel_id: string
  title: string
  renderer_id: string
  visualization_mode: VisualizationMode | string
  view_kind?: string
  artifact_ref?: Record<string, unknown> | null
  document?: Record<string, unknown> | null
  payload?: Record<string, unknown> | null
  progress?: Record<string, unknown> | null
  honesty?: string[]
  unsupported?: boolean
}

const REPRESENTATION_RENDERERS: Record<string, string> = {
  molecular_structure: "molecular.structure_3d",
  table: "science.table",
  chart: "aiml.training_curves",
  equation: "math.equation",
}

const PAYLOAD_KIND_RENDERERS: Record<string, string> = {
  physics_trajectory_artifact: "physics.trajectory_1d",
  cs_step_animation: "cs.sort_step_replay",
  structured_report: "research.structured_report",
}

const LIVE_VIEW_RENDERERS: Record<string, string> = {
  plot_2d: "physics.trajectory_1d",
  scene_3d: "molecular.structure_3d",
  metrics: "science.measurement_grid",
  table: "science.table",
}

export function resolveRendererId(args: {
  renderer_id?: string | null
  representation?: string | null
  payload_kind?: string | null
  view_kind?: string | null
  artifact_kind?: string | null
}): { renderer_id: string | null; source: string } {
  if (args.renderer_id && getRendererPlugin(args.renderer_id)) {
    return { renderer_id: args.renderer_id, source: "renderer_id" }
  }
  if (args.payload_kind && PAYLOAD_KIND_RENDERERS[args.payload_kind]) {
    return { renderer_id: PAYLOAD_KIND_RENDERERS[args.payload_kind], source: "payload_kind" }
  }
  if (args.representation && REPRESENTATION_RENDERERS[args.representation]) {
    let renderer_id = REPRESENTATION_RENDERERS[args.representation]
    if (args.representation === "chart") {
      
      if (args.renderer_id === "cs.comparison_bars") renderer_id = "cs.comparison_bars"
    }
    return { renderer_id, source: "representation" }
  }
  if (args.view_kind && LIVE_VIEW_RENDERERS[args.view_kind]) {
    return { renderer_id: LIVE_VIEW_RENDERERS[args.view_kind], source: "live_view_kind" }
  }
  const kind = (args.artifact_kind || "").toLowerCase()
  if (["table", "measurement_grid", "observation_grid"].includes(kind)) {
    return { renderer_id: "science.measurement_grid", source: "artifact_kind" }
  }
  if (["chart", "curve", "training_curve"].includes(kind)) {
    return { renderer_id: "aiml.training_curves", source: "artifact_kind" }
  }
  if (["trajectory", "physics_trajectory"].includes(kind)) {
    return { renderer_id: "physics.trajectory_1d", source: "artifact_kind" }
  }
  if (["structure", "molecule", "molecular_structure"].includes(kind)) {
    return { renderer_id: "molecular.structure_3d", source: "artifact_kind" }
  }
  if (["report", "structured_report"].includes(kind)) {
    return { renderer_id: "research.structured_report", source: "artifact_kind" }
  }
  return { renderer_id: null, source: "unsupported" }
}

export function panelFromStoredArtifact(args: {
  project: string
  runId: string
  artifactId: string
  kind: string
  storedBody: Record<string, unknown>
}): LabPanelDraft {
  const storedBody = args.storedBody
  const document = storedBody.document as Record<string, unknown> | null | undefined
  const unsupported = Boolean(storedBody.unsupported)
  const representation = document && typeof document.representation === "string" ? document.representation : ""
  const capability = document && typeof document === "object"
    ? String((document.provenance as { capability_id?: string } | undefined)?.capability_id || "")
    : ""

  let { renderer_id, source } = resolveRendererId({
    representation: representation || null,
    artifact_kind: args.kind,
  })

  if (representation === "chart" && capability.startsWith("cs:")) {
    renderer_id = "cs.comparison_bars"
  }

  const artifact_ref = { artifact_id: args.artifactId, run_id: args.runId, kind: args.kind }

  if (unsupported || !document || !renderer_id) {
    return {
      panel_id: `panel-artifact-${args.artifactId}`,
      title: args.artifactId,
      renderer_id: renderer_id || "unknown",
      visualization_mode: "inspect",
      artifact_ref,
      unsupported: true,
      honesty: [
        "No registered renderer could load this artifact body.",
        `Resolution source: ${source}.`,
      ],
      view_kind: "unsupported",
    }
  }

  return {
    panel_id: `panel-artifact-${args.artifactId}`,
    title: String(document.title || args.artifactId),
    renderer_id,
    visualization_mode: "inspect",
    artifact_ref,
    document,
    honesty: Array.isArray(document.limitations)
      ? (document.limitations as string[]).slice(0, 4)
      : [],
    view_kind: resolveViewKind({ renderer_id, representation }),
  }
}

export function panelFromLiveFrame(frame: Record<string, unknown>, index = 0): LabPanelDraft {
  const view_kind = String(frame.view_kind || "")
  const payload = (frame.payload && typeof frame.payload === "object"
    ? frame.payload
    : {}) as Record<string, unknown>
  const payload_kind = String(payload.kind || "")
  const renderer_hint = String(payload.renderer_id || "")

  let { renderer_id, source } = resolveRendererId({
    renderer_id: renderer_hint || null,
    payload_kind: payload_kind || null,
    view_kind: view_kind || null,
  })

  if (payload_kind === "physics_trajectory_artifact" && getRendererPlugin(renderer_hint)) {
    renderer_id = renderer_hint
  }

  if (!renderer_id) {
    return {
      panel_id: `panel-live-${index}`,
      title: `${String(frame.domain || "session")} · ${view_kind || "unknown"}`,
      renderer_id: "unknown",
      visualization_mode: "live",
      payload,
      unsupported: true,
      view_kind: "unsupported",
      honesty: [`No renderer for live view_kind=${view_kind} (source=${source}).`],
    }
  }

  const visualization_mode = (payload.visualization_mode as VisualizationMode) || (view_kind === "plot_2d" ? "live" : "inspect")

  return {
    panel_id: `panel-live-${view_kind}-${index}`,
    title: `${String(frame.domain || "session")} · ${view_kind}`,
    renderer_id,
    visualization_mode,
    payload,
    progress: {
      progress_pct: frame.progress_pct,
      event: frame.event,
      job_id: frame.job_id,
      partial: frame.partial,
    },
    honesty: frame.honesty_badge ? [String(frame.honesty_badge)] : [],
    view_kind: resolveViewKind({ renderer_id, payload_kind }),
  }
}