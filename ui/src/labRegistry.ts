

export type VisualizationMode = "static" | "inspect" | "replay" | "live" | "resim"

export type RendererPlugin = {
  renderer_id: string
  title: string
  domain: string
  view_kind: string
  ui_component: string
  representation?: string | null
  supports_modes: VisualizationMode[]
  dimensional?: boolean
}

export const RENDERER_PLUGINS: RendererPlugin[] = [
  {
    renderer_id: "molecular.structure_3d",
    title: "Molecule 3D",
    domain: "molecular",
    view_kind: "molecule_3d",
    ui_component: "MoleculeView",
    representation: "molecular_structure",
    supports_modes: ["inspect", "replay", "static"],
    dimensional: true,
  },
  {
    renderer_id: "physics.trajectory_1d",
    title: "Physics trajectory 1D",
    domain: "physics",
    view_kind: "trajectory_2d",
    ui_component: "TrajectoryView",
    supports_modes: ["live", "replay", "inspect", "resim", "static"],
  },
  {
    renderer_id: "physics.trajectory_2d",
    title: "Physics trajectory 2D",
    domain: "physics",
    view_kind: "trajectory_2d",
    ui_component: "TrajectoryView",
    supports_modes: ["live", "replay", "inspect", "resim", "static"],
  },
  {
    renderer_id: "physics.oscillator_phase",
    title: "Oscillator phase",
    domain: "physics",
    view_kind: "trajectory_2d",
    ui_component: "TrajectoryView",
    supports_modes: ["live", "replay", "inspect", "resim"],
  },
  {
    renderer_id: "aiml.training_curves",
    title: "ML training curves",
    domain: "machine_learning",
    view_kind: "chart_2d",
    ui_component: "ChartView",
    representation: "chart",
    supports_modes: ["inspect", "static", "live"],
  },
  {
    renderer_id: "cs.comparison_bars",
    title: "CS comparison bars",
    domain: "computer_science",
    view_kind: "chart_2d",
    ui_component: "ChartView",
    representation: "chart",
    supports_modes: ["inspect", "static"],
  },
  {
    renderer_id: "cs.sort_step_replay",
    title: "CS sort step replay",
    domain: "computer_science",
    view_kind: "algorithm_steps",
    ui_component: "AlgorithmReplayView",
    supports_modes: ["replay", "inspect", "static"],
  },
  {
    renderer_id: "math.equation",
    title: "Equation",
    domain: "mathematics",
    view_kind: "equation",
    ui_component: "EquationView",
    representation: "equation",
    supports_modes: ["inspect", "static"],
  },
  {
    renderer_id: "science.table",
    title: "Data table",
    domain: "science",
    view_kind: "table",
    ui_component: "TableView",
    representation: "table",
    supports_modes: ["inspect", "static"],
  },
  {
    renderer_id: "science.measurement_grid",
    title: "Measurement grid",
    domain: "science",
    view_kind: "table",
    ui_component: "TableView",
    representation: "table",
    supports_modes: ["inspect", "static"],
  },
  {
    renderer_id: "research.structured_report",
    title: "Structured report",
    domain: "research",
    view_kind: "structured_report",
    ui_component: "StructuredReportView",
    supports_modes: ["inspect", "static"],
  },
]

export function getRendererPlugin(rendererId: string): RendererPlugin | undefined {
  return RENDERER_PLUGINS.find((item) => item.renderer_id === rendererId)
}

export function resolveViewKind(args: {
  renderer_id?: string | null
  representation?: string | null
  payload_kind?: string | null
}): string {
  if (args.renderer_id) {
    const plugin = getRendererPlugin(args.renderer_id)
    if (plugin) return plugin.view_kind
  }
  if (args.representation === "molecular_structure") return "molecule_3d"
  if (args.representation === "chart") return "chart_2d"
  if (args.representation === "table") return "table"
  if (args.representation === "equation") return "equation"
  if (args.representation === "program") return "program"
  if (args.payload_kind === "physics_trajectory_artifact") return "trajectory_2d"
  if (args.payload_kind === "cs_step_animation") return "algorithm_steps"
  if (args.payload_kind === "structured_report") return "structured_report"
  if (args.representation === "table") return "table"
  return "unsupported"
}

export const MODE_BADGE_COPY: Record<VisualizationMode, { label: string; honesty: string }> = {
  static: { label: "Static", honesty: "Frozen figure — not a live experiment." },
  inspect: { label: "Inspect", honesty: "Interactive inspection of stored data — not new evidence." },
  replay: { label: "Replay", honesty: "Replaying stored frames — not a physical re-run." },
  live: { label: "Live", honesty: "Progress for an authorized in-process job — simulation ≠ physical experiment." },
  resim: { label: "Resim", honesty: "Parameter change spawns a new authorized computation when gated." },
}
