import { parseHashQuery } from "../routes"

export type StudioSection =
  | "overview"
  | "architect"
  | "hypotheses"
  | "workstreams"
  | "experiments"
  | "evidence"
  | "synthesis"
  | "evaluations"
  | "activity"

export const STUDIO_SECTIONS: { id: StudioSection; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "architect", label: "Architect" },
  { id: "hypotheses", label: "Hypotheses" },
  { id: "workstreams", label: "Workstreams" },
  { id: "experiments", label: "Experiments" },
  { id: "evidence", label: "Evidence" },
  { id: "synthesis", label: "Synthesis" },
  { id: "evaluations", label: "Evaluations" },
  { id: "activity", label: "Activity" },
]

export function studioHref(
  project: string,
  section: StudioSection,
  opts?: { programId?: string | null; conversationId?: string | null; resourceId?: string | null },
): string {
  const params = new URLSearchParams()
  if (opts?.programId) params.set("program", opts.programId)
  if (opts?.conversationId) params.set("conversation", opts.conversationId)
  if (opts?.resourceId) params.set("resource", opts.resourceId)
  const q = params.toString()
  return `#/p/${encodeURIComponent(project)}/studio/${section}${q ? `?${q}` : ""}`
}

export function chatWithProgramHref(
  project: string,
  opts?: { programId?: string | null; conversationId?: string | null },
): string {
  const params = new URLSearchParams()
  if (opts?.programId) params.set("program", opts.programId)
  const base = opts?.conversationId
    ? `#/p/${encodeURIComponent(project)}/chat/${encodeURIComponent(opts.conversationId)}`
    : `#/p/${encodeURIComponent(project)}/chat`
  const q = params.toString()
  return q ? `${base}?${q}` : base
}

export function readStudioContextFromHash(): {
  programId: string | null
  conversationId: string | null
  resourceId: string | null
  planId: string | null
} {
  const query = parseHashQuery()
  const programId = query.get("program")
  const conversationId = query.get("conversation")
  const resourceId = query.get("resource")
  const planId = query.get("plan")
  return {
    programId: programId && programId.startsWith("prog-") ? programId : null,
    conversationId: conversationId && conversationId.startsWith("conv-") ? conversationId : null,
    resourceId: resourceId || null,
    planId: planId && planId.startsWith("aplan-") ? planId : null,
  }
}
