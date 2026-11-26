import type { StudioSection } from "../studio"

export type Route =
  | { kind: "list" }
  | { kind: "create" }
  | { kind: "project"; project: string }
  | { kind: "settings"; project: string }
  | { kind: "ask"; project: string }
  | { kind: "chat"; project: string; conversationId?: string }
  | { kind: "studio"; project: string; section: StudioSection }
  | { kind: "fleet"; project: string }
  | { kind: "lab"; project: string; runId?: string; conversationId?: string }
  | { kind: "experiments"; project: string }
  | { kind: "artifacts"; project: string }
  | { kind: "compare"; project: string }
  | { kind: "run"; project: string; runId: string }
  | { kind: "report"; project: string; runId: string }
  | { kind: "artifact"; project: string; runId: string; artifactType: string; artifactId: string }
  | { kind: "stored"; project: string; runId: string; artifactId: string }
  | { kind: "structure" }

export function projectFromRoute(route: Route): string | null {
  if ("project" in route && typeof route.project === "string") return route.project
  return null
}

export function readRoute(): Route {
  const raw = location.hash.replace(/^#/, "") || "/"
  const pathOnly = raw.includes("?") ? raw.slice(0, raw.indexOf("?")) : raw
  const query = raw.includes("?") ? new URLSearchParams(raw.slice(raw.indexOf("?") + 1)) : new URLSearchParams()
  const parts = pathOnly.split("/").filter(Boolean)
  if (parts.length === 0) return { kind: "list" }
  if (parts[0] === "new") return { kind: "create" }
  if (parts[0] === "structure") return { kind: "structure" }
  if (parts[0] === "p" && parts[1]) {
    const project = decodeURIComponent(parts[1])
    if (parts[2] === "ask") return { kind: "ask", project }
    if (parts[2] === "chat" && parts[3]) return { kind: "chat", project, conversationId: decodeURIComponent(parts[3]) }
    if (parts[2] === "chat") return { kind: "chat", project }
    if (parts[2] === "fleet" && !parts[3]) return { kind: "fleet", project }
    if (parts[2] === "studio") {
      const sectionRaw = parts[3] || "overview"
      const allowed: StudioSection[] = [
        "overview",
        "architect",
        "hypotheses",
        "workstreams",
        "experiments",
        "evidence",
        "synthesis",
        "evaluations",
        "activity",
      ]
      const section = (allowed.includes(sectionRaw as StudioSection)
        ? sectionRaw
        : "overview") as StudioSection
      return { kind: "studio", project, section }
    }
    if (parts[2] === "lab" && parts[3] === "run" && parts[4]) {
      const conversationRaw = query.get("conversation")
      const conversationId = conversationRaw ? decodeURIComponent(conversationRaw) : undefined
      return { kind: "lab", project, runId: decodeURIComponent(parts[4]), conversationId }
    }
    if (parts[2] === "lab") return { kind: "lab", project }
    if ((parts[2] === "history" || parts[2] === "experiments") && !parts[3]) {
      return { kind: "experiments", project }
    }
    if (parts[2] === "artifacts" && !parts[3]) return { kind: "artifacts", project }
    if (parts[2] === "compare" && !parts[3]) return { kind: "compare", project }
    if (parts[2] === "settings" && !parts[3]) return { kind: "settings", project }
    if (parts[2] === "run" && parts[3] && parts[4] === "report" && !parts[5]) {
      return { kind: "report", project, runId: decodeURIComponent(parts[3]) }
    }
    if (parts[2] === "run" && parts[3] && parts[4] === "stored" && parts[5] && !parts[6]) {
      return { kind: "stored", project, runId: decodeURIComponent(parts[3]), artifactId: decodeURIComponent(parts[5]) }
    }
    if (parts[2] === "run" && parts[3] && parts[4] === "artifact" && parts[5] && parts[6]) {
      return { kind: "artifact", project, runId: decodeURIComponent(parts[3]), artifactType: decodeURIComponent(parts[5]), artifactId: decodeURIComponent(parts[6]) }
    }
    if (parts[2] === "run" && parts[3]) return { kind: "run", project, runId: decodeURIComponent(parts[3]) }
    return { kind: "project", project }
  }
  return { kind: "list" }
}