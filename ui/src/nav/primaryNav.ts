import {
  Beaker,
  Clock3,
  Library,
  MessageSquare,
  Network,
  Settings,
} from "lucide-react"
import type { LucideIcon } from "lucide-react"
import type { Route } from "../shell/routes"

export type PrimaryNavItem = {
  id: string
  label: string
  title: string
  icon: LucideIcon
  segment: string
  isActive: (route: Route) => boolean
}

export function projectNavHref(project: string, segment: string): string {
  return `#/p/${encodeURIComponent(project)}/${segment}`
}

export const PRIMARY_NAV: PrimaryNavItem[] = [
  {
    id: "research",
    label: "Research",
    title: "Research conversation",
    icon: MessageSquare,
    segment: "chat",
    isActive: (route) => route.kind === "chat" || route.kind === "project" || route.kind === "ask",
  },
  {
    id: "fleet",
    label: "Fleet",
    title: "Fleet operations",
    icon: Network,
    segment: "fleet",
    isActive: (route) =>
      route.kind === "fleet" ||
      (route.kind === "studio" && route.section === "architect"),
  },
  {
    id: "experiments",
    label: "Experiments",
    title: "Laboratory",
    icon: Beaker,
    segment: "lab",
    isActive: (route) => route.kind === "lab",
  },
  {
    id: "library",
    label: "Library",
    title: "Indexed corpus and stored artifacts",
    icon: Library,
    segment: "artifacts",
    isActive: (route) => route.kind === "artifacts",
  },
  {
    id: "history",
    label: "Runs",
    title: "Past experiment runs and comparisons",
    icon: Clock3,
    segment: "experiments",
    isActive: (route) => route.kind === "experiments",
  },
  {
    id: "settings",
    label: "Settings",
    title: "Workspace settings",
    icon: Settings,
    segment: "settings",
    isActive: (route) => route.kind === "settings",
  },
]
