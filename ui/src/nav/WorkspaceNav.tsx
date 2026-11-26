import { Icon } from "../icons"
import { NavIcons } from "../icons"
import type { ProjectSummary } from "../types"
import type { Route } from "../shell/routes"
import { PRIMARY_NAV, projectNavHref } from "./primaryNav"

export function WorkspacePrimaryNav({
  project,
  route,
  navCollapsed,
}: {
  project: string
  route: Route
  navCollapsed: boolean
}) {
  return (
    <nav aria-label="Workspace">
      {PRIMARY_NAV.map((item) => {
        const href = projectNavHref(project, item.segment)
        const active = item.isActive(route)
        return (
          <a
            key={item.id}
            href={href}
            className={active ? "nav-link active" : "nav-link"}
            title={item.title}
          >
            <Icon icon={item.icon} />
            {!navCollapsed ? <span>{item.label}</span> : null}
          </a>
        )
      })}
    </nav>
  )
}

export function WorkspaceSwitcher({
  project,
  workspaces,
  navCollapsed,
  researchPending,
  onNewResearch,
}: {
  project: string | null
  workspaces: ProjectSummary[] | null
  navCollapsed: boolean
  researchPending: boolean
  onNewResearch: () => void
}) {
  return (
    <div className="nav-workspace">
      {!navCollapsed ? <div className="nav-section">Workspace</div> : null}
      <label className="sr-only" htmlFor="workspace-switcher">
        Workspace
      </label>
      <select
        id="workspace-switcher"
        className="nav-workspace-select"
        value={project || ""}
        title={project || "Select workspace"}
        onChange={(event) => {
          const name = event.target.value
          if (!name) {
            location.hash = "#/"
            return
          }
          location.hash = `#/p/${encodeURIComponent(name)}/chat`
        }}
      >
        <option value="">All workspaces…</option>
        {(workspaces || []).map((item) => (
          <option key={item.name} value={item.name}>
            {item.name}
          </option>
        ))}
      </select>
      {!project ? (
        <a className="nav-link" href="#/new" title="New workspace">
          <Icon icon={NavIcons.plus} />
          {!navCollapsed ? <span>New workspace</span> : null}
        </a>
      ) : (
        <button
          type="button"
          className="nav-link nav-link-button"
          onClick={() => void onNewResearch()}
          disabled={researchPending}
          title="New research"
        >
          <Icon icon={NavIcons.plus} />
          {!navCollapsed ? <span>{researchPending ? "Starting…" : "New research"}</span> : null}
        </button>
      )}
    </div>
  )
}