import { ArcMark, Icon, NavIcons } from "../icons"
import type { ProjectSummary } from "../types"
import type { Theme } from "../theme"
import type { Route } from "../shell/routes"
import { WorkspacePrimaryNav, WorkspaceSwitcher } from "./WorkspaceNav"

type ShellSidebarProps = {
  route: Route
  paired: "paired" | "signed-out"
  project: string | null
  workspaces: ProjectSummary[] | null
  navCollapsed: boolean
  theme: Theme
  researchPending: boolean
  onToggleTheme: () => void
  onToggleNav: () => void
  onNewResearch: () => void
}

export function ShellSidebar({
  route,
  paired,
  project,
  workspaces,
  navCollapsed,
  theme,
  researchPending,
  onToggleTheme,
  onToggleNav,
  onNewResearch,
}: ShellSidebarProps) {
  return (
  <aside className="nav" aria-label="Primary">
    <a className="nav-brand" href="#/" title="Workspaces">
      <ArcMark size={navCollapsed ? 26 : 28} />
      {!navCollapsed ? (
        <p className="wordmark">
          ARC<span>Local research engine</span>
        </p>
      ) : null}
    </a>

    {paired === "paired" ? (
      <WorkspaceSwitcher
        project={project}
        workspaces={workspaces}
        navCollapsed={navCollapsed}
        researchPending={researchPending}
        onNewResearch={onNewResearch}
      />
    ) : null}

    {project ? (
      <>
        {!navCollapsed ? <div className="nav-section">Navigate</div> : null}
        <WorkspacePrimaryNav project={project} route={route} navCollapsed={navCollapsed} />
      </>
    ) : paired === "paired" ? (
      <nav>
        <a
          href="#/"
          className={route.kind === "list" || route.kind === "create" ? "nav-link active" : "nav-link"}
          title="Workspaces"
        >
          <Icon icon={NavIcons.workspaces} />
          {!navCollapsed ? <span>Workspaces</span> : null}
        </a>
      </nav>
    ) : null}

    <div className="nav-foot">
      <div className="nav-status" title={paired === "paired" ? "Paired to this machine" : "Not paired"}>
        <span
          className="nav-status-dot"
          data-state={paired === "paired" ? "paired" : "signed-out"}
          aria-hidden="true"
        />
        {!navCollapsed ? <span>{paired === "paired" ? "Paired locally" : "Not paired"}</span> : null}
      </div>
      <div className="nav-foot-actions">
        <button
          type="button"
          className="icon-button"
          onClick={onToggleTheme}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
        >
          <Icon icon={theme === "dark" ? NavIcons.sun : NavIcons.moon} aria-hidden />
        </button>
        <button
          type="button"
          className="icon-button nav-collapse-desktop"
          onClick={onToggleNav}
          aria-label={navCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={navCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!navCollapsed}
        >
          <Icon icon={navCollapsed ? NavIcons.panelOpen : NavIcons.panelClose} aria-hidden />
        </button>
      </div>
    </div>
  </aside>
  )
}