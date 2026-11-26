import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react"
import { createConversation, listProjects, setAuthFailure, type ApiFailure } from "../api"
import { disconnect, pairedSnapshot, subscribe } from "../session"
import { ShellSidebar } from "../nav/ShellSidebar"
import { Icon, NavIcons } from "../icons"
import { applyTheme, readStoredTheme, setTheme, subscribeTheme, type Theme } from "../theme"
import type { ProjectSummary } from "../types"
import { projectFromRoute, readRoute, type Route } from "./routes"
import { Pairing } from "./Pairing"
import { Screen } from "./Screen"

const NAV_COLLAPSED_KEY = "arc-nav-collapsed"

function readNavCollapsed(): boolean {
  try {
    return localStorage.getItem(NAV_COLLAPSED_KEY) === "1"
  } catch {
    return false
  }
}

export function AppShell() {
  const paired = useSyncExternalStore(subscribe, pairedSnapshot)
  const [route, setRoute] = useState<Route>(readRoute)
  const [notice, setNotice] = useState("")
  const [theme, setThemeState] = useState<Theme>(() => readStoredTheme())
  const [navCollapsed, setNavCollapsed] = useState(readNavCollapsed)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [workspaces, setWorkspaces] = useState<ProjectSummary[] | null>(null)
  const [researchPending, setResearchPending] = useState(false)

  useEffect(() => {
    const onHash = () => {
      setRoute(readRoute())
      setMobileNavOpen(false)
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  useEffect(() => {
    setAuthFailure((failure) => {
      setNotice(failure.message)
    })
  }, [])

  useEffect(() => {
    applyTheme(theme)
    return subscribeTheme(setThemeState)
  }, [theme])

  useEffect(() => {
    if (route.kind !== "project") return
    const next = `#/p/${encodeURIComponent(route.project)}/chat`
    if (location.hash !== next) location.replace(next)
  }, [route])

  useEffect(() => {
    const parts = (location.hash.replace(/^#/, "") || "/").split("/").filter(Boolean)
    if (parts[0] === "p" && parts[1] && parts[2] === "history" && !parts[3]) {
      const next = `#/p/${parts[1]}/experiments`
      if (location.hash !== next) location.replace(next)
    }
  }, [route])

  useEffect(() => {
    if (paired !== "paired") {
      setWorkspaces(null)
      return
    }
    const controller = new AbortController()
    listProjects(controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setWorkspaces(items)
      })
      .catch(() => {
        if (!controller.signal.aborted) setWorkspaces([])
      })
    return () => controller.abort()
  }, [paired, route.kind])

  const project = projectFromRoute(route)

  function onToggleTheme() {
    const next: Theme = theme === "dark" ? "light" : "dark"
    setTheme(next)
    setThemeState(next)
  }

  function onToggleNav() {
    setNavCollapsed((current) => {
      const next = !current
      try {
        localStorage.setItem(NAV_COLLAPSED_KEY, next ? "1" : "0")
      } catch {
        
      }
      return next
    })
  }

  async function onNewResearch() {
    if (!project || researchPending) return
    setResearchPending(true)
    setNotice("")
    try {
      const created = await createConversation(project)
      location.hash = `#/p/${encodeURIComponent(project)}/chat/${encodeURIComponent(created.conversation_id)}`
    } catch (reason) {
      const failure = reason as ApiFailure
      setNotice(failure.message || "Could not start research.")
    } finally {
      setResearchPending(false)
    }
  }

  const shellClass = [
    "shell",
    navCollapsed ? "shell-nav-collapsed" : "",
    mobileNavOpen ? "shell-nav-open" : "",
  ]
    .filter(Boolean)
    .join(" ")

  return (
    <div className={shellClass}>
      <button
        type="button"
        className="nav-backdrop"
        aria-label="Close navigation"
        tabIndex={mobileNavOpen ? 0 : -1}
        onClick={() => setMobileNavOpen(false)}
      />
      <ShellSidebar
        route={route}
        paired={paired}
        project={project}
        workspaces={workspaces}
        navCollapsed={navCollapsed}
        theme={theme}
        researchPending={researchPending}
        onToggleTheme={onToggleTheme}
        onToggleNav={onToggleNav}
        onNewResearch={onNewResearch}
      />
      <MainColumn
        paired={paired}
        project={project}
        notice={notice}
        onOpenNav={() => setMobileNavOpen(true)}
        onClearNotice={() => setNotice("")}
      >
        {paired === "signed-out" ? <Pairing notice={setNotice} /> : <Screen route={route} />}
      </MainColumn>
    </div>
  )
}

function MainColumn({
  paired,
  project,
  notice,
  onOpenNav,
  onClearNotice,
  children,
}: {
  paired: "paired" | "signed-out"
  project: string | null
  notice: string
  onOpenNav: () => void
  onClearNotice: () => void
  children: ReactNode
}) {
  return (
    <main className="main">
      <div className="main-stage">
        <div className="topbar">
          <div className="topbar-leading">
            <button
              type="button"
              className="icon-button nav-menu-mobile"
              aria-label="Open navigation"
              title="Open navigation"
              onClick={onOpenNav}
            >
              <Icon icon={NavIcons.menu} aria-hidden />
            </button>
            <p className="pair">
              {paired === "paired"
                ? project
                  ? project
                  : "Ready for local research"
                : "Paste the launch token to continue"}
            </p>
          </div>
          {paired === "paired" ? (
            <button
              type="button"
              className="quiet"
              onClick={() => {
                disconnect()
                location.hash = "#/"
                onClearNotice()
              }}
            >
              Disconnect
            </button>
          ) : null}
        </div>
        {notice ? (
          <p className="alert" role="alert">
            {notice}
          </p>
        ) : null}
        {children}
      </div>
    </main>
  )
}