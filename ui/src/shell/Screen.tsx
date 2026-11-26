import { ArtifactView, RunView } from "../run"
import { ReportView } from "../report"
import { SettingsView } from "../settings"
import { StructurePreview } from "../structure"
import { ScientificView } from "../visualize"
import { CompareView } from "../compare"
import { ArtifactsBrowser, HistoryView } from "../history"
import { LabShell } from "../labShell"
import { ChatWorkspace } from "../chat"
import { ResearchStudio } from "../studio"
import { CreateWorkspace, InvestigationForm, WorkspaceList } from "../views"
import type { Route } from "./routes"
import { FleetPlaceholder } from "./FleetPlaceholder"

export function Screen({ route }: { route: Route }) {
  if (route.kind === "create") return <CreateWorkspace />
  if (route.kind === "structure") return <StructurePreview />
  if (route.kind === "settings") return <SettingsView name={route.project} />
  if (route.kind === "project") return <ChatWorkspace name={route.project} />
  if (route.kind === "ask") return <InvestigationForm name={route.project} />
  if (route.kind === "chat") return <ChatWorkspace name={route.project} conversationId={route.conversationId} />
  if (route.kind === "studio") return <ResearchStudio name={route.project} section={route.section} />
  if (route.kind === "fleet") return <FleetPlaceholder name={route.project} />
  if (route.kind === "lab") return <LabShell name={route.project} runId={route.runId} conversationId={route.conversationId} />
  if (route.kind === "experiments") return <HistoryView name={route.project} />
  if (route.kind === "artifacts") return <ArtifactsBrowser name={route.project} />
  if (route.kind === "compare") return <CompareView name={route.project} />
  if (route.kind === "artifact") {
    return (
      <ArtifactView
        name={route.project}
        runId={route.runId}
        artifactType={route.artifactType}
        artifactId={route.artifactId}
      />
    )
  }
  if (route.kind === "stored") {
    return <ScientificView name={route.project} runId={route.runId} artifactId={route.artifactId} />
  }
  if (route.kind === "report") return <ReportView name={route.project} runId={route.runId} />
  if (route.kind === "run") return <RunView name={route.project} runId={route.runId} />
  return <WorkspaceList />
}