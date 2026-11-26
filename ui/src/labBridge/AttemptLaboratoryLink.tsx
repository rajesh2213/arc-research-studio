import type { AttemptStatus } from "../types"
import { LabEntryChip } from "./LabEntryChip"
import { fleetContextForAttemptOpen, type FleetContextBundle } from "./contextContract"

export type AttemptLaboratoryLinkProps = {
  project: string
  programId: string
  seatId?: string | null
  attempt: AttemptStatus | null
  conversationId?: string
  hashContext?: FleetContextBundle
  persistContextOnLabOpen?: boolean
}


export function AttemptLaboratoryLink({
  project,
  programId,
  seatId,
  attempt,
  conversationId,
  hashContext,
  persistContextOnLabOpen = true,
}: AttemptLaboratoryLinkProps) {
  if (!attempt) return null

  const fleetContext = fleetContextForAttemptOpen({
    programId,
    seatId,
    attempt,
    conversationId,
    hashContext,
  })

  return (
    <div className="actions" data-testid="attempt-lab-link">
      <LabEntryChip
        project={project}
        mode="to-lab"
        attempt={attempt}
        fleetContext={fleetContext}
        conversationId={conversationId}
        persistContextOnLabOpen={persistContextOnLabOpen}
      />
    </div>
  )
}