import type { FleetContextBundle } from "./contextContract"
import {
  buildChatReturnHref,
  buildLabRunHref,
  canOpenLiveLabFromAttempt,
  readFleetContextFromHash,
  resolveAttemptLabRunId,
  resolveChatReturnContext,
  writeFleetContextStorage,
} from "./contextContract"

export type LabEntryChipProps = {
  project: string
  mode: "to-lab" | "to-chat"
  
  runId?: string | null
  attempt?: { run_id: string | null } | null
  fleetContext?: FleetContextBundle
  conversationId?: string
  className?: string
  
  persistContextOnLabOpen?: boolean
}

function mergeContext(props: LabEntryChipProps): FleetContextBundle {
  const hash = props.fleetContext ?? readFleetContextFromHash()
  if (props.conversationId && !hash.conversationId) {
    return { ...hash, conversationId: props.conversationId }
  }
  return hash
}

export function LabEntryChip(props: LabEntryChipProps) {
  const { project, mode, className = "button quiet" } = props

  if (mode === "to-lab") {
    const boundRunId = props.runId ?? resolveAttemptLabRunId(props.attempt ?? null)
    if (!canOpenLiveLabFromAttempt({ run_id: boundRunId })) {
      return (
        <p className="muted" data-testid="lab-entry-disabled">
          No run linked to this attempt — live laboratory unavailable.
        </p>
      )
    }
    const context = mergeContext(props)
    const href = buildLabRunHref(project, boundRunId!, context)
    const onNavigate = props.persistContextOnLabOpen
      ? () => writeFleetContextStorage(project, context)
      : undefined

    return (
      <a
        className={className}
        href={href}
        data-testid="lab-entry-open"
        onClick={onNavigate}
      >
        Open laboratory
      </a>
    )
  }

  const context = resolveChatReturnContext(project, mergeContext(props))
  const href = buildChatReturnHref(project, context)

  return (
    <a className={className} href={href} data-testid="lab-entry-back-chat">
      Research chat
    </a>
  )
}