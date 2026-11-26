import { parseHashQuery } from "../routes"


export const FLEET_CONTEXT_QUERY_KEYS = ["program", "seat", "task", "attempt", "conversation"] as const

export type FleetContextQueryKey = (typeof FLEET_CONTEXT_QUERY_KEYS)[number]

export type FleetContextBundle = {
  conversationId?: string
  programId?: string
  seatId?: string
  taskId?: string
  attemptId?: string
}

export const FLEET_CONTEXT_STORAGE_KEY = "arc.u1.fleetContext.v1"
export const FLEET_CONTEXT_TTL_MS = 30 * 60 * 1000

type StoredFleetContext = FleetContextBundle & {
  workspace: string
  writtenAt: number
}

const PREFIX_BY_KEY: Record<Exclude<FleetContextQueryKey, "conversation">, string> = {
  program: "prog-",
  seat: "seat-",
  task: "task-",
  attempt: "att-",
}

export function validateFleetQueryValue(key: FleetContextQueryKey, value: string | null): string | null {
  if (!value || value.trim() === "") return null
  if (key === "conversation") return value
  const prefix = PREFIX_BY_KEY[key]
  if (!value.startsWith(prefix)) return null
  return value
}

export function readFleetContextFromSearchParams(params: URLSearchParams): FleetContextBundle {
  const bundle: FleetContextBundle = {}
  const conversationId = validateFleetQueryValue("conversation", params.get("conversation"))
  const programId = validateFleetQueryValue("program", params.get("program"))
  const seatId = validateFleetQueryValue("seat", params.get("seat"))
  const taskId = validateFleetQueryValue("task", params.get("task"))
  const attemptId = validateFleetQueryValue("attempt", params.get("attempt"))
  if (conversationId) bundle.conversationId = conversationId
  if (programId) bundle.programId = programId
  if (seatId) bundle.seatId = seatId
  if (taskId) bundle.taskId = taskId
  if (attemptId) bundle.attemptId = attemptId
  return bundle
}

export function readFleetContextFromHash(): FleetContextBundle {
  return readFleetContextFromSearchParams(parseHashQuery())
}

export function fleetContextToSearchParams(context: FleetContextBundle): URLSearchParams {
  const params = new URLSearchParams()
  if (context.conversationId) params.set("conversation", context.conversationId)
  if (context.programId) params.set("program", context.programId)
  if (context.seatId) params.set("seat", context.seatId)
  if (context.taskId) params.set("task", context.taskId)
  if (context.attemptId) params.set("attempt", context.attemptId)
  return params
}


export function buildLabRunHref(
  project: string,
  runId: string,
  context?: FleetContextBundle,
): string {
  const base = `#/p/${encodeURIComponent(project)}/lab/run/${encodeURIComponent(runId)}`
  const bundle = context ?? readFleetContextFromHash()
  const query = fleetContextToSearchParams(bundle).toString()
  return query ? `${base}?${query}` : base
}


export function buildChatReturnHref(project: string, context?: FleetContextBundle): string {
  const bundle = context ?? readFleetContextFromHash()
  const path = bundle.conversationId
    ? `#/p/${encodeURIComponent(project)}/chat/${encodeURIComponent(bundle.conversationId)}`
    : `#/p/${encodeURIComponent(project)}/chat`
  const params = new URLSearchParams()
  if (bundle.programId) params.set("program", bundle.programId)
  if (bundle.seatId) params.set("seat", bundle.seatId)
  if (bundle.taskId) params.set("task", bundle.taskId)
  if (bundle.attemptId) params.set("attempt", bundle.attemptId)
  const query = params.toString()
  return query ? `${path}?${query}` : path
}

export function fleetContextForAttemptOpen(args: {
  programId: string
  seatId?: string | null
  attempt: { attempt_id: string; task_id: string; seat_id?: string | null }
  conversationId?: string
  hashContext?: FleetContextBundle
}): FleetContextBundle {
  const hash = args.hashContext ?? readFleetContextFromHash()
  const bundle: FleetContextBundle = {
    programId: validateFleetQueryValue("program", args.programId) ?? undefined,
    taskId: validateFleetQueryValue("task", args.attempt.task_id) ?? undefined,
    attemptId: validateFleetQueryValue("attempt", args.attempt.attempt_id) ?? undefined,
  }
  const seat =
    validateFleetQueryValue("seat", args.seatId ?? null) ??
    validateFleetQueryValue("seat", args.attempt.seat_id ?? null) ??
    hash.seatId
  if (seat) bundle.seatId = seat
  const conversation = args.conversationId ?? hash.conversationId
  if (conversation) bundle.conversationId = conversation
  return bundle
}

/** Attempt → lab binding: `attempt.run_id` only — never synthesize from chat rail runId. */
export function resolveAttemptLabRunId(attempt: { run_id: string | null } | null | undefined): string | null {
  const id = attempt?.run_id
  if (id == null || id === "") return null
  return id
}

export function canOpenLiveLabFromAttempt(attempt: { run_id: string | null } | null | undefined): boolean {
  return resolveAttemptLabRunId(attempt) !== null
}

export function writeFleetContextStorage(project: string, context: FleetContextBundle): void {
  try {
    const payload: StoredFleetContext = {
      workspace: project,
      writtenAt: Date.now(),
      ...context,
    }
    sessionStorage.setItem(FLEET_CONTEXT_STORAGE_KEY, JSON.stringify(payload))
  } catch {
    
  }
}

export function readFleetContextStorage(project: string): FleetContextBundle | null {
  try {
    const raw = sessionStorage.getItem(FLEET_CONTEXT_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as StoredFleetContext
    if (parsed.workspace !== project) return null
    if (Date.now() - parsed.writtenAt > FLEET_CONTEXT_TTL_MS) {
      sessionStorage.removeItem(FLEET_CONTEXT_STORAGE_KEY)
      return null
    }
    return {
      conversationId: parsed.conversationId,
      programId: parsed.programId,
      seatId: parsed.seatId,
      taskId: parsed.taskId,
      attemptId: parsed.attemptId,
    }
  } catch {
    return null
  }
}

export function clearFleetContextStorage(): void {
  try {
    sessionStorage.removeItem(FLEET_CONTEXT_STORAGE_KEY)
  } catch {
    
  }
}


export function resolveChatReturnContext(project: string, hashContext?: FleetContextBundle): FleetContextBundle {
  const fromHash = hashContext ?? readFleetContextFromHash()
  const hasFleetKey = Boolean(
    fromHash.programId || fromHash.seatId || fromHash.taskId || fromHash.attemptId,
  )
  if (hasFleetKey) return fromHash
  const stored = readFleetContextStorage(project)
  if (stored) return { ...stored, conversationId: fromHash.conversationId ?? stored.conversationId }
  return fromHash
}