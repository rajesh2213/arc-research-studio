import type { ConversationMessage } from "../../types"

type RecordLike = Record<string, unknown>

function asRecord(value: unknown): RecordLike | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as RecordLike) : null
}

function str(source: RecordLike | null | undefined, key: string): string | null {
  if (!source) return null
  const value = source[key]
  return typeof value === "string" && value.trim() ? value.trim() : null
}

/** Stable key for a persisted execution-results coordinator operation (idempotent refresh). */
export function executionResultsPresentationKey(meta: RecordLike | null | undefined): string | null {
  if (!meta) return null
  const phase = str(meta, "draft_phase")
  const intent = str(meta, "intent")
  const isExecutionResults =
    phase === "execution_results"
    || intent === "execution_results"
    || intent === "architect_execution_results"
    || Boolean(meta.execution_results_draft)
  if (!isExecutionResults) return null

  const operationId = str(meta, "operation_id")
  const synthesisId = str(meta, "synthesis_id")
  const fingerprint = str(meta, "outcome_fingerprint")
  const planId = str(meta, "plan_id")
  const nested = asRecord(meta.architect_synthesis) || asRecord(meta.synthesis)
  const nestedSyn = str(nested, "synthesis_id")
  const nestedFp = str(nested, "outcome_fingerprint")

  return (
    operationId
    || synthesisId
    || nestedSyn
    || fingerprint
    || nestedFp
    || (planId ? `plan:${planId}:execution_results` : null)
  )
}

export function dedupeExecutionResultsSyntheses<T extends RecordLike>(
  rows: T[],
  idKey: (row: T) => string,
): T[] {
  const seen = new Set<string>()
  const out: T[] = []
  for (const row of rows) {
    const phase = str(row, "draft_phase")
    if (phase !== "execution_results") {
      out.push(row)
      continue
    }
    const key =
      str(row, "outcome_fingerprint")
      || str(row, "synthesis_id")
      || idKey(row)
    if (seen.has(key)) continue
    seen.add(key)
    out.push(row)
  }
  return out
}


export function shouldSkipDuplicateExecutionResultsMessage(
  messages: ConversationMessage[],
  index: number,
): boolean {
  const current = messages[index]
  if (!current) return false
  const key = executionResultsPresentationKey((current.metadata || {}) as RecordLike)
  if (!key) return false
  for (let i = 0; i < index; i += 1) {
    const prior = messages[i]
    const priorKey = executionResultsPresentationKey((prior?.metadata || {}) as RecordLike)
    if (priorKey === key) return true
  }
  return false
}