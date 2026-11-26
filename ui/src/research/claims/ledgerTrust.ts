import type { ClaimStatus, ProgramEvent } from "../../types"


export const TRUST_TERMINAL_EVENT: Record<string, string> = {
  Verified: "claim_verified",
  Refuted: "claim_refuted",
  Contested: "claim_contested",
  Inconclusive: "claim_inconclusive",
}

const TRUST_STATUSES = new Set(Object.keys(TRUST_TERMINAL_EVENT))

export type ClaimVerifiedHonesty = {
  
  displayStatus: string
  
  caveat: string | null
  hasTerminalEvent: boolean
}

export function hasClaimHistoryEvent(events: ProgramEvent[], eventType: string): boolean {
  return events.some((ev) => ev.event_type === eventType)
}

export function hasTerminalEventForStatus(status: string, events: ProgramEvent[]): boolean {
  const expected = TRUST_TERMINAL_EVENT[status]
  if (!expected) return true
  return hasClaimHistoryEvent(events, expected)
}

/**
 * Never treat synthesis, evaluation success, or seat id as Verified.
 * UI may show ledger `Verified` only when `claim_verified` appears in program history.
 */
export function claimVerifiedHonesty(status: string, events: ProgramEvent[]): ClaimVerifiedHonesty {
  const displayStatus = status
  if (status === "Verified") {
    const ok = hasClaimHistoryEvent(events, "claim_verified")
    if (!ok) {
      return {
        displayStatus,
        caveat:
          "Ledger reports Verified but no claim_verified event is on record — not showing as F4-verified.",
        hasTerminalEvent: false,
      }
    }
    return { displayStatus, caveat: null, hasTerminalEvent: true }
  }
  if (TRUST_STATUSES.has(status)) {
    const expected = TRUST_TERMINAL_EVENT[status]
    const ok = hasClaimHistoryEvent(events, expected)
    if (!ok) {
      return {
        displayStatus,
        caveat: `Status is ${status} but terminal event ${expected} is missing from history.`,
        hasTerminalEvent: false,
      }
    }
    return { displayStatus, caveat: null, hasTerminalEvent: true }
  }
  return { displayStatus, caveat: null, hasTerminalEvent: false }
}

export function isIndependentlyVerifiedClaim(
  status: ClaimStatus | string,
  events: ProgramEvent[],
): boolean {
  if (status !== "Verified") return false
  return hasClaimHistoryEvent(events, "claim_verified")
}

export type IndependenceEventSummary = {
  assessment_id?: string
  overall?: string
  verification_attempt_id?: string
  verification_result_id?: string
  assessed_at?: string
}

export function parseIndependenceFromHistory(events: ProgramEvent[]): IndependenceEventSummary[] {
  const rows: IndependenceEventSummary[] = []
  for (const ev of events) {
    if (ev.event_type !== "verification_independence_assessed") continue
    const payload = ev.payload as Record<string, unknown> | undefined
    if (!payload || typeof payload !== "object") continue
    rows.push({
      assessment_id:
        typeof payload.assessment_id === "string" ? payload.assessment_id : undefined,
      overall: typeof payload.overall === "string" ? payload.overall : undefined,
      verification_attempt_id:
        typeof ev.attempt_id === "string"
          ? ev.attempt_id
          : typeof payload.verification_attempt_id === "string"
            ? payload.verification_attempt_id
            : undefined,
      verification_result_id:
        typeof payload.verification_result_id === "string"
          ? payload.verification_result_id
          : undefined,
      assessed_at: typeof ev.created_at === "string" ? ev.created_at : undefined,
    })
  }
  return rows
}