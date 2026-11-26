import type { ClaimStatus } from "../types"


export const CLAIM_STATUSES: readonly ClaimStatus[] = [
  "Proposed",
  "Supported",
  "Verification pending",
  "Verified",
  "Refuted",
  "Contested",
  "Inconclusive",
] as const

export function isClaimStatus(value: string): value is ClaimStatus {
  return (CLAIM_STATUSES as readonly string[]).includes(value)
}

export function claimStatusBadgeClass(status: string): string {
  switch (status) {
    case "Proposed":
      return "claim-neutral"
    case "Supported":
      return "claim-muted-ok"
    case "Verification pending":
      return "claim-accent"
    case "Verified":
      return "claim-ok"
    case "Refuted":
      return "claim-danger"
    case "Contested":
      return "claim-warn"
    case "Inconclusive":
      return "claim-muted"
    default:
      return "muted"
  }
}

export function canRequestVerification(status: string): boolean {
  return (
    status === "Proposed" ||
    status === "Supported" ||
    status === "Contested" ||
    status === "Inconclusive"
  )
}

export function shouldPollClaimStatus(status: string): boolean {
  return status === "Verification pending"
}