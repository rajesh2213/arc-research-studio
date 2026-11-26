
export const VERIFICATION_MODES = [
  "support_check",
  "refute_check",
  "reproduce",
  "citation_check",
  "deterministic",
  "human_attestation",
  "re_verification",
] as const

export type VerificationMode = (typeof VERIFICATION_MODES)[number]

export const EVIDENCE_POLARITIES = ["supports", "contradicts", "unresolved", "cited_only"] as const

export function canAttachEvidence(status: string): boolean {
  return status !== "Refuted"
}

export function canAttachCounterevidence(status: string): boolean {
  return canAttachEvidence(status)
}


export function canChallengeWithRefute(status: string): boolean {
  return (
    status === "Proposed" ||
    status === "Supported" ||
    status === "Verified" ||
    status === "Contested" ||
    status === "Inconclusive"
  )
}

export function verificationModeLabel(mode: VerificationMode | string): string {
  switch (mode) {
    case "support_check":
      return "Support check"
    case "refute_check":
      return "Refute / challenge"
    case "reproduce":
      return "Reproduce"
    case "citation_check":
      return "Citation check"
    case "deterministic":
      return "Deterministic"
    case "human_attestation":
      return "Human attestation"
    case "re_verification":
      return "Re-verification"
    default:
      return mode
  }
}