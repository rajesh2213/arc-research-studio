
export type ProvenanceKind =
  | "agent_reported"
  | "coordinator_synthesis"
  | "deterministic_evaluation"
  | "measurements"
  | "operator_observations"
  | "independently_verified"

export const PROVENANCE_KIND_LABELS: Record<ProvenanceKind, string> = {
  agent_reported: "Agent-reported",
  coordinator_synthesis: "Coordinator synthesis",
  deterministic_evaluation: "Deterministic evaluation",
  measurements: "Measurements",
  operator_observations: "Operator observation",
  independently_verified: "Independently verified (F4)",
}

export const PROVENANCE_KIND_NOTES: Partial<Record<ProvenanceKind, string>> = {
  coordinator_synthesis: "Architect coordinator draft — not F4 Verified.",
  agent_reported: "Seat or runtime output — operational success ≠ scientific proof.",
  deterministic_evaluation: "Assessment from persisted evaluation record.",
  measurements: "Captured instrument readings — capture success ≠ hypothesis support.",
  operator_observations: "Explicit operator-declared note or decision.",
  independently_verified: "Claim ledger status Verified via F4 independence rules only.",
}

export function provenanceBadgeClass(kind: ProvenanceKind): string {
  switch (kind) {
    case "independently_verified":
      return "ok"
    case "coordinator_synthesis":
      return "muted"
    case "agent_reported":
      return "limited"
    case "deterministic_evaluation":
      return "limited"
    case "measurements":
      return "limited"
    case "operator_observations":
      return "pending"
    default:
      return "muted"
  }
}