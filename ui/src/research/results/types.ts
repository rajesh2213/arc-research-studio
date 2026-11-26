import type { ProvenanceKind } from "./provenance"

export type ResultsFinding = {
  id: string
  text: string
  provenance: ProvenanceKind
  tone?: "neutral" | "support" | "contradict" | "failure"
  refs?: string[]
}

export type ResultsContribution = {
  seatId?: string
  title?: string
  role?: string
  attemptId?: string
  attemptStatus?: string
  summary: string
  provenance: ProvenanceKind
  failed?: boolean
}

export type ResultsExperimentRow = {
  experimentId: string
  status: string
  hypothesisRef?: string
  provenance: ProvenanceKind
}

export type ResultsMeasurementRow = {
  captureId: string
  experimentId: string
  status: string
  provenance: ProvenanceKind
}

export type ResultsVerificationSnapshot = {
  verifiedClaimCount: number
  pendingVerificationCount: number
  refutedCount: number
  contestedCount: number
  displayedVerifiedUx: false
  note: string
}

export type ProgramResultsAggregate = {
  programId: string
  objective: string
  approach: string
  keyFindings: ResultsFinding[]
  supportingEvidence: ResultsFinding[]
  contradictingEvidence: ResultsFinding[]
  contributions: ResultsContribution[]
  experiments: ResultsExperimentRow[]
  measurements: ResultsMeasurementRow[]
  limitations: ResultsFinding[]
  unresolvedQuestions: ResultsFinding[]
  suggestedNext: ResultsFinding[]
  verification: ResultsVerificationSnapshot
  failuresVisible: ResultsFinding[]
}