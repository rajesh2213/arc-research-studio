import type { ArchitectSynthesis } from "../types"


export type ArchitectClaimCitation = {
  claim_id: string
  claim_version_id?: string
  status?: string
  ledger_status?: string
  entity_version?: string | number
}

export type ArchitectSynthesisRecord = ArchitectSynthesis & {
  claim_citations?: ArchitectClaimCitation[]
}

export function synthesisClaimCitations(item: ArchitectSynthesis): ArchitectClaimCitation[] {
  const extended = item as ArchitectSynthesisRecord
  if (!Array.isArray(extended.claim_citations)) return []
  return extended.claim_citations.filter(
    (row): row is ArchitectClaimCitation =>
      row !== null && typeof row === "object" && typeof row.claim_id === "string",
  )
}

/** Synthesis is never Verified in the product UX — always present as false. */
export function synthesisVerifiedLabel(): false {
  return false
}