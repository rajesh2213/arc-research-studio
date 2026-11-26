import { ClaimsResearchPanel } from "../research/claims"

export type ClaimsPanelProps = {
  name: string
  programId: string | null
}


export function ClaimsPanel(props: ClaimsPanelProps) {
  return <ClaimsResearchPanel {...props} />
}