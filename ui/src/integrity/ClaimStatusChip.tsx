import { claimStatusBadgeClass } from "./claimStatus"

export type ClaimStatusChipProps = {
  status: string
  
  caveat?: string | null
  
  f4Verified?: boolean
}


export function ClaimStatusChip({ status, caveat, f4Verified }: ClaimStatusChipProps) {
  const token =
    status === "Verified" && f4Verified === false
      ? "claim-warn"
      : claimStatusBadgeClass(status)
  return (
    <span className="claim-status-chip-wrap" data-testid="claim-status-chip-wrap">
      <span className={`badge ${token}`} data-testid="claim-status-chip">
        {status}
      </span>
      {caveat ? (
        <span className="muted claim-status-caveat" data-testid="claim-status-caveat">
          {caveat}
        </span>
      ) : null}
    </span>
  )
}