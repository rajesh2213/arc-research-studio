

export type PlanLifecycleStatus =
  | "proposed"
  | "approved"
  | "rejected"
  | "superseded"
  | "executed"
  | string

export function planLifecycleLabel(status: PlanLifecycleStatus | null | undefined): string {
  const raw = typeof status === "string" && status.trim() ? status.trim() : "unknown"
  switch (raw) {
    case "proposed":
      return "proposed"
    case "approved":
      return "approved"
    case "rejected":
      return "rejected"
    case "superseded":
      return "superseded"
    case "executed":
      return "executed (armed — operational)"
    default:
      return raw
  }
}

export function planLifecycleBadgeClass(status: PlanLifecycleStatus | null | undefined): string {
  const raw = typeof status === "string" ? status.trim() : ""
  switch (raw) {
    case "proposed":
      return "pending"
    case "approved":
      return "limited"
    case "executed":
      return "warn"
    case "rejected":
    case "superseded":
      return "failed"
    default:
      return "muted"
  }
}

export function planLifecycleFootnote(status: PlanLifecycleStatus | null | undefined): string | null {
  if (status === "executed") {
    return "Plan status executed means the Architect plan was armed and materialized. It does not claim experiments succeeded, findings were verified, or research objectives were met."
  }
  if (status === "approved") {
    return "Approved is governance only — not execution, grants, or scientific validation."
  }
  return null
}