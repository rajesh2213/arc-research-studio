import type { ProgramEvent } from "../../types"
import { parseIndependenceFromHistory } from "./ledgerTrust"

export type IndependenceAssessmentRow = {
  independence_assessment_id?: string
  overall?: string
  verification_attempt_id?: string
  policy_id?: string
  honesty_mechanism?: string
  assessed_at?: string
}

export type IndependenceStatusProps = {
  events: ProgramEvent[]
  assessments?: IndependenceAssessmentRow[] | null
}

function overallClass(overall: string | undefined): string {
  switch (overall) {
    case "PASS":
      return "ok"
    case "FAIL":
      return "danger"
    case "INCONCLUSIVE":
      return "warn"
    default:
      return "muted"
  }
}

export function IndependenceStatus({ events, assessments }: IndependenceStatusProps) {
  const fromEvents = parseIndependenceFromHistory(events)
  const rows =
    assessments && assessments.length > 0
      ? assessments.map((a) => ({
          assessment_id: a.independence_assessment_id,
          overall: a.overall,
          verification_attempt_id: a.verification_attempt_id,
          assessed_at: a.assessed_at,
        }))
      : fromEvents

  return (
    <div data-testid="claim-independence-status">
      <h3>Independence assessment</h3>
      <p className="muted" data-testid="claim-independence-honesty">
        Seat role or attempt id alone does not establish independence. PASS is required on the
        independence path before F4 can emit claim_verified.
      </p>
      {rows.length === 0 ? (
        <p className="muted" data-testid="claim-independence-empty">
          No verification_independence_assessed events for this claim yet.
        </p>
      ) : (
        <ul className="event-snip">
          {rows.map((row, index) => (
            <li
              key={row.assessment_id ?? `indep-${index}`}
              data-testid={`claim-independence-row-${index}`}
            >
              <span className={`badge ${overallClass(row.overall)}`}>{row.overall ?? "—"}</span>
              {row.assessment_id ? (
                <>
                  {" "}
                  <code>{row.assessment_id}</code>
                </>
              ) : null}
              {row.verification_attempt_id ? (
                <span className="muted"> · attempt {row.verification_attempt_id}</span>
              ) : null}
              {row.assessed_at ? <span className="muted"> · {row.assessed_at}</span> : null}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}