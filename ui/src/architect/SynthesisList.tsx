import type { ArchitectSynthesis } from "../types"
import { ClaimStatusChip } from "../integrity/ClaimStatusChip"
import { synthesisClaimCitations, synthesisVerifiedLabel } from "./architectSynthesis"

export type SynthesisListProps = {
  items: ArchitectSynthesis[]
}

export function SynthesisList({ items }: SynthesisListProps) {
  if (items.length === 0) return null

  return (
    <div data-testid="architect-synthesis-list">
      <h4>Synthesis drafts</h4>
      <ul className="event-feed" role="list">
        {items.map((item) => {
          const citations = synthesisClaimCitations(item)
          const citationKey = item.synthesis_id
          const phase = item.draft_phase || "plan_setup"
          return (
            <li key={item.synthesis_id} data-testid={`architect-synthesis-${item.synthesis_id}`}>
              <p>
                <span className="badge muted">{phase === "execution_results" ? "execution results" : "plan setup"}</span>
                {item.fleet_outcome ? (
                  <>
                    {" "}
                    <span className="badge">{item.fleet_outcome}</span>
                  </>
                ) : null}
              </p>
              <p>{item.summary}</p>
              <p className="muted" data-testid={`architect-synthesis-uncertainty-${item.synthesis_id}`}>
                {item.uncertainty}
              </p>
              {phase === "plan_setup" ? (
                <p className="muted">
                  This draft was written at arm time. It is not findings from completed Attempts.
                </p>
              ) : null}
              <div
                className="alert"
                role="note"
                data-testid={`architect-synthesis-verified-banner-${item.synthesis_id}`}
              >
                Synthesis is not verified claim status. Displayed verified: {String(synthesisVerifiedLabel())}
                {item.verified ? " (API field ignored for honesty)." : "."}
              </div>
              {citations.length > 0 ? (
                <details data-testid={`architect-synthesis-citations-${item.synthesis_id}`}>
                  <summary>
                    Claim citations ({citations.length})
                  </summary>
                  <ul role="list" data-testid={`architect-synthesis-citation-rows-${citationKey}`}>
                    {citations.map((citation) => {
                      const ledger =
                        citation.ledger_status ?? citation.status ?? "Proposed"
                      return (
                        <li key={`${citation.claim_id}:${citation.claim_version_id ?? ""}`}>
                          <code>{citation.claim_id}</code>
                          {citation.claim_version_id ? (
                            <>
                              {" "}
                              · <code>{citation.claim_version_id}</code>
                            </>
                          ) : null}
                          {" · "}
                          <ClaimStatusChip status={ledger} />
                          <span className="muted"> (snapshot at draft)</span>
                        </li>
                      )
                    })}
                  </ul>
                </details>
              ) : null}
            </li>
          )
        })}
      </ul>
    </div>
  )
}