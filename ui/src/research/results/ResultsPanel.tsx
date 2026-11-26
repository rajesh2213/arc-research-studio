import { synthesisVerifiedLabel } from "../../architect/architectSynthesis"
import { Alert } from "../../views"
import { ProvenanceChip } from "./ProvenanceChip"
import type { ResultsFinding } from "./types"
import { useProgramResults } from "./useProgramResults"

export type ResultsPanelProps = {
  name: string
  programId: string
  conversationId?: string | null
}

function FindingList({
  items,
  empty,
  testId,
}: {
  items: ResultsFinding[]
  empty: string
  testId: string
}) {
  if (items.length === 0) {
    return <p className="muted" data-testid={`${testId}-empty`}>{empty}</p>
  }
  return (
    <ul className="results-finding-list" data-testid={testId}>
      {items.map((item) => (
        <li key={item.id} data-tone={item.tone || "neutral"}>
          <ProvenanceChip kind={item.provenance} />
          {item.tone === "failure" ? <span className="badge failed">failure visible</span> : null}
          {item.tone === "contradict" ? <span className="badge warn">contradiction</span> : null}
          <p>{item.text}</p>
          {item.refs && item.refs.length > 0 ? (
            <p className="muted">
              {item.refs.map((ref) => (
                <code key={ref}>{ref}</code>
              ))}
            </p>
          ) : null}
        </li>
      ))}
    </ul>
  )
}

export function ResultsPanel({ name, programId }: ResultsPanelProps) {
  const { loading, error, aggregate } = useProgramResults(name, programId)

  if (loading) {
    return (
      <div className="panel studio-panel" data-testid="research-results-panel">
        <h2>Research results</h2>
        <p className="muted">Loading persisted program records…</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="panel studio-panel" data-testid="research-results-panel">
        <h2>Research results</h2>
        <Alert failure={error} onRetry={() => location.reload()} />
      </div>
    )
  }

  if (!aggregate) {
    return (
      <div className="panel studio-panel" data-testid="research-results-panel">
        <h2>Research results</h2>
        <p className="muted">No aggregate available.</p>
      </div>
    )
  }

  return (
    <div className="panel studio-panel results-panel" data-testid="research-results-panel">
      <header className="results-panel-header">
        <h2>Research results</h2>
        <p className="muted">
          Aggregated from persisted Program records only. Operational completion is not scientific verification.
        </p>
      </header>

      <section data-testid="results-objective">
        <h3>Research objective</h3>
        <p>{aggregate.objective}</p>
      </section>

      <section data-testid="results-approach">
        <h3>Approach</h3>
        <p>{aggregate.approach}</p>
      </section>

      <section data-testid="results-key-findings">
        <h3>Key findings</h3>
        <FindingList
          items={aggregate.keyFindings}
          empty="No findings recorded yet — proposals and arm-time drafts are not findings."
          testId="results-key-findings-list"
        />
      </section>

      <section data-testid="results-evidence-supporting">
        <h3>Supporting evidence</h3>
        <FindingList
          items={aggregate.supportingEvidence}
          empty="No supporting evidence rows stored."
          testId="results-supporting-list"
        />
      </section>

      <section data-testid="results-evidence-contradicting">
        <h3>Contradicting evidence</h3>
        <FindingList
          items={aggregate.contradictingEvidence}
          empty="No contradicting evidence stored — absence is not confirmation."
          testId="results-contradicting-list"
        />
      </section>

      <section data-testid="results-contributions">
        <h3>Agent contributions</h3>
        {aggregate.contributions.length === 0 ? (
          <p className="muted">No seat Attempt outcomes in execution-results drafts yet.</p>
        ) : (
          <ul className="results-contribution-list">
            {aggregate.contributions.map((row) => (
              <li key={`${row.attemptId || row.seatId}:${row.summary}`}>
                <ProvenanceChip kind={row.provenance} />
                {row.failed ? <span className="badge failed">{row.attemptStatus || "failed"}</span> : (
                  <span className="badge muted">{row.attemptStatus || "—"}</span>
                )}
                <p>{row.summary}</p>
                {row.attemptId ? <code>{row.attemptId}</code> : null}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section data-testid="results-experiments">
        <h3>Experiments</h3>
        {aggregate.experiments.length === 0 ? (
          <p className="muted">No experiments registered for this Program.</p>
        ) : (
          <ul>
            {aggregate.experiments.map((row) => (
              <li key={row.experimentId}>
                <code>{row.experimentId}</code>
                <span className="badge muted">{row.status}</span>
                <ProvenanceChip kind={row.provenance} />
              </li>
            ))}
          </ul>
        )}
      </section>

      <section data-testid="results-measurements">
        <h3>Measurements</h3>
        {aggregate.measurements.length === 0 ? (
          <p className="muted">No measurement captures stored — missing producer is not success.</p>
        ) : (
          <ul>
            {aggregate.measurements.map((row) => (
              <li key={`${row.experimentId}:${row.captureId}`}>
                <code>{row.captureId}</code>
                <span className="muted"> experiment {row.experimentId}</span>
                <span className="badge muted">{row.status}</span>
                <ProvenanceChip kind={row.provenance} />
              </li>
            ))}
          </ul>
        )}
      </section>

      {aggregate.failuresVisible.length > 0 ? (
        <section className="alert" data-testid="results-failures">
          <h3>Failures &amp; non-success (not hidden)</h3>
          <FindingList
            items={aggregate.failuresVisible}
            empty=""
            testId="results-failures-list"
          />
        </section>
      ) : null}

      <section data-testid="results-limitations">
        <h3>Limitations</h3>
        <FindingList items={aggregate.limitations} empty="No limitations recorded." testId="results-limitations-list" />
      </section>

      <section data-testid="results-unresolved">
        <h3>Unresolved questions</h3>
        <FindingList
          items={aggregate.unresolvedQuestions}
          empty="No unresolved questions stored."
          testId="results-unresolved-list"
        />
      </section>

      <section data-testid="results-next">
        <h3>Suggested next investigations</h3>
        <FindingList
          items={aggregate.suggestedNext}
          empty="No follow-up investigations proposed in persisted records."
          testId="results-next-list"
        />
      </section>

      <section data-testid="results-verification">
        <h3>Verification status</h3>
        <dl className="research-card-meta">
          <dt>F4 Verified claims</dt>
          <dd>
            <span className="badge muted">{aggregate.verification.verifiedClaimCount}</span>
          </dd>
          <dt>Verification pending</dt>
          <dd>
            <span className="badge pending">{aggregate.verification.pendingVerificationCount}</span>
          </dd>
          <dt>Refuted / contested</dt>
          <dd>
            <span className="badge warn">
              {aggregate.verification.refutedCount + aggregate.verification.contestedCount}
            </span>
          </dd>
          <dt>Displayed verified (UX)</dt>
          <dd>
            <span className="badge muted" data-testid="results-verified-ux">
              {String(synthesisVerifiedLabel())}
            </span>
          </dd>
        </dl>
        <p className="muted">{aggregate.verification.note}</p>
        <p className="muted research-card-note">
          Architect synthesis never grants Verified. displayed verified is always false in product UX.
        </p>
      </section>
    </div>
  )
}