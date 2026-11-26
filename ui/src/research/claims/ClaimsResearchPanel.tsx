import { useCallback, useEffect, useState, type FormEvent } from "react"
import { listClaims, proposeClaim, type ApiFailure } from "./client"
import type { FleetClaim } from "../../types"
import { Alert, asFailure } from "../../views"
import { ClaimDetail } from "../../integrity/ClaimDetail"
import { ClaimStatusChip } from "../../integrity/ClaimStatusChip"
import { CLAIM_STATUSES } from "../../integrity/claimStatus"
import { newIdempotencyKey } from "../../integrity/idempotency"

export type ClaimsResearchPanelProps = {
  name: string
  programId: string | null
}


export function ClaimsResearchPanel({ name, programId }: ClaimsResearchPanelProps) {
  const [claims, setClaims] = useState<FleetClaim[] | null>(null)
  const [nextCursor, setNextCursor] = useState<string | null>(null)
  const [statusFilter, setStatusFilter] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null)
  const [proposeStatement, setProposeStatement] = useState("")
  const [proposeBusy, setProposeBusy] = useState(false)

  const loadClaims = useCallback(
    async (signal: AbortSignal, cursor?: string | null, append = false) => {
      if (!programId) {
        setClaims(null)
        setNextCursor(null)
        return
      }
      setLoading(true)
      setError(null)
      try {
        const page = await listClaims(
          name,
          programId,
          {
            status: statusFilter || undefined,
            cursor: cursor ?? undefined,
            limit: 50,
          },
          signal,
        )
        setClaims((prev) => (append && prev ? [...prev, ...page.claims] : page.claims))
        setNextCursor(page.next_cursor)
      } catch (reason: unknown) {
        if (!signal.aborted) setError(asFailure(reason))
      } finally {
        if (!signal.aborted) setLoading(false)
      }
    },
    [name, programId, statusFilter],
  )

  useEffect(() => {
    const controller = new AbortController()
    setSelectedClaimId(null)
    void loadClaims(controller.signal)
    return () => controller.abort()
  }, [loadClaims])

  const onClaimUpdated = useCallback((claim: FleetClaim) => {
    setClaims((prev) => {
      if (!prev) return [claim]
      return prev.map((row) => (row.claim_id === claim.claim_id ? claim : row))
    })
  }, [])

  async function onPropose(event: FormEvent) {
    event.preventDefault()
    if (!programId) return
    const statement = proposeStatement.trim()
    if (!statement) return
    setProposeBusy(true)
    setError(null)
    try {
      const response = await proposeClaim(name, programId, {
        statement,
        idempotency_key: newIdempotencyKey("propose"),
      })
      setProposeStatement("")
      setClaims((prev) => (prev ? [response.claim, ...prev] : [response.claim]))
      setSelectedClaimId(response.claim.claim_id)
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      setProposeBusy(false)
    }
  }

  const selected = selectedClaimId
    ? claims?.find((c) => c.claim_id === selectedClaimId) ?? null
    : null

  if (!programId) {
    return (
      <section className="panel research-claims-panel" data-testid="claims-panel">
        <header className="research-claims-header">
          <h2>Claims & verification</h2>
        </header>
        <p className="muted" data-testid="claims-panel-no-program">
          Select a research program to propose claims, attach evidence, and request F4 verification.
        </p>
      </section>
    )
  }

  if (selectedClaimId && selected) {
    return (
      <section className="panel research-claims-panel" data-testid="claims-panel">
        <header className="research-claims-header">
          <h2>Claims & verification</h2>
        </header>
        {error ? <Alert failure={error} onRetry={() => loadClaims(new AbortController().signal)} /> : null}
        <ClaimDetail
          name={name}
          programId={programId}
          claimId={selectedClaimId}
          listStatus={selected.status}
          onClaimUpdated={onClaimUpdated}
          onClose={() => setSelectedClaimId(null)}
        />
      </section>
    )
  }

  return (
    <section className="panel research-claims-panel" data-testid="claims-panel">
      <header className="research-claims-header">
        <h2>Claims & verification</h2>
        <p className="muted concept-chain" data-testid="claims-honesty-copy">
          Propose → evidence → verification request → independence assessment → trust terminal on the
          ledger only. Verified requires claim_verified; synthesis and evaluation success never grant it.
        </p>
      </header>
      {error ? <Alert failure={error} onRetry={() => loadClaims(new AbortController().signal)} /> : null}
      <div className="actions" data-testid="claims-toolbar">
        <label htmlFor="claims-status-filter">Status</label>
        <select
          id="claims-status-filter"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
        >
          <option value="">All</option>
          {CLAIM_STATUSES.map((status) => (
            <option key={status} value={status}>
              {status}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="quiet"
          disabled={loading}
          onClick={() => loadClaims(new AbortController().signal)}
          data-testid="claims-refresh"
        >
          Refresh
        </button>
      </div>
      <form className="actions" onSubmit={onPropose} data-testid="claim-propose-form">
        <label htmlFor="claim-propose-statement">Propose claim</label>
        <textarea
          id="claim-propose-statement"
          rows={2}
          value={proposeStatement}
          onChange={(e) => setProposeStatement(e.target.value)}
          placeholder="Statement to record on the ledger…"
        />
        <button type="submit" className="primary" disabled={proposeBusy || !proposeStatement.trim()}>
          Propose
        </button>
      </form>
      {loading && claims === null ? (
        <p className="muted" data-testid="claims-loading">
          Loading claims…
        </p>
      ) : null}
      {!loading && claims && claims.length === 0 ? (
        <p className="muted" data-testid="claims-empty">
          No claims for this program yet. Propose one above.
        </p>
      ) : null}
      {claims && claims.length > 0 ? (
        <ul className="event-snip" data-testid="claims-list">
          {claims.map((claim) => (
            <li key={claim.claim_id} data-testid={`claim-row-${claim.claim_id}`}>
              <button
                type="button"
                className="quiet"
                onClick={() => setSelectedClaimId(claim.claim_id)}
                data-testid={`claim-open-${claim.claim_id}`}
              >
                <ClaimStatusChip status={claim.status} />
              </button>{" "}
              <code>{claim.claim_id}</code>
              {claim.head_version?.statement ? (
                <span className="muted"> — {claim.head_version.statement}</span>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
      {nextCursor ? (
        <button
          type="button"
          className="quiet"
          disabled={loading}
          onClick={() => loadClaims(new AbortController().signal, nextCursor, true)}
          data-testid="claims-load-more"
        >
          Load more
        </button>
      ) : null}
    </section>
  )
}