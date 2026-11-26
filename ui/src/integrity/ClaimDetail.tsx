import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react"
import {
  getClaim,
  getClaimHistory,
  getClaimVerification,
  getEvidence,
  listClaimEvidenceLinks,
  type ApiFailure,
} from "../api"
import type {
  ClaimEvidenceLink,
  ClaimHistoryResponse,
  ClaimVerificationView,
  ClaimVersion,
  EvidenceRow,
  FleetClaim,
} from "../types"
import {
  attachCounterevidence,
  attachSupportingEvidence,
  canAttachCounterevidence,
  canChallengeWithRefute,
  claimVerifiedHonesty,
  IndependenceStatus,
  requestRefuteVerification,
  requestSupportVerification,
  requestVerificationByMode,
  VERIFICATION_MODES,
  verificationModeLabel,
  type IndependenceAssessmentRow,
  type VerificationMode,
} from "../research/claims"
import { Alert, asFailure } from "../views"
import { ClaimStatusChip } from "./ClaimStatusChip"
import { canRequestVerification, shouldPollClaimStatus } from "./claimStatus"
import { newIdempotencyKey } from "./idempotency"

const VERIFY_POLL_MS = 3000

export type ClaimDetailProps = {
  name: string
  programId: string
  claimId: string
  listStatus: string
  onClaimUpdated: (claim: FleetClaim) => void
  onClose: () => void
}

export function ClaimDetail({
  name,
  programId,
  claimId,
  listStatus,
  onClaimUpdated,
  onClose,
}: ClaimDetailProps) {
  const [claim, setClaim] = useState<FleetClaim | null>(null)
  const [headVersion, setHeadVersion] = useState<ClaimVersion | null>(null)
  const [history, setHistory] = useState<ClaimHistoryResponse | null>(null)
  const [links, setLinks] = useState<ClaimEvidenceLink[] | null>(null)
  const [evidenceRows, setEvidenceRows] = useState<Record<string, EvidenceRow>>({})
  const [verification, setVerification] = useState<ClaimVerificationView | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [busy, setBusy] = useState(false)

  const [linkEvidenceId, setLinkEvidenceId] = useState("")
  const [linkPolarity, setLinkPolarity] = useState("supports")
  const [inlineStatement, setInlineStatement] = useState("")
  const [verificationMode, setVerificationMode] = useState<VerificationMode>("support_check")

  const refreshDetail = useCallback(
    async (signal: AbortSignal) => {
      const detail = await getClaim(name, programId, claimId, signal)
      setClaim(detail.claim)
      setHeadVersion(detail.claim_version)
      onClaimUpdated(detail.claim)
      const [hist, linkPage, verifyView] = await Promise.all([
        getClaimHistory(name, programId, claimId, { limit: 50 }, signal),
        listClaimEvidenceLinks(name, programId, claimId, signal),
        getClaimVerification(name, programId, claimId, signal).catch(() => null),
      ])
      setHistory(hist)
      const evLinks = linkPage.evidence
      setLinks(evLinks)
      setVerification(verifyView)
      const rows: Record<string, EvidenceRow> = {}
      await Promise.all(
        evLinks.map(async (link) => {
          const eid = link.evidence_id
          if (!eid || rows[eid]) return
          try {
            const body = await getEvidence(name, programId, eid, signal)
            rows[eid] = body.evidence
          } catch {
            
          }
        }),
      )
      setEvidenceRows(rows)
    },
    [claimId, name, onClaimUpdated, programId],
  )

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    refreshDetail(controller.signal)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [refreshDetail])

  const status = claim?.status ?? listStatus
  const historyEvents = history?.events ?? []
  const statusHonesty = useMemo(
    () => claimVerifiedHonesty(status, historyEvents),
    [status, historyEvents],
  )
  const independenceAssessments = useMemo(() => {
    const raw = history as (ClaimHistoryResponse & { independence_assessments?: unknown }) | null
    const rows = raw?.independence_assessments
    return Array.isArray(rows) ? (rows as IndependenceAssessmentRow[]) : null
  }, [history])

  useEffect(() => {
    if (!shouldPollClaimStatus(status)) return undefined
    const controller = new AbortController()
    const tick = () => {
      refreshDetail(controller.signal).catch(() => undefined)
    }
    const id = window.setInterval(tick, VERIFY_POLL_MS)
    return () => {
      controller.abort()
      window.clearInterval(id)
    }
  }, [refreshDetail, status])

  async function onRequestVerification(mode: VerificationMode) {
    if (!claim) return
    if (mode === "refute_check" && !canChallengeWithRefute(claim.status)) return
    if (mode !== "refute_check" && !canRequestVerification(claim.status)) return
    setBusy(true)
    setError(null)
    const scope = { project: name, programId }
    const base = {
      claim_version_id: claim.head_version_id,
      start: true,
      idempotency_key: newIdempotencyKey(mode === "refute_check" ? "refute" : "verify"),
    }
    try {
      const response =
        mode === "support_check"
          ? await requestSupportVerification(scope, claimId, base)
          : mode === "refute_check"
            ? await requestRefuteVerification(scope, claimId, base)
            : await requestVerificationByMode(scope, claimId, mode, base)
      setClaim(response.claim)
      onClaimUpdated(response.claim)
      const verifyView = await getClaimVerification(name, programId, claimId)
      setVerification(verifyView)
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      setBusy(false)
    }
  }

  async function onLinkEvidence(event: FormEvent) {
    event.preventDefault()
    if (!claim) return
    const evidenceId = linkEvidenceId.trim()
    const statement = inlineStatement.trim()
    if (!evidenceId && !statement) return
    setBusy(true)
    setError(null)
    try {
      const scope = { project: name, programId }
      const idem = newIdempotencyKey("link")
      const response =
        linkPolarity === "contradicts"
          ? evidenceId.length > 0
            ? await attachCounterevidence(scope, claimId, { evidence_id: evidenceId }, idem)
            : await attachCounterevidence(
                scope,
                claimId,
                {
                  evidence: {
                    kind: "citation",
                    role_class: "counter",
                    idempotency_key: newIdempotencyKey("ev"),
                    statement,
                    polarity_default: "contradicts",
                  },
                },
                idem,
              )
          : evidenceId.length > 0
            ? await attachSupportingEvidence(scope, claimId, { evidence_id: evidenceId }, idem)
            : await attachSupportingEvidence(
                scope,
                claimId,
                {
                  evidence: {
                    kind: "citation",
                    role_class: "primary",
                    idempotency_key: newIdempotencyKey("ev"),
                    statement,
                    polarity_default: linkPolarity,
                  },
                },
                idem,
              )
      if (response.claim) {
        setClaim(response.claim)
        onClaimUpdated(response.claim)
      }
      const linkPage = await listClaimEvidenceLinks(name, programId, claimId)
      setLinks(linkPage.evidence)
      setLinkEvidenceId("")
      setInlineStatement("")
    } catch (reason: unknown) {
      setError(asFailure(reason))
    } finally {
      setBusy(false)
    }
  }

  const showLinkForm = claim && canAttachCounterevidence(claim.status)

  return (
    <div className="panel-section" data-testid="claim-detail">
      <div className="actions" style={{ marginBottom: "0.5rem" }}>
        <button type="button" className="quiet" onClick={onClose} data-testid="claim-detail-close">
          Back to list
        </button>
      </div>
      {error ? (
        <Alert
          failure={error}
          onRetry={() => refreshDetail(new AbortController().signal).catch(() => undefined)}
        />
      ) : null}
      {loading && !claim ? (
        <p className="muted" data-testid="claim-detail-loading">
          Loading claim…
        </p>
      ) : null}
      {claim ? (
        <>
          <p data-testid="claim-detail-header">
            <ClaimStatusChip
              status={statusHonesty.displayStatus}
              caveat={statusHonesty.caveat}
              f4Verified={status === "Verified" ? statusHonesty.hasTerminalEvent : undefined}
            />{" "}
            <code data-testid="claim-detail-id">{claim.claim_id}</code>
          </p>
          {headVersion?.statement ? (
            <blockquote className="muted" data-testid="claim-detail-statement">
              {headVersion.statement}
            </blockquote>
          ) : null}
          <p className="muted" data-testid="claim-honesty-note">
            Reject (Refuted), challenge (Contested), and Verified are ledger trust terminals only — via F4
            verification results and independence PASS, never from synthesis or evaluation success.
          </p>
          <div className="actions" data-testid="claim-verification-actions">
            <label htmlFor="claim-verification-mode">Verification mode</label>
            <select
              id="claim-verification-mode"
              value={verificationMode}
              onChange={(e) => setVerificationMode(e.target.value as VerificationMode)}
            >
              {VERIFICATION_MODES.map((mode) => (
                <option key={mode} value={mode}>
                  {verificationModeLabel(mode)}
                </option>
              ))}
            </select>
            {canRequestVerification(claim.status) ? (
              <button
                type="button"
                className="primary"
                disabled={busy}
                onClick={() => void onRequestVerification(verificationMode)}
                data-testid="claim-request-verification"
              >
                Request verification
              </button>
            ) : null}
            {canChallengeWithRefute(claim.status) ? (
              <button
                type="button"
                className="quiet"
                disabled={busy}
                onClick={() => void onRequestVerification("refute_check")}
                data-testid="claim-challenge-refute"
              >
                Challenge (refute check)
              </button>
            ) : null}
          </div>
          {shouldPollClaimStatus(claim.status) ? (
            <p className="muted" data-testid="claim-verification-pending">
              Verification in progress — refreshing from the ledger every few seconds.
            </p>
          ) : null}
          {history ? (
            <IndependenceStatus events={history.events} assessments={independenceAssessments} />
          ) : null}
          {verification?.verification ? (
            <VerificationSection view={verification} />
          ) : shouldPollClaimStatus(claim.status) ? (
            <p className="muted" data-testid="claim-verification-empty">
              No verification task details yet.
            </p>
          ) : null}
          {showLinkForm ? (
            <form className="actions" onSubmit={onLinkEvidence} data-testid="claim-evidence-link-form">
              <label htmlFor="claim-link-evidence-id">Evidence id (optional if statement below)</label>
              <input
                id="claim-link-evidence-id"
                value={linkEvidenceId}
                onChange={(e) => setLinkEvidenceId(e.target.value)}
                placeholder="evid-…"
              />
              <label htmlFor="claim-link-polarity">Polarity</label>
              <select id="claim-link-polarity" value={linkPolarity} onChange={(e) => setLinkPolarity(e.target.value)}>
                <option value="supports">Supporting evidence</option>
                <option value="contradicts">Counterevidence</option>
                <option value="unresolved">Unresolved</option>
                <option value="cited_only">Cited only</option>
              </select>
              <label htmlFor="claim-inline-statement">Or create inline statement</label>
              <textarea
                id="claim-inline-statement"
                rows={2}
                value={inlineStatement}
                onChange={(e) => setInlineStatement(e.target.value)}
              />
              <button type="submit" className="quiet" disabled={busy}>
                Link evidence
              </button>
            </form>
          ) : null}
          {links ? (
            <ul data-testid="claim-evidence-list">
              {links.length === 0 ? (
                <li className="muted">No evidence links yet.</li>
              ) : (
                links.map((link) => (
                  <li key={link.link_id ?? `${link.evidence_id}-${link.created_at}`}>
                    <code>{link.evidence_id ?? "unknown"}</code>
                    {link.polarity ? ` · ${link.polarity}` : null}
                    {link.evidence_id && evidenceRows[link.evidence_id]?.statement
                      ? ` — ${evidenceRows[link.evidence_id].statement}`
                      : null}
                  </li>
                ))
              )}
            </ul>
          ) : null}
          {history ? <ClaimHistorySection history={history} /> : null}
        </>
      ) : null}
    </div>
  )
}

function VerificationSection({ view }: { view: ClaimVerificationView }) {
  const v = view.verification
  if (!v) return null
  return (
    <div data-testid="claim-verification-view">
      <h3>Verification task</h3>
      <p>
        Task <code>{v.task.task_id}</code> · {v.task.status}
        {v.active ? " (active)" : ""}
      </p>
      {v.attempts.length > 0 ? (
        <ul>
          {v.attempts.map((a, i) => (
            <li key={a.attempt_id ?? `att-${i}`}>
              Attempt {a.attempt_id ?? "—"} · {a.status ?? "—"}
              {a.run_id ? (
                <>
                  {" "}
                  · run <code>{a.run_id}</code>
                </>
              ) : null}
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">No attempts started yet.</p>
      )}
      {v.results.length > 0 ? (
        <ul data-testid="claim-verification-results">
          {v.results.map((r, i) => (
            <li key={r.verification_result_id ?? `vr-${i}`}>{r.finding ?? "—"}</li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

function ClaimHistorySection({ history }: { history: ClaimHistoryResponse }) {
  return (
    <div data-testid="claim-history">
      <h3>History</h3>
      {history.events.length > 0 ? (
        <ul className="event-snip">
          {history.events.map((ev) => (
            <li key={ev.event_id}>
              <span className="muted">{ev.created_at ?? "—"}</span> {ev.event_type}
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">No program events recorded for this claim.</p>
      )}
      {history.results.length > 0 ? (
        <>
          <h4>Verification results</h4>
          <ul>
            {history.results.map((r, i) => (
              <li key={r.verification_result_id ?? `r-${i}`}>
                {r.finding ?? "—"}
                {r.created_at ? ` (${r.created_at})` : null}
              </li>
            ))}
          </ul>
        </>
      ) : null}
      {history.decisions.length > 0 ? (
        <>
          <h4>Decisions</h4>
          <ul>
            {history.decisions.map((d, i) => (
              <li key={d.decision_id ?? `d-${i}`}>
                {(d as { to_status?: string; outcome?: string }).to_status ??
                  d.outcome ??
                  "—"}
                {d.created_at ? ` (${d.created_at})` : null}
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </div>
  )
}