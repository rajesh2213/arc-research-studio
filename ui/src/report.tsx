import { useEffect, useState } from "react"
import { researchReport } from "./api"
import { Alert, asFailure } from "./views"
import type { ApiFailure } from "./api"

type Source = {
  source_id: string
  paper_id: string | null
  chunk_id: string | null
  title: string | null
  source_path: string | null
  source_sha256: string | null
  text_sha256: string | null
  page_start: number | null
  page_end: number | null
  section: string | null
  obtained: string[]
  text_included: boolean
  omission_reason: string | null
  text?: string
  note: string
}

type Claim = {
  claim_id: string | null
  text: string | null
  category: string
  evidence_references: string[]
  supporting_references: string[]
  contradicting_references: string[]
  missing_references: string[]
  settled: boolean
}

type Hypothesis = {
  hypothesis_id: string
  statement: string | null
  motivation: string | null
  proposed_method: string | null
  predictions: string[]
  failure_conditions: string[]
  evidence_references: string[]
  critique: {
    weaknesses: { issue: string | null; severity: string | null }[]
    counterexamples: { scenario: string | null }[]
  }
  finding: boolean
}

type ScientificHonesty = {
  ok?: boolean
  violations?: string[]
  independent_verification_claims_allowed?: boolean
  policy?: { same_model_is_not_independent?: boolean; negative_inconclusive_first_class?: boolean }
  chat_summary?: { outcome_path?: string; headline?: string; nonpositive?: boolean; chat_text?: string }
  independence_advertising?: { allowed?: boolean; message?: string }
  discovery_advertising?: { allowed?: boolean; message?: string }
}

type Report = {
  report_id: string | null
  run_id: string | null
  project: string
  run_completion: { lifecycle: string | null; state: string | null; stop_reason: string | null; completed_at: string | null }
  research_outcome: { disposition: string; objective_achieved: boolean; basis: string }
  overview: { question: string; objective_note: string; workflow: { stage: string; status: string }[] }
  findings: { note: string; evidence_labeled: Claim[]; contradicted: Claim[]; unanswered: string[] }
  methodology: { stage: string; outcome: string; note: string }[]
  sources: Source[]
  claims: Claim[]
  hypotheses: Hypothesis[]
  validation: { evaluations: { result_id: string | null; status: string; executed: boolean | null }[]; computations: { result_id: string | null; status: string }[]; proposed_tests: { test: string | null; status: string }[]; note: string }
  limitations: string[]
  unresolved: string[]
  provenance: { checkpoint_id: string | null; evidence_sha256: string | null; configuration_fingerprint: string | null; model_identity: string | null; full_reproducibility: boolean; reproducibility_note: string; artifact_links: { artifact_type: string | null; artifact_id: string | null; fingerprint: string | null }[] }
  scientific_honesty?: ScientificHonesty
  export: { markdown: string; html: string }
  non_claim: string
}

export function ReportView({ name, runId }: { name: string; runId: string }) {
  const [report, setReport] = useState<Report | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setReport(null)
    setError(null)
    researchReport(name, runId, controller.signal).then((value) => {
      if (!controller.signal.aborted) setReport(value as Report)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(asFailure(reason))
    })
    return () => controller.abort()
  }, [name, runId])

  return (
    <section className="report">
      <div className="bar">
        <h1>Research report</h1>
        <a className="button quiet" href={`#/p/${name}/run/${runId}`}>Back to run</a>
      </div>
      {error ? <Alert failure={error} /> : null}
      {report === null && error === null ? <p>Loading report…</p> : null}
      {report ? <ReportBody name={name} runId={runId} report={report} /> : null}
    </section>
  )
}

function ReportBody({ name, runId, report }: { name: string; runId: string; report: Report }) {
  const completion = report.run_completion
  const outcome = report.research_outcome
  return (
    <>
      <div className="panel">
        <p><strong>{report.overview.question || "Question not stored"}</strong></p>
        <p>Report <code>{report.report_id}</code></p>
        <p>Run <code>{report.run_id || runId}</code> in <code>{name}</code></p>
        <p>Technical status <span className={`badge ${completion.lifecycle || "running"}`}>{completion.lifecycle || "not recorded"}</span> {completion.stop_reason ? <span className="muted">{completion.stop_reason}</span> : null}</p>
        <p>Research outcome <span className="badge limited">{outcome.disposition}</span></p>
        <p>{outcome.basis}</p>
        {completion.completed_at ? <p className="muted">Completed {completion.completed_at}</p> : null}
        <p className="muted">{report.overview.objective_note}</p>
        <div className="actions">
          <button type="button" onClick={() => download(`${report.report_id || runId}.md`, report.export.markdown, "text/markdown")}>Download Markdown</button>
          <button type="button" onClick={() => download(`${report.report_id || runId}.html`, report.export.html, "text/html")}>Download HTML</button>
        </div>
      </div>
      <section className="panel">
        <h2>Executive summary</h2>
        <p>{report.findings.note}</p>
        {report.findings.evidence_labeled.length === 0 ? <p className="muted">No claim carries an evidence label of support.</p> : null}
        <ul>
          {report.findings.evidence_labeled.map((item) => <li key={item.claim_id}>{item.text} <span className="muted">Evidence label only.</span></li>)}
        </ul>
        {report.unresolved.length === 0 ? <p className="muted">No unresolved question was stored.</p> : <ul>{report.unresolved.map((item) => <li key={item}>{item}</li>)}</ul>}
      </section>
      {report.scientific_honesty ? (
        <section className="panel" data-testid="scientific-honesty">
          <h2>Scientific honesty</h2>
          <p>
            Stamp{" "}
            <span className={`badge ${report.scientific_honesty.ok === false ? "failed" : "limited"}`}>
              {report.scientific_honesty.ok === false ? "violations" : "ok"}
            </span>
            {" "}· Independent verification claims{" "}
            <span className="badge limited">disabled</span>
          </p>
          {report.scientific_honesty.chat_summary?.headline ? (
            <p>{report.scientific_honesty.chat_summary.headline}</p>
          ) : null}
          {report.scientific_honesty.chat_summary?.outcome_path ? (
            <p className="muted">
              Chat outcome path <code>{report.scientific_honesty.chat_summary.outcome_path}</code>
              {report.scientific_honesty.chat_summary.nonpositive ? " · non-positive first-class" : ""}
            </p>
          ) : null}
          <p className="muted">Same-model critique is not independent verification.</p>
          {(report.scientific_honesty.violations || []).length > 0 ? (
            <ul>{report.scientific_honesty.violations!.map((item) => <li key={item}>{item}</li>)}</ul>
          ) : null}
        </section>
      ) : null}
      <section className="panel">
        <h2>Methodology</h2>
        {report.methodology.length === 0 ? <p className="muted">No stage was stored.</p> : null}
        <ol className="timeline">
          {report.methodology.map((item) => <li key={`${item.stage}-${item.outcome}`}><strong>{item.stage}</strong> · {item.outcome}<div className="muted">{item.note}</div></li>)}
        </ol>
      </section>
      <section className="panel">
        <h2>Evidence and sources</h2>
        {report.sources.length === 0 ? <p className="muted">No source was stored. None was added to fill that gap.</p> : null}
        <ul>
          {report.sources.map((source) => (
            <li key={source.source_id} id={`source-${source.source_id}`}>
              <code>{source.source_id}</code>
              {source.title ? ` · ${source.title}` : ""}
              <div className="muted">Obtained as {source.obtained.join(", ") || "recorded"}. {source.note}</div>
              <div>Path {source.source_path || "not stored"} · source hash {source.source_sha256 || "not stored"} · text hash {source.text_sha256 || "not stored"}</div>
              {source.page_start !== null ? <div>Pages {source.page_start}{source.page_end !== null ? `–${source.page_end}` : ""} {source.section || ""}</div> : null}
              {source.text_included && source.text ? <blockquote>{source.text}</blockquote> : <p className="muted">{source.omission_reason || "No passage was stored."}</p>}
            </li>
          ))}
        </ul>
      </section>
      <section className="panel">
        <h2>Claims</h2>
        {report.claims.length === 0 ? <p className="muted">No claim was stored.</p> : null}
        <ul>
          {report.claims.map((claim) => (
            <li key={claim.claim_id || claim.text}>
              <p>{claim.text}</p>
              <p className="muted">Category {claim.category}. {claim.settled ? "" : "Not a settled finding."}</p>
              <EvidenceLinks label="Supporting" ids={claim.supporting_references} />
              <EvidenceLinks label="Contradicting" ids={claim.contradicting_references} />
              {claim.missing_references.length > 0 ? <p>Missing from stored evidence: {claim.missing_references.join(", ")}</p> : null}
            </li>
          ))}
        </ul>
      </section>
      <section className="panel">
        <h2>Hypotheses</h2>
        <p className="muted">A hypothesis is a proposal. It is not shown here as a finding.</p>
        {report.hypotheses.length === 0 ? <p className="muted">No hypothesis was stored.</p> : null}
        {report.hypotheses.map((item) => (
          <article key={item.hypothesis_id}>
            <h3>{item.hypothesis_id}</h3>
            <p>{item.statement || "Statement not stored."}</p>
            {item.motivation ? <p>Motivation {item.motivation}</p> : null}
            {item.proposed_method ? <p>Proposed method {item.proposed_method}</p> : null}
            {item.predictions.length > 0 ? <p>Expected {item.predictions.join("; ")}</p> : null}
            {item.failure_conditions.length > 0 ? <p>Failure conditions {item.failure_conditions.join("; ")}</p> : null}
            <EvidenceLinks label="Evidence references" ids={item.evidence_references} />
            {item.critique.counterexamples.length > 0 ? <p>Counterexample {item.critique.counterexamples.map((entry) => entry.scenario).filter(Boolean).join("; ")}</p> : null}
            {item.critique.weaknesses.length > 0 ? <p>Critique {item.critique.weaknesses.map((entry) => entry.issue).filter(Boolean).join("; ")}</p> : null}
          </article>
        ))}
      </section>
      <section className="panel">
        <h2>Validation</h2>
        <p>{report.validation.note}</p>
        {report.validation.evaluations.length === 0 && report.validation.computations.length === 0 ? <p className="muted">No evaluation or computation was stored.</p> : null}
        <ul>
          {report.validation.computations.map((item) => <li key={item.result_id}>Computation {item.result_id} · stored status {item.status}</li>)}
          {report.validation.evaluations.map((item) => <li key={item.result_id}>Evaluation {item.result_id} · stored status {item.status}{item.executed === false ? " · not executed" : ""}</li>)}
          {report.validation.proposed_tests.map((item) => <li key={item.test}>Proposed test {item.test} · {item.status}</li>)}
        </ul>
      </section>
      <section className="panel">
        <h2>Limitations</h2>
        {report.limitations.length === 0 ? <p className="muted">No limitation was stored.</p> : <ul>{report.limitations.map((item) => <li key={item}>{item}</li>)}</ul>}
      </section>
      <section className="panel">
        <h2>Reproducibility</h2>
        <p>{report.provenance.reproducibility_note}</p>
        <p>Checkpoint <code>{report.provenance.checkpoint_id || "not stored"}</code></p>
        <p>Evidence hash <code>{report.provenance.evidence_sha256 || "not stored"}</code></p>
        <p>Configuration fingerprint <code>{report.provenance.configuration_fingerprint || "not stored"}</code></p>
        <p>Model <code>{report.provenance.model_identity || "not stored"}</code></p>
        <ul>
          {report.provenance.artifact_links.map((item) => (
            <li key={`${item.artifact_type}-${item.artifact_id}`}>
              {item.artifact_type && item.artifact_id ? <a href={`#/p/${name}/run/${runId}/artifact/${item.artifact_type}/${item.artifact_id}`}>{item.artifact_type} {item.artifact_id}</a> : "Artifact reference incomplete"}
              {item.fingerprint ? <span className="muted"> · {item.fingerprint}</span> : null}
            </li>
          ))}
        </ul>
        <p className="muted">{report.non_claim}</p>
      </section>
    </>
  )
}

function EvidenceLinks({ label, ids }: { label: string; ids: string[] }) {
  if (ids.length === 0) return null
  return (
    <p>
      {label}{" "}
      {ids.map((id) => <a key={id} href={`#source-${id}`}> {id}</a>)}
    </p>
  )
}

function download(filename: string, contents: string, type: string) {
  const url = URL.createObjectURL(new Blob([contents], { type }))
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
