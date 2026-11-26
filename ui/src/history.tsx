import { useEffect, useState } from "react"
import {
  getCorpusDocument,
  listCorpus,
  listProgramEvidence,
  listPrograms,
  listStoredArtifacts,
  projectHistory,
  type ApiFailure,
} from "./api"
import type { HistoryRun } from "./types"
import { Alert, badgeClass, runLabel } from "./views"

export function HistoryView({ name }: { name: string }) {
  const [runs, setRuns] = useState<HistoryRun[] | null>(null)
  const [error, setError] = useState<ApiFailure | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    projectHistory(name, controller.signal)
      .then(setRuns)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name])

  return (
    <section data-testid="history-view" className="history-view">
      <div className="bar">
        <h1>Run history</h1>
        <span className="actions">
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/artifacts`}>Library</a>
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/compare`}>Compare</a>
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/chat`}>Research</a>
        </span>
      </div>
      {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}
      {runs === null && !error ? <p className="muted">Loading history…</p> : null}
      {runs && runs.length === 0 ? <p className="muted">No runs recorded yet.</p> : null}
      {runs && runs.length > 0 ? (
        <table className="history-table">
          <thead>
            <tr>
              <th>Run</th>
              <th>Status</th>
              <th>Question</th>
              <th>Updated</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.run_id}>
                <td><code>{run.run_id}</code></td>
                <td><span className={`badge ${badgeClass(run)}`}>{runLabel(run)}</span></td>
                <td>{run.question || "—"}</td>
                <td className="muted">{run.updated_at || run.created_at || "—"}</td>
                <td className="actions">
                  <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(run.run_id)}`}>Open</a>
                  <a href={`#/p/${encodeURIComponent(name)}/lab/run/${encodeURIComponent(run.run_id)}`}>Lab</a>
                  <a href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(run.run_id)}/report`}>Report</a>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </section>
  )
}

type CorpusDoc = {
  document_id: string
  source_path: string | null
  status: string
  chunk_count: number
  source_sha256: string | null
}

type LibraryTab = "documents" | "papers" | "evidence" | "artifacts"

export function ArtifactsBrowser({ name }: { name: string }) {
  const [tab, setTab] = useState<LibraryTab>("documents")
  const [error, setError] = useState<ApiFailure | null>(null)

  const [documents, setDocuments] = useState<CorpusDoc[] | null>(null)
  const [documentCount, setDocumentCount] = useState(0)
  const [indexedPassages, setIndexedPassages] = useState(0)
  const [catalogPassages, setCatalogPassages] = useState<number | null>(null)
  const [selectedDocId, setSelectedDocId] = useState("")
  const [docDetail, setDocDetail] = useState<Record<string, unknown> | null>(null)

  const [runs, setRuns] = useState<HistoryRun[] | null>(null)
  const [selectedRun, setSelectedRun] = useState("")
  const [artifacts, setArtifacts] = useState<{ artifact_id: string; kind: string; media_type: string }[] | null>(null)

  const [programs, setPrograms] = useState<{ program_id: string; title: string }[] | null>(null)
  const [selectedProgram, setSelectedProgram] = useState("")
  const [evidence, setEvidence] = useState<Record<string, unknown>[] | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    listCorpus(name, controller.signal)
      .then((body) => {
        if (controller.signal.aborted) return
        const docs = (body.documents as CorpusDoc[] | undefined) ?? []
        setDocuments(docs)
        setDocumentCount(typeof body.document_count === "number" ? body.document_count : docs.length)
        setIndexedPassages(
          typeof body.indexed_passage_count === "number"
            ? body.indexed_passage_count
            : docs.reduce((sum, item) => sum + (item.chunk_count || 0), 0),
        )
        setCatalogPassages(
          typeof body.catalog_passage_count === "number" ? body.catalog_passage_count : null,
        )
        if (!selectedDocId && docs[0]?.document_id) setSelectedDocId(docs[0].document_id)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name])

  useEffect(() => {
    if (!selectedDocId) {
      setDocDetail(null)
      return
    }
    const controller = new AbortController()
    getCorpusDocument(name, selectedDocId, controller.signal)
      .then((body) => {
        if (!controller.signal.aborted) {
          setDocDetail((body.document as Record<string, unknown>) || null)
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name, selectedDocId])

  useEffect(() => {
    const controller = new AbortController()
    projectHistory(name, controller.signal)
      .then((items) => {
        setRuns(items)
        if (items[0]?.run_id) setSelectedRun(items[0].run_id)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    listPrograms(name, controller.signal)
      .then((items) => {
        setPrograms(items.map((item) => ({ program_id: item.program_id, title: item.title })))
        if (items[0]?.program_id) setSelectedProgram(items[0].program_id)
      })
      .catch(() => {
        if (!controller.signal.aborted) setPrograms([])
      })
    return () => controller.abort()
  }, [name])

  useEffect(() => {
    if (!selectedRun) {
      setArtifacts(null)
      return
    }
    const controller = new AbortController()
    listStoredArtifacts(name, selectedRun, controller.signal)
      .then(setArtifacts)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name, selectedRun])

  useEffect(() => {
    if (!selectedProgram) {
      setEvidence(null)
      return
    }
    const controller = new AbortController()
    listProgramEvidence(name, selectedProgram, controller.signal)
      .then((rows) => {
        if (!controller.signal.aborted) setEvidence(rows)
      })
      .catch(() => {
        if (!controller.signal.aborted) setEvidence([])
      })
    return () => controller.abort()
  }, [name, selectedProgram])

  const chunks = Array.isArray(docDetail?.chunks) ? (docDetail?.chunks as Record<string, unknown>[]) : []

  return (
    <section data-testid="artifacts-browser" className="artifacts-browser library-view">
      <div className="bar">
        <h1>Library</h1>
        <span className="actions">
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/experiments`}>Runs</a>
          <a className="button quiet" href={`#/p/${encodeURIComponent(name)}/chat`}>Research</a>
        </span>
      </div>
      {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}

      <p className="muted" data-testid="library-inventory">
        {documentCount} document{documentCount === 1 ? "" : "s"} · {indexedPassages} indexed passage
        {indexedPassages === 1 ? "" : "s"}
        {catalogPassages !== null ? ` · ${catalogPassages} catalog passage${catalogPassages === 1 ? "" : "s"}` : ""}
      </p>

      <div className="library-tabs" role="tablist" aria-label="Library sections">
        {(
          [
            ["documents", "Documents"],
            ["papers", "Papers and sources"],
            ["evidence", "Evidence passages"],
            ["artifacts", "Research artifacts"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            className={tab === id ? "active" : "quiet"}
            onClick={() => setTab(id)}
            data-testid={`library-tab-${id}`}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "documents" || tab === "papers" ? (
        <div className="lab-surface" data-testid="library-documents">
          <p className="muted">
            Local corpus documents (same store as Settings). Passage text follows redistribution policy.
          </p>
          {documents === null ? <p className="muted">Loading documents…</p> : null}
          {documents && documents.length === 0 ? <p className="muted">No documents are indexed.</p> : null}
          {documents && documents.length > 0 ? (
            <div className="library-split">
              <ul className="event-snip">
                {documents.map((doc) => (
                  <li key={doc.document_id}>
                    <button
                      type="button"
                      className={selectedDocId === doc.document_id ? "quiet active" : "quiet"}
                      onClick={() => setSelectedDocId(doc.document_id)}
                    >
                      {doc.source_path || doc.document_id}
                    </button>
                    <span className="muted">
                      {" "}
                      · {doc.status} · {doc.chunk_count} passage{doc.chunk_count === 1 ? "" : "s"}
                    </span>
                  </li>
                ))}
              </ul>
              <div className="library-doc-detail" data-testid="library-doc-detail">
                {!selectedDocId ? <p className="muted">Select a document.</p> : null}
                {selectedDocId && !docDetail ? <p className="muted">Loading document…</p> : null}
                {docDetail ? (
                  <>
                    <h2>{String(docDetail.source_path || docDetail.document_id)}</h2>
                    <p className="muted">
                      Status {String(docDetail.status || "—")} · sha256{" "}
                      <code>{String(docDetail.source_sha256 || "—").slice(0, 16)}…</code>
                    </p>
                    <p className="muted">{chunks.length} passage{chunks.length === 1 ? "" : "s"} in this document.</p>
                    <ul className="event-snip">
                      {chunks.slice(0, 40).map((chunk, index) => (
                        <li key={String(chunk.chunk_id || index)}>
                          <strong>{String(chunk.section || chunk.chunk_id || `passage ${index + 1}`)}</strong>
                          {chunk.page_start != null ? (
                            <span className="muted">
                              {" "}
                              · p.{String(chunk.page_start)}
                              {chunk.page_end != null && chunk.page_end !== chunk.page_start
                                ? `–${String(chunk.page_end)}`
                                : ""}
                            </span>
                          ) : null}
                          {typeof chunk.text === "string" && chunk.text ? (
                            <p>{chunk.text.slice(0, 280)}{chunk.text.length > 280 ? "…" : ""}</p>
                          ) : (
                            <p className="muted">Text withheld by redistribution policy · fingerprint {String(chunk.text_sha256 || "—").slice(0, 12)}</p>
                          )}
                        </li>
                      ))}
                    </ul>
                    {chunks.length > 40 ? <p className="muted">Showing first 40 passages.</p> : null}
                  </>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      {tab === "evidence" ? (
        <div className="lab-surface" data-testid="library-evidence">
          <label htmlFor="library-program">Program evidence</label>
          <select
            id="library-program"
            value={selectedProgram}
            onChange={(event) => setSelectedProgram(event.target.value)}
            disabled={!programs || programs.length === 0}
          >
            {(programs || []).map((program) => (
              <option key={program.program_id} value={program.program_id}>
                {program.title} · {program.program_id}
              </option>
            ))}
          </select>
          {!selectedProgram ? <p className="muted">Pick a program to list evidence records.</p> : null}
          {selectedProgram && evidence === null ? <p className="muted">Loading evidence…</p> : null}
          {selectedProgram && evidence && evidence.length === 0 ? (
            <p className="muted">No program evidence records yet.</p>
          ) : null}
          {evidence && evidence.length > 0 ? (
            <ul className="event-snip">
              {evidence.map((item, index) => (
                <li key={String(item.evidence_id || index)}>
                  <code>{String(item.evidence_id || `evidence-${index}`)}</code>
                  <span className="muted">
                    {" "}
                    · {String(item.kind || item.status || "record")}
                    {item.source_ref ? ` · ${String(item.source_ref)}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}

      {tab === "artifacts" ? (
        <div className="lab-surface" data-testid="library-artifacts">
          <label htmlFor="artifact-run">Run</label>
          <select
            id="artifact-run"
            value={selectedRun}
            onChange={(event) => setSelectedRun(event.target.value)}
            disabled={!runs || runs.length === 0}
          >
            {(runs || []).map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} · {run.question || runLabel(run)}
              </option>
            ))}
          </select>
          {!selectedRun ? <p className="muted">Pick a run to list stored artifacts.</p> : null}
          {selectedRun && artifacts === null && !error ? <p className="muted">Loading artifacts…</p> : null}
          {selectedRun && artifacts && artifacts.length === 0 ? (
            <p className="muted">No stored artifacts for this run.</p>
          ) : null}
          {selectedRun && artifacts && artifacts.length > 0 ? (
            <ul className="event-snip">
              {artifacts.map((item) => (
                <li key={item.artifact_id}>
                  <a
                    href={`#/p/${encodeURIComponent(name)}/run/${encodeURIComponent(selectedRun)}/stored/${encodeURIComponent(item.artifact_id)}`}
                  >
                    {item.kind} · {item.artifact_id}
                  </a>
                  <span className="muted"> · {item.media_type}</span>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </section>
  )
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}
