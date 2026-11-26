import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
} from "react"
import { uploadCorpusFile, validatePickFile } from "./client"
import type { ComposerAttachment, ComposerSourceRef, SourceScope } from "./types"
import { DEFAULT_SOURCE_SCOPE } from "./types"
import { readResearchSourcePrefs } from "../sourcesPrefs"
import "./composer.css"

function mediaLabel(file: File): string {
  const ext = file.name.includes(".") ? file.name.split(".").pop()!.toLowerCase() : ""
  if (ext === "pdf") return "PDF"
  if (ext === "md") return "MD"
  if (ext === "txt") return "TXT"
  if (file.type === "application/pdf") return "PDF"
  if (file.type === "text/markdown") return "MD"
  return "TXT"
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`
}

function newLocalId(): string {
  return `loc-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
}

export type ComposerDraft = {
  text: string
  attachments: ComposerAttachment[]
  url: string
  doi: string
  sourceScope: SourceScope
}

export type ResearchComposerProps = {
  project: string
  draft: string
  onDraftChange: (value: string) => void
  costMode: string
  onCostModeChange: (value: string) => void
  pending: boolean
  onSubmit: (event: FormEvent, bundle: ComposerDraft) => void
  onComposeKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void
  formRef: RefObject<HTMLFormElement | null>
  onComposerError?: (message: string | null) => void
}

export function ResearchComposer({
  project,
  draft,
  onDraftChange,
  costMode,
  onCostModeChange,
  pending,
  onSubmit,
  onComposeKeyDown,
  formRef,
  onComposerError,
}: ResearchComposerProps) {
  const dropId = useId()
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [dragActive, setDragActive] = useState(false)
  const [attachments, setAttachments] = useState<ComposerAttachment[]>([])
  const [prefs, setPrefs] = useState(() => readResearchSourcePrefs())

  useEffect(() => {
    const refresh = () => setPrefs(readResearchSourcePrefs())
    window.addEventListener("storage", refresh)
    window.addEventListener("arc-research-source-prefs", refresh)
    return () => {
      window.removeEventListener("storage", refresh)
      window.removeEventListener("arc-research-source-prefs", refresh)
    }
  }, [])

  const sourceScope: SourceScope = {
    uploads: prefs.uploads,
    corpus: true,
    web: prefs.web,
  }

  const queueUpload = useCallback(
    async (file: File, localId: string) => {
      setAttachments((current) =>
        current.map((item) => (item.localId === localId ? { ...item, status: "uploading", error: undefined } : item)),
      )
      try {
        const result = await uploadCorpusFile(project, file)
        setAttachments((current) =>
          current.map((item) =>
            item.localId === localId
              ? {
                  ...item,
                  status: result.document.status === "indexed" ? "ready" : "error",
                  documentId: result.document.document_id,
                  sourcePath: result.document.source_path,
                  attachmentId: result.attachment.attachment_id,
                  error: result.document.error || undefined,
                }
              : item,
          ),
        )
      } catch (reason) {
        const message =
          reason && typeof reason === "object" && "message" in reason
            ? String((reason as { message: unknown }).message)
            : "Upload failed."
        setAttachments((current) =>
          current.map((item) => (item.localId === localId ? { ...item, status: "error", error: message } : item)),
        )
        onComposerError?.(message)
      }
    },
    [onComposerError, project],
  )

  const ingestFiles = useCallback(
    (files: FileList | File[]) => {
      if (!prefs.uploads) {
        onComposerError?.("Uploads are disabled in Settings → Research sources.")
        return
      }
      const list = [...files]
      if (!list.length) return
      onComposerError?.(null)
      const queued: ComposerAttachment[] = []
      for (const file of list) {
        const problem = validatePickFile(file)
        if (problem) {
          onComposerError?.(problem)
          continue
        }
        const localId = newLocalId()
        queued.push({
          localId,
          name: file.name,
          mediaType: mediaLabel(file),
          sizeBytes: file.size,
          status: "pending",
        })
        void queueUpload(file, localId)
      }
      if (queued.length) setAttachments((current) => [...current, ...queued])
    },
    [onComposerError, prefs.uploads, queueUpload],
  )

  function onDrop(event: DragEvent) {
    event.preventDefault()
    setDragActive(false)
    if (pending) return
    ingestFiles(event.dataTransfer.files)
  }

  function removeAttachment(localId: string) {
    setAttachments((current) => current.filter((item) => item.localId !== localId))
  }

  function buildBundle(): ComposerDraft {
    return {
      text: draft,
      attachments,
      url: "",
      doi: "",
      sourceScope: { ...sourceScope },
    }
  }

  function handleSubmit(event: FormEvent) {
    onSubmit(event, buildBundle())
  }

  return (
    <form className="chat-compose ingest-compose" ref={formRef as RefObject<HTMLFormElement>} onSubmit={handleSubmit}>
      <div className="composer-panel">
        {prefs.uploads ? (
          <AttachmentRow
            attachments={attachments}
            dragActive={dragActive}
            dropId={dropId}
            pending={pending}
            onDragEnter={() => setDragActive(true)}
            onDragLeave={() => setDragActive(false)}
            onDragOver={(event) => event.preventDefault()}
            onDrop={onDrop}
            onPick={() => fileInputRef.current?.click()}
            onRemove={removeAttachment}
          />
        ) : null}
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
          multiple
          hidden
          onChange={(event) => {
            if (event.target.files) ingestFiles(event.target.files)
            event.target.value = ""
          }}
        />
        <div className="composer-source-strip" aria-label="Active research sources">
          <span className="composer-source-chip" data-on="true" title="Local corpus is always available when indexed">
            Corpus
          </span>
          <span className="composer-source-chip" data-on={prefs.uploads ? "true" : "false"}>
            Uploads {prefs.uploads ? "on" : "off"}
          </span>
          <span className="composer-source-chip" data-on={prefs.web ? "true" : "false"}>
            Web {prefs.web ? "on" : "off"}
          </span>
          <a className="composer-source-settings" href={`#/p/${encodeURIComponent(project)}/settings`}>
            Configure
          </a>
        </div>
        <div className="composer-compose-grid">
          <div className="chat-compose-field">
            <label htmlFor="chat-draft" className="sr-only">
              Message
            </label>
            <textarea
              id="chat-draft"
              rows={3}
              value={draft}
              onChange={(event) => onDraftChange(event.target.value)}
              onKeyDown={onComposeKeyDown}
              placeholder="Describe the research question…"
              disabled={pending}
            />
            <p className="chat-compose-hint muted">
              Enter to send · Shift+Enter for newline
              {prefs.uploads ? " · Attachments index locally" : ""}
            </p>
          </div>
          <label htmlFor="chat-cost-mode" className="sr-only">
            Cost mode
          </label>
          <select
            id="chat-cost-mode"
            value={costMode}
            onChange={(event) => onCostModeChange(event.target.value)}
            disabled={pending}
          >
            <option value="economical">Economical</option>
            <option value="balanced">Balanced</option>
            <option value="high_rigor">High rigor</option>
          </select>
          <div className="actions">
            <button type="submit" disabled={pending || draft.trim() === ""}>
              {pending ? "Sending…" : "Send"}
            </button>
          </div>
        </div>
      </div>
    </form>
  )
}

function AttachmentRow(props: {
  attachments: ComposerAttachment[]
  dragActive: boolean
  dropId: string
  pending: boolean
  onDragEnter: () => void
  onDragLeave: () => void
  onDragOver: (event: DragEvent) => void
  onDrop: (event: DragEvent) => void
  onPick: () => void
  onRemove: (localId: string) => void
}) {
  return (
    <div className="composer-attachments" role="region" aria-label="Attached sources">
      <button
        type="button"
        id={props.dropId}
        className="composer-dropzone"
        data-active={props.dragActive ? "true" : undefined}
        disabled={props.pending}
        onClick={props.onPick}
        onDragEnter={props.onDragEnter}
        onDragLeave={props.onDragLeave}
        onDragOver={props.onDragOver}
        onDrop={props.onDrop}
      >
        Attach PDF / TXT / MD
      </button>
      {props.attachments.map((item) => (
        <span key={item.localId} className="composer-chip" data-status={item.status} title={item.error}>
          <span className="composer-chip-type">{item.mediaType}</span>
          <span className="composer-chip-name">{item.name}</span>
          <span className="composer-chip-meta">
            {formatSize(item.sizeBytes)} · {item.status}
          </span>
          <button type="button" aria-label={`Remove ${item.name}`} disabled={props.pending} onClick={() => props.onRemove(item.localId)}>
            ×
          </button>
        </span>
      ))}
    </div>
  )
}

export function composerSourceRefs(_bundle: ComposerDraft): ComposerSourceRef[] {
  
  return []
}

export function composerAttachmentMetadata(bundle: ComposerDraft): Record<string, unknown>[] {
  return bundle.attachments
    .filter((item) => item.status === "ready" && item.documentId)
    .map((item) => ({
      attachment_id: item.attachmentId,
      document_id: item.documentId,
      name: item.name,
      media_type: item.mediaType,
      size_bytes: item.sizeBytes,
      status: item.status,
      source_path: item.sourcePath,
    }))
}

export { DEFAULT_SOURCE_SCOPE }
