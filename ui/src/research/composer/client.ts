import { currentToken, disconnect } from "../../session"
import type { ApiFailure } from "../../api"

const ACCEPTED = new Set(["application/pdf", "text/plain", "text/markdown"])
const ACCEPTED_EXT = new Set([".pdf", ".txt", ".md"])
const MAX_BYTES = 32 * 1024 * 1024

export function validatePickFile(file: File): string | null {
  const ext = file.name.includes(".") ? `.${file.name.split(".").pop()!.toLowerCase()}` : ""
  if (!ACCEPTED_EXT.has(ext) && !ACCEPTED.has(file.type)) {
    return "Only PDF, TXT, and MD files are supported."
  }
  if (file.size > MAX_BYTES) {
    return "Each file must be 32 MiB or smaller."
  }
  if (file.size === 0) {
    return "The file is empty."
  }
  return null
}

export type CorpusUploadResult = {
  project: string
  document: {
    document_id: string
    source_path: string
    status: string
    outcome: string
    chunk_count: number
    source_sha256: string | null
    error: string | null
  }
  attachment: {
    attachment_id: string
    document_id: string
    name: string
    media_type: string
    size_bytes: number
    status: string
    source_path: string
    outcome: string
    error: string | null
  }
}

export async function uploadCorpusFile(
  project: string,
  file: File,
  signal?: AbortSignal,
): Promise<CorpusUploadResult> {
  const problem = validatePickFile(file)
  if (problem) throw failure(400, "invalid_upload", problem, [])
  const form = new FormData()
  form.append("file", file, file.name)
  form.append("title", file.name.replace(/\.[^.]+$/, "").slice(0, 300))
  const response = await authorizedMultipart(
    `/projects/${encodeURIComponent(project)}/corpus/upload`,
    form,
    signal,
  )
  const text = await response.text()
  const parsed = text ? JSON.parse(text) : null
  if (!parsed || typeof parsed !== "object") {
    throw failure(502, "invalid_response", "Upload response was not JSON.", [])
  }
  return parsed as CorpusUploadResult
}

export type ComposerMessageOptions = {
  start_run?: boolean
  entry_mode?: string
  domain?: string
  cost_mode?: string
  program_id?: string
  plan_id?: string
  attachments?: Record<string, unknown>[]
  source_refs?: Record<string, unknown>[]
  source_scope?: Record<string, boolean>
}

export async function postComposerMessage(
  project: string,
  conversationId: string,
  text: string,
  options?: ComposerMessageOptions,
  signal?: AbortSignal,
): Promise<unknown> {
  const response = await authorizedJson(
    `/projects/${encodeURIComponent(project)}/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "POST",
      body: JSON.stringify({
        text,
        start_run: options?.start_run ?? true,
        entry_mode: options?.entry_mode || undefined,
        domain: options?.domain || undefined,
        cost_mode: options?.cost_mode || undefined,
        program_id: options?.program_id || undefined,
        plan_id: options?.plan_id || undefined,
        attachments: options?.attachments,
        source_refs: options?.source_refs,
        source_scope: options?.source_scope,
      }),
      signal,
    },
  )
  const textBody = await response.text()
  return textBody ? JSON.parse(textBody) : null
}

async function authorizedMultipart(path: string, body: FormData, signal?: AbortSignal): Promise<Response> {
  const headers = new Headers()
  const token = currentToken()
  if (token) headers.set("Authorization", `Bearer ${token}`)
  if (token) headers.set("X-ARC-CSRF", token)
  let response: Response
  try {
    response = await fetch(path, { method: "POST", headers, body, signal })
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error
    throw failure(0, "unavailable", "The local ARC process is not responding.", [])
  }
  return ensureOk(response)
}

async function authorizedJson(path: string, init: RequestInit): Promise<Response> {
  const headers = new Headers(init.headers)
  headers.set("Accept", "application/json")
  headers.set("Content-Type", "application/json")
  const token = currentToken()
  if (token) headers.set("Authorization", `Bearer ${token}`)
  if (token) headers.set("X-ARC-CSRF", token)
  let response: Response
  try {
    response = await fetch(path, { ...init, headers })
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error
    throw failure(0, "unavailable", "The local ARC process is not responding.", [])
  }
  return ensureOk(response)
}

async function ensureOk(response: Response): Promise<Response> {
  if (response.ok) return response
  const text = await response.text()
  let parsed: unknown = null
  try {
    parsed = text ? JSON.parse(text) : null
  } catch {
    parsed = null
  }
  const err = readFailure(response.status, parsed)
  if (err.code === "token_expired" || err.code === "token_invalid" || err.code === "token_required") {
    disconnect()
  }
  throw err
}

function readFailure(status: number, parsed: unknown): ApiFailure {
  if (parsed && typeof parsed === "object" && "error" in parsed) {
    const error = (parsed as { error?: { code?: unknown; message?: unknown; fields?: unknown } }).error
    if (error && typeof error.code === "string" && typeof error.message === "string") {
      const fields = Array.isArray(error.fields) ? error.fields.filter((item): item is string => typeof item === "string") : []
      return failure(status, error.code, error.message, fields)
    }
  }
  return failure(status, "internal_error", "The local API could not complete the request.", [])
}

function failure(status: number, code: string, message: string, fields: string[]): ApiFailure {
  return { status, code, message, fields }
}

export function validateHttpUrlClient(url: string): string | null {
  const text = url.trim()
  if (!text) return null
  try {
    const parsed = new URL(text)
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "Only http and https URLs are allowed."
    }
    const host = parsed.hostname.toLowerCase()
    if (host === "localhost" || host === "127.0.0.1" || host === "::1" || host.endsWith(".localhost")) {
      return "Localhost URLs are not allowed."
    }
    return null
  } catch {
    return "Enter a valid URL."
  }
}

export function normalizeDoiClient(raw: string): string | null {
  const text = raw.trim()
  if (!text) return null
  const stripped = text.replace(/^https?:\/\/(dx\.)?doi\.org\//i, "")
  const match = /10\.\d{4,9}\/[-._;()/:A-Z0-9]+/i.exec(stripped)
  return match ? match[0].toLowerCase().replace(/\.$/, "") : null
}