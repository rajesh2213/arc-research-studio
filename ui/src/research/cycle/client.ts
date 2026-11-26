import { currentToken, disconnect } from "../../session"
import type { ApiFailure } from "../../api"
import type { ExperimentCyclePayload, ProgramCyclePayload } from "./types"

async function authorizedGet(path: string, signal?: AbortSignal): Promise<Response> {
  const headers = new Headers({ Accept: "application/json" })
  const token = currentToken()
  if (token) {
    headers.set("Authorization", `Bearer ${token}`)
    headers.set("X-ARC-CSRF", token)
  }
  let response: Response
  try {
    response = await fetch(path, { method: "GET", headers, signal })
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
      const fields = Array.isArray(error.fields)
        ? error.fields.filter((item): item is string => typeof item === "string")
        : []
      return failure(status, error.code, error.message, fields)
    }
  }
  return failure(status, "internal_error", "The local API could not complete the request.", [])
}

function failure(status: number, code: string, message: string, fields: string[]): ApiFailure {
  return { status, code, message, fields }
}

function programPath(name: string, programId: string): string {
  return `/projects/${encodeURIComponent(name)}/programs/${encodeURIComponent(programId)}`
}

export async function fetchProgramResearchCycle(
  name: string,
  programId: string,
  options?: { experimentId?: string; limit?: number; signal?: AbortSignal },
): Promise<ProgramCyclePayload> {
  const params = new URLSearchParams()
  if (options?.experimentId) params.set("experiment_id", options.experimentId)
  if (options?.limit) params.set("limit", String(options.limit))
  const query = params.toString()
  const path = `${programPath(name, programId)}/research-cycle${query ? `?${query}` : ""}`
  const response = await authorizedGet(path, options?.signal)
  const text = await response.text()
  return text ? (JSON.parse(text) as ProgramCyclePayload) : {}
}

export async function fetchExperimentResearchCycle(
  name: string,
  programId: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<ExperimentCyclePayload> {
  const path = `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}/cycle`
  const response = await authorizedGet(path, signal)
  const text = await response.text()
  return text ? (JSON.parse(text) as ExperimentCyclePayload) : {}
}