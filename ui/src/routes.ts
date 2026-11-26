import { buildLabRunHref, readFleetContextFromHash } from "./labBridge"

export function chatHref(project: string, conversationId?: string): string {
  if (conversationId) {
    return `#/p/${encodeURIComponent(project)}/chat/${encodeURIComponent(conversationId)}`
  }
  return `#/p/${encodeURIComponent(project)}/chat`
}

export function labHref(project: string, runId: string, conversationId?: string): string {
  const ctx = readFleetContextFromHash()
  if (conversationId) ctx.conversationId = conversationId
  return buildLabRunHref(project, runId, ctx)
}

export function parseHashQuery(): URLSearchParams {
  const raw = location.hash.replace(/^#/, "") || "/"
  const queryIndex = raw.indexOf("?")
  if (queryIndex < 0) return new URLSearchParams()
  return new URLSearchParams(raw.slice(queryIndex + 1))
}