

import type { RunEvent } from "./types"

export type StageTokenRow = {
  stage: string
  inputTokens: number
  outputTokens: number
  totalTokens: number
}

export type LiveOpsSummary = {
  subquestion: string | null
  queries: string[]
  sources: string[]
  blockers: string[]
  inputTokens: number
  outputTokens: number
  totalTokens: number
  spendUsd: string | null
  experimentNote: string | null
  latestDelivery: "live" | "replay" | null
  tokensByStage: StageTokenRow[]
}

export function summarizeLiveOps(events: RunEvent[]): LiveOpsSummary {
  const queries: string[] = []
  const sources: string[] = []
  const blockers: string[] = []
  let subquestion: string | null = null
  let inputTokens = 0
  let outputTokens = 0
  let totalTokens = 0
  let spendUsd: string | null = null
  let experimentNote: string | null = null
  let latestDelivery: "live" | "replay" | null = null
  const stageMap = new Map<string, StageTokenRow>()

  for (const event of events) {
    if (event.delivery === "live" || event.delivery === "replay") latestDelivery = event.delivery
    const ops = event.ops || {}
    if (typeof ops.subquestion === "string" && ops.subquestion) subquestion = ops.subquestion
    if (typeof ops.query === "string" && ops.query && !queries.includes(ops.query)) queries.push(ops.query)
    if (event.event_type === "source_retrieve" && typeof ops.query === "string" && ops.query) {
      const label = `${ops.query}${typeof ops.source_count === "number" ? ` (${ops.source_count})` : ""}`
      if (!sources.includes(label)) sources.push(label)
    }
    if (typeof ops.blocker === "string" && ops.blocker && !blockers.includes(ops.blocker)) blockers.push(ops.blocker)
    if (event.event_type === "refusal" || event.stop_category === "permission_denied") {
      const code = event.stop_code || "blocked"
      if (!blockers.includes(code)) blockers.push(code)
    }
    if (event.event_type === "approval" && event.status === "requested") {
      const label = `approval:${event.action_type || "pending"}`
      if (!blockers.includes(label)) blockers.push(label)
    }
    const tokens = event.tokens || {}
    const stageKey = event.stage || "unspecified"
    const stageRow = stageMap.get(stageKey) || { stage: stageKey, inputTokens: 0, outputTokens: 0, totalTokens: 0 }
    if (typeof tokens.input_tokens === "number") {
      inputTokens += tokens.input_tokens
      stageRow.inputTokens += tokens.input_tokens
    }
    if (typeof tokens.output_tokens === "number") {
      outputTokens += tokens.output_tokens
      stageRow.outputTokens += tokens.output_tokens
    }
    if (typeof tokens.total_tokens === "number") {
      totalTokens += tokens.total_tokens
      stageRow.totalTokens += tokens.total_tokens
    } else if (typeof tokens.input_tokens === "number" || typeof tokens.output_tokens === "number") {
      const add = (tokens.input_tokens || 0) + (tokens.output_tokens || 0)
      totalTokens += add
      stageRow.totalTokens += add
    }
    if (typeof ops.spend_usd === "string" && ops.spend_usd) spendUsd = ops.spend_usd
    if (typeof ops.input_tokens === "number" && !event.tokens) {
      inputTokens += ops.input_tokens
      stageRow.inputTokens += ops.input_tokens
    }
    if (typeof ops.output_tokens === "number" && !event.tokens) {
      outputTokens += ops.output_tokens
      stageRow.outputTokens += ops.output_tokens
    }
    if (typeof ops.total_tokens === "number" && !event.tokens) {
      totalTokens += ops.total_tokens
      stageRow.totalTokens += ops.total_tokens
    }
    if (stageRow.inputTokens || stageRow.outputTokens || stageRow.totalTokens) stageMap.set(stageKey, stageRow)

    if (event.event_type === "experiment_queue") {
      experimentNote =
        event.status === "blocked"
          ? "Experiment specs recorded but blocked (no live execution)."
          : "Experiment specs queued — not running from a static artifact."
    }
    if (event.event_type === "experiment_progress") {
      experimentNote = `Experiment progress: ${event.status || "updated"}`
    }
    if (event.event_type === "artifact" && !experimentNote) {
      experimentNote = "Stored artifacts are records, not proof an experiment is running."
    }
  }

  return {
    subquestion,
    queries: queries.slice(-8),
    sources: sources.slice(-8),
    blockers: blockers.slice(-6),
    inputTokens,
    outputTokens,
    totalTokens,
    spendUsd,
    experimentNote,
    latestDelivery,
    tokensByStage: [...stageMap.values()],
  }
}

export function deliveryBadge(delivery: "live" | "replay" | null | undefined): string {
  if (delivery === "live") return "live"
  if (delivery === "replay") return "replay"
  return "stored"
}
