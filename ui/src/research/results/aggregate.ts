import type { ArchitectPlan, ArchitectSynthesis, FleetClaim, ResearchProgram } from "../../types"
import { dedupeExecutionResultsSyntheses } from "./dedupe"
import type {
  ProgramResultsAggregate,
  ResultsContribution,
  ResultsFinding,
  ResultsMeasurementRow,
} from "./types"

type LooseRecord = Record<string, unknown>

function str(value: unknown): string {
  return typeof value === "string" && value.trim() ? value.trim() : ""
}

function strArray(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .filter((item): item is string => typeof item === "string" && item.trim() !== "")
    .map((item) => item.trim())
}

export type AggregateProgramResultsInput = {
  programId: string
  program: ResearchProgram | null
  plans: ArchitectPlan[]
  strategies: LooseRecord[]
  hypotheses: LooseRecord[]
  experiments: LooseRecord[]
  measurementCaptures: ResultsMeasurementRow[]
  evidence: LooseRecord[]
  syntheses: ArchitectSynthesis[]
  evaluations: LooseRecord[]
  claims: FleetClaim[]
  reconciliation: LooseRecord[]
  attemptsById: Map<string, LooseRecord>
}

export function aggregateProgramResults(input: AggregateProgramResultsInput): ProgramResultsAggregate {
  const objective = str(input.program?.objective) || str(input.program?.title) || "Objective not recorded."
  const approach = buildApproach(input)
  const executionSyn = dedupeExecutionResultsSyntheses(
    input.syntheses.filter((s) => (s.draft_phase || "plan_setup") === "execution_results"),
    (row) => row.synthesis_id,
  )
  const planSetupSyn = input.syntheses.filter((s) => (s.draft_phase || "plan_setup") === "plan_setup")

  const keyFindings = buildKeyFindings(input.claims, executionSyn, input.evaluations)
  const supportingEvidence = buildSupporting(input.claims, input.evidence)
  const contradictingEvidence = buildContradicting(input.claims, executionSyn, input.evaluations)
  const contributions = buildContributions(executionSyn, input.attemptsById)
  const failuresVisible = buildFailures(executionSyn, input.experiments, input.evaluations)

  const limitations = buildLimitations(executionSyn, planSetupSyn, input.evaluations)
  const unresolvedQuestions = buildUnresolved(input.hypotheses, input.reconciliation, executionSyn)
  const suggestedNext = buildSuggested(input.reconciliation, input.hypotheses, input.strategies)

  const verifiedClaimCount = input.claims.filter((c) => c.status === "Verified").length
  const pendingVerificationCount = input.claims.filter((c) => c.status === "Verification pending").length
  const refutedCount = input.claims.filter((c) => c.status === "Refuted").length
  const contestedCount = input.claims.filter((c) => c.status === "Contested").length

  return {
    programId: input.programId,
    objective,
    approach,
    keyFindings,
    supportingEvidence,
    contradictingEvidence,
    contributions,
    experiments: input.experiments.map((row) => ({
      experimentId: str(row.experiment_id) || "unknown",
      status: str(row.status) || "unknown",
      hypothesisRef: str(row.hypothesis_id) || str(row.hypothesis_version_id) || undefined,
      provenance: "deterministic_evaluation",
    })),
    measurements: input.measurementCaptures,
    limitations,
    unresolvedQuestions,
    suggestedNext,
    verification: {
      verifiedClaimCount,
      pendingVerificationCount,
      refutedCount,
      contestedCount,
      displayedVerifiedUx: false,
      note:
        "F4 Verified applies only to claims that completed independent verification. "
        + "Architect synthesis, evaluation success, and operational Attempt completion never imply Verified.",
    },
    failuresVisible,
  }
}

function buildApproach(input: AggregateProgramResultsInput): string {
  const executed = input.plans.filter((p) => p.status === "executed")
  const approved = input.plans.filter((p) => p.status === "approved")
  const strategy = input.strategies[0]
  const parts: string[] = []
  if (strategy) {
    const title = str(strategy.title) || str(strategy.strategy_id)
    if (title) parts.push(`Strategy ${title}`)
    const notes = str(strategy.rationale) || str(strategy.summary)
    if (notes) parts.push(notes)
  }
  if (executed.length > 0) {
    const pattern = executed.map((p) => p.coordination_pattern).filter(Boolean).join(", ")
    parts.push(
      `Armed plan(s): ${executed.map((p) => p.plan_id).join(", ")}`
        + (pattern ? ` · coordination ${pattern}` : ""),
    )
  } else if (approved.length > 0) {
    parts.push(`Approved but not yet armed: ${approved.map((p) => p.plan_id).join(", ")}`)
  } else if (input.plans.length > 0) {
    parts.push("Architect plan(s) proposed — approval and arm remain operator actions.")
  } else {
    parts.push("No Architect plan persisted yet.")
  }
  return parts.join(" ") || "Approach not documented."
}

function buildKeyFindings(
  claims: FleetClaim[],
  executionSyn: ArchitectSynthesis[],
  evaluations: LooseRecord[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const claim of claims) {
    if (claim.status === "Verified") {
      rows.push({
        id: claim.claim_id,
        text: claim.head_version?.statement || claim.claim_id,
        provenance: "independently_verified",
        tone: "support",
        refs: [claim.claim_id],
      })
    } else if (claim.status === "Supported") {
      rows.push({
        id: claim.claim_id,
        text: claim.head_version?.statement || claim.claim_id,
        provenance: "agent_reported",
        tone: "support",
        refs: [claim.claim_id],
      })
    }
  }
  for (const syn of executionSyn) {
    rows.push({
      id: syn.synthesis_id,
      text: syn.summary,
      provenance: "coordinator_synthesis",
      tone: syn.fleet_outcome?.includes("no_success") || syn.fleet_outcome?.includes("failed") ? "failure" : "neutral",
      refs: [syn.synthesis_id, ...(syn.plan_id ? [syn.plan_id] : [])],
    })
  }
  for (const ev of evaluations) {
    const assessment = str(ev.scientific_assessment) || str(ev.assessment)
    if (!assessment) continue
    rows.push({
      id: str(ev.evaluation_id) || `eval-${rows.length}`,
      text: assessment,
      provenance: "deterministic_evaluation",
      tone: "neutral",
      refs: [str(ev.evaluation_id)].filter(Boolean),
    })
  }
  return rows
}

function buildSupporting(claims: FleetClaim[], evidence: LooseRecord[]): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const claim of claims) {
    if (claim.status === "Supported" || claim.status === "Verified") {
      rows.push({
        id: `support-${claim.claim_id}`,
        text: claim.head_version?.statement || claim.claim_id,
        provenance: claim.status === "Verified" ? "independently_verified" : "agent_reported",
        tone: "support",
        refs: claim.evidence_ids,
      })
    }
  }
  for (const row of evidence) {
    const polarity = str(row.polarity_default) || str(row.polarity)
    if (polarity && polarity.toLowerCase() === "contradict") continue
    const statement = str(row.statement) || str(row.summary)
    if (!statement) continue
    rows.push({
      id: str(row.evidence_id) || `evid-${rows.length}`,
      text: statement,
      provenance: "agent_reported",
      tone: "support",
      refs: [str(row.evidence_id)].filter(Boolean),
    })
  }
  return rows
}

function buildContradicting(
  claims: FleetClaim[],
  executionSyn: ArchitectSynthesis[],
  evaluations: LooseRecord[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const claim of claims) {
    if (claim.status === "Refuted" || claim.status === "Contested") {
      rows.push({
        id: claim.claim_id,
        text: claim.head_version?.statement || claim.claim_id,
        provenance: "deterministic_evaluation",
        tone: "contradict",
        refs: [claim.claim_id],
      })
    }
  }
  for (const syn of executionSyn) {
    for (const line of syn.contradictions || []) {
      if (typeof line !== "string" || !line.trim()) continue
      rows.push({
        id: `${syn.synthesis_id}:contradiction:${rows.length}`,
        text: line,
        provenance: "coordinator_synthesis",
        tone: "contradict",
        refs: [syn.synthesis_id],
      })
    }
  }
  for (const ev of evaluations) {
    if (str(ev.scientific_assessment).toLowerCase().includes("contradict")) {
      rows.push({
        id: str(ev.evaluation_id) || `eval-contra-${rows.length}`,
        text: str(ev.scientific_assessment) || str(ev.assessment),
        provenance: "deterministic_evaluation",
        tone: "contradict",
        refs: [str(ev.evaluation_id)].filter(Boolean),
      })
    }
  }
  return rows
}

function buildContributions(
  executionSyn: ArchitectSynthesis[],
  attemptsById: Map<string, LooseRecord>,
): ResultsContribution[] {
  const rows: ResultsContribution[] = []
  for (const syn of executionSyn) {
    const seatOutcomes = Array.isArray(syn.seat_outcomes) ? syn.seat_outcomes : []
    for (const raw of seatOutcomes) {
      if (!raw || typeof raw !== "object") continue
      const seat = raw as LooseRecord
      const attemptId = str(seat.attempt_id)
      const attempt = attemptId ? attemptsById.get(attemptId) : undefined
      const status = str(seat.attempt_status) || str(attempt?.status) || "unknown"
      const error = seat.error as LooseRecord | undefined
      const errMsg = error ? str(error.message) || str(error.stop_reason) : ""
      const failed = status === "failed" || status === "cancelled" || status === "interrupted"
      const summary = failed && errMsg
        ? `${str(seat.title) || str(seat.role) || "Seat"}: ${status} — ${errMsg}`
        : `${str(seat.title) || str(seat.role) || "Seat"}: ${status}`
      rows.push({
        seatId: str(seat.seat_id) || undefined,
        title: str(seat.title) || undefined,
        role: str(seat.role) || undefined,
        attemptId,
        attemptStatus: status,
        summary,
        provenance: "agent_reported",
        failed,
      })
    }
  }
  return rows
}

function buildFailures(
  executionSyn: ArchitectSynthesis[],
  experiments: LooseRecord[],
  evaluations: LooseRecord[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const syn of executionSyn) {
    if (syn.fleet_outcome && /no_success|failed|partial/i.test(syn.fleet_outcome)) {
      rows.push({
        id: `${syn.synthesis_id}:fleet`,
        text: `Fleet outcome: ${syn.fleet_outcome}. ${syn.summary}`,
        provenance: "coordinator_synthesis",
        tone: "failure",
        refs: [syn.synthesis_id],
      })
    }
  }
  for (const exp of experiments) {
    const status = str(exp.status)
    if (status === "failed" || status === "cancelled") {
      rows.push({
        id: str(exp.experiment_id) || `exp-fail-${rows.length}`,
        text: `Experiment ${str(exp.experiment_id)} ended ${status}.`,
        provenance: "operator_observations",
        tone: "failure",
      })
    }
  }
  for (const ev of evaluations) {
    const op = str(ev.operational_status) || str(ev.status)
    if (op === "failed") {
      rows.push({
        id: str(ev.evaluation_id) || `eval-fail-${rows.length}`,
        text: `Evaluation ${str(ev.evaluation_id)} operational status failed.`,
        provenance: "deterministic_evaluation",
        tone: "failure",
      })
    }
  }
  return rows
}

function buildLimitations(
  executionSyn: ArchitectSynthesis[],
  planSetupSyn: ArchitectSynthesis[],
  evaluations: LooseRecord[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const syn of [...executionSyn, ...planSetupSyn]) {
    if (syn.uncertainty?.trim()) {
      rows.push({
        id: `${syn.synthesis_id}:uncertainty`,
        text: syn.uncertainty,
        provenance: "coordinator_synthesis",
        tone: "neutral",
      })
    }
  }
  for (const ev of evaluations) {
    const limitations = strArray(ev.limitations)
    for (const line of limitations) {
      rows.push({
        id: `${str(ev.evaluation_id)}:lim:${rows.length}`,
        text: line,
        provenance: "deterministic_evaluation",
        tone: "neutral",
      })
    }
  }
  return rows
}

function buildUnresolved(
  hypotheses: LooseRecord[],
  reconciliation: LooseRecord[],
  executionSyn: ArchitectSynthesis[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const hyp of hypotheses) {
    for (const cond of strArray(hyp.failure_conditions)) {
      rows.push({
        id: `${str(hyp.hypothesis_id)}:fc:${rows.length}`,
        text: cond,
        provenance: "agent_reported",
        tone: "neutral",
        refs: [str(hyp.hypothesis_id)].filter(Boolean),
      })
    }
  }
  for (const rec of reconciliation) {
    const open = str(rec.open_question) || str(rec.question)
    if (open) {
      rows.push({
        id: str(rec.reconciliation_id) || `rec-${rows.length}`,
        text: open,
        provenance: "operator_observations",
        tone: "neutral",
      })
    }
  }
  for (const syn of executionSyn) {
    if (/require|unresolved|not.*claim/i.test(syn.summary)) {
      rows.push({
        id: `${syn.synthesis_id}:open`,
        text: syn.summary,
        provenance: "coordinator_synthesis",
        tone: "neutral",
      })
    }
  }
  return rows
}

function buildSuggested(
  reconciliation: LooseRecord[],
  hypotheses: LooseRecord[],
  strategies: LooseRecord[],
): ResultsFinding[] {
  const rows: ResultsFinding[] = []
  for (const rec of reconciliation) {
    const next = str(rec.proposed_next) || str(rec.next_step)
    if (next) {
      rows.push({
        id: str(rec.reconciliation_id) || `next-${rows.length}`,
        text: next,
        provenance: "operator_observations",
        tone: "neutral",
      })
    }
  }
  for (const hyp of hypotheses) {
    const method = str(hyp.proposed_method)
    if (method) {
      rows.push({
        id: `${str(hyp.hypothesis_id)}:method`,
        text: method,
        provenance: "agent_reported",
        tone: "neutral",
      })
    }
  }
  for (const strat of strategies) {
    const follow = str(strat.follow_up) || str(strat.next_investigation)
    if (follow) {
      rows.push({
        id: str(strat.strategy_id) || `strat-${rows.length}`,
        text: follow,
        provenance: "operator_observations",
        tone: "neutral",
      })
    }
  }
  return rows
}