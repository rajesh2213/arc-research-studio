import { disconnect, currentToken } from "./session"
import { consumeSse, retryDelay } from "./sse"
import type {
  ApprovalDecision,
  AttemptEventBatch,
  AttemptOutputs,
  AttemptStatus,
  Capabilities,
  ChatMessageResponse,
  ConversationSummary,
  ConversationThread,
  HistoryRun,
  InterventionResponse,
  LineageBranch,
  LineageSnapshot,
  ProblemDraft,
  ProgramEvent,
  ProjectSummary,
  Providers,
  ResearchProgram,
  ResearchSeat,
  ResearchTask,
  RunEvent,
  RunStatus,
  SeatRole,
  ClaimEvidenceLink,
  ClaimHistoryResponse,
  ClaimProposeInput,
  ClaimProposeResponse,
  ClaimRelationship,
  ClaimsPage,
  ClaimVerificationView,
  ClaimVersion,
  EvidenceCreateInput,
  EvidenceCreateResponse,
  EvidenceLinkInput,
  EvidenceLinkResponse,
  EvidenceRow,
  FleetClaim,
  VerifyClaimInput,
  VerifyClaimResponse,
} from "./types"

export type ApiFailure = {
  status: number
  code: string
  message: string
  fields: string[]
}

let authFailure: (failure: ApiFailure) => void = () => {}

export function setAuthFailure(handler: (failure: ApiFailure) => void): void {
  authFailure = handler
}

export function researchBody(draft: ProblemDraft): { problem: Record<string, unknown>; execution?: { principal: string; decision: string; activities: string[] } } {
  const problem: Record<string, unknown> = {}
  const question = draft.question.trim()
  if (question) problem.question = question
  if (draft.entryMode) problem.entry_mode = draft.entryMode
  if (draft.costMode) problem.cost_mode = draft.costMode
  const objective = draft.objective.trim()
  const scope = draft.scope.trim()
  const domain = draft.domain.trim()
  if (objective) problem.objective = objective
  if (scope) problem.scope = scope
  if (domain) problem.domain = domain
  if (draft.investigation.length > 0) problem.investigation = [...draft.investigation]
  const assumptions = lines(draft.assumptions)
  const constraints = lines(draft.constraints)
  if (assumptions.length > 0) problem.assumptions = assumptions
  if (constraints.length > 0) problem.constraints = constraints
  const equations = lines(draft.equations)
  const predictions = lines(draft.predictions)
  const failureConditions = lines(draft.failureConditions)
  if (equations.length > 0 || predictions.length > 0 || failureConditions.length > 0) {
    problem.idea = {
      equations,
      predictions,
      failure_conditions: failureConditions,
    }
  }
  const gapLimitation = draft.gapLimitation.trim()
  const sources: { kind: string; value: string }[] = []
  const doi = draft.gapDoi.trim()
  const arxiv = draft.gapArxiv.trim()
  const gapUrl = draft.gapUrl.trim()
  if (doi) sources.push({ kind: "doi", value: doi })
  if (arxiv) sources.push({ kind: "arxiv", value: arxiv })
  if (gapUrl) sources.push({ kind: "url", value: gapUrl })
  if (gapLimitation || sources.length > 0) {
    const gap: Record<string, unknown> = { sources }
    if (gapLimitation) gap.claimed_limitation = gapLimitation
    problem.gap = gap
  }
  if (!draft.recordComputation) return { problem }
  return {
    problem,
    execution: { principal: "operator.local", decision: "approved", activities: ["computation"] },
  }
}

export async function listProjects(signal?: AbortSignal): Promise<ProjectSummary[]> {
  const body = await request<{ projects: ProjectSummary[] }>("/projects", { signal })
  return body.projects
}

export async function createProject(
  name: string,
  config: unknown | undefined,
  signal?: AbortSignal,
  profile?: "lab" | "invent-lab",
): Promise<ProjectSummary> {
  const payload: { name: string; config?: unknown; profile?: string } = { name }
  if (config !== undefined) payload.config = config
  if (profile) payload.profile = profile
  return request<ProjectSummary>("/projects", { method: "POST", body: JSON.stringify(payload), signal })
}

export async function openProject(name: string, signal?: AbortSignal): Promise<ProjectSummary> {
  return request<ProjectSummary>(`/projects/${encodeURIComponent(name)}`, { signal })
}

export async function projectCapabilities(name: string, signal?: AbortSignal): Promise<Capabilities> {
  return request<Capabilities>(`/projects/${encodeURIComponent(name)}/capabilities`, { signal })
}

export async function workspaceSettings(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/settings`, { signal })
}

export async function saveProvider(name: string, provider: string, body: Record<string, unknown>): Promise<Providers> {
  return request(`${projectPath(name)}/providers/${encodeURIComponent(provider)}`, { method: "PUT", body: JSON.stringify(body) })
}

export async function testProvider(name: string, provider: string): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/providers/${encodeURIComponent(provider)}/test`, { method: "POST", body: JSON.stringify({}) })
}

export async function saveRoute(name: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/routing`, { method: "PUT", body: JSON.stringify(body) })
}

export async function saveCapabilities(name: string, enabled: string[]): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/capabilities`, { method: "PUT", body: JSON.stringify({ enabled }) })
}

export async function saveLiteratureGrants(
  name: string,
  literatureSources: string[],
  actions: string[] = ["search", "fetch_metadata"],
): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/literature-grants`, {
    method: "PUT",
    body: JSON.stringify({ literature_sources: literatureSources, actions }),
  })
}

export async function scholarlySearch(
  name: string,
  query: string,
  limit = 5,
): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/scholarly`, {
    method: "POST",
    body: JSON.stringify({ query, limit }),
  })
}

export async function listCredentials(signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request("/credentials", { signal })
}

export async function storeCredential(reference: string, secret: string, replace: boolean): Promise<Record<string, unknown>> {
  return request("/credentials", { method: "POST", body: JSON.stringify({ reference, secret, replace }) })
}

export async function deleteCredential(reference: string): Promise<Record<string, unknown>> {
  return request(`/credentials/${encodeURIComponent(reference)}`, { method: "DELETE" })
}

export async function listCorpus(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/corpus`, { signal })
}

export async function getCorpusDocument(
  name: string,
  documentId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/corpus/${encodeURIComponent(documentId)}`, { signal })
}

export async function searchCorpus(
  name: string,
  query: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const q = new URLSearchParams({ q: query })
  return request(`${projectPath(name)}/corpus?${q.toString()}`, { signal })
}

export async function registerCorpus(name: string, path: string): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/corpus`, { method: "POST", body: JSON.stringify({ path }) })
}

export async function removeCorpus(name: string, documentId: string): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/corpus/${encodeURIComponent(documentId)}`, { method: "DELETE" })
}

export async function projectProviders(name: string, signal?: AbortSignal): Promise<Providers> {
  return request<Providers>(`/projects/${encodeURIComponent(name)}/providers`, { signal })
}

export async function projectRuns(name: string, signal?: AbortSignal): Promise<RunStatus[]> {
  const body = await request<{ runs: RunStatus[] }>(`/projects/${encodeURIComponent(name)}/runs`, { signal })
  return body.runs
}

export async function projectHistory(name: string, signal?: AbortSignal): Promise<HistoryRun[]> {
  const body = await request<{ runs: HistoryRun[] }>(`/projects/${encodeURIComponent(name)}/runs?scope=history`, { signal })
  return body.runs
}

export async function startRun(name: string, draft: ProblemDraft, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(`/projects/${encodeURIComponent(name)}/runs`, {
    method: "POST",
    body: JSON.stringify(researchBody(draft)),
    signal,
  })
}

function programPath(name: string, programId?: string): string {
  const base = `/projects/${encodeURIComponent(name)}/programs`
  return programId ? `${base}/${encodeURIComponent(programId)}` : base
}

function taskPath(name: string, programId: string, taskId?: string): string {
  const base = `${programPath(name, programId)}/tasks`
  return taskId ? `${base}/${encodeURIComponent(taskId)}` : base
}

function seatPath(name: string, programId: string, seatId?: string): string {
  const base = `${programPath(name, programId)}/seats`
  return seatId ? `${base}/${encodeURIComponent(seatId)}` : base
}

function attemptPath(name: string, programId: string, taskId: string, attemptId?: string): string {
  const base = `${taskPath(name, programId, taskId)}/attempts`
  return attemptId ? `${base}/${encodeURIComponent(attemptId)}` : base
}

export async function listPrograms(name: string, signal?: AbortSignal): Promise<ResearchProgram[]> {
  const body = await request<{ programs: ResearchProgram[] }>(programPath(name), { signal })
  return Array.isArray(body.programs) ? body.programs : []
}

export async function getProgram(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<ResearchProgram> {
  const body = await request<{ program: ResearchProgram }>(programPath(name, programId), { signal })
  return body.program
}

export async function listTasks(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<ResearchTask[]> {
  const body = await request<{ tasks: ResearchTask[] }>(taskPath(name, programId), { signal })
  return Array.isArray(body.tasks) ? body.tasks : []
}

export async function getTask(
  name: string,
  programId: string,
  taskId: string,
  signal?: AbortSignal,
): Promise<ResearchTask> {
  const body = await request<{ task: ResearchTask }>(taskPath(name, programId, taskId), { signal })
  return body.task
}

export async function listSeats(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<ResearchSeat[]> {
  const body = await request<{ seats: ResearchSeat[] }>(
    `${seatPath(name, programId)}?include_busy=1`,
    { signal },
  )
  return Array.isArray(body.seats) ? body.seats : []
}

export async function getSeat(
  name: string,
  programId: string,
  seatId: string,
  signal?: AbortSignal,
): Promise<ResearchSeat> {
  const body = await request<{ seat: ResearchSeat }>(
    `${seatPath(name, programId, seatId)}?include_busy=1`,
    { signal },
  )
  return body.seat
}

export async function createSeat(
  name: string,
  programId: string,
  payload: {
    role: SeatRole | string
    mandate: string
    title?: string
    status?: "draft" | "active"
    metadata?: Record<string, unknown>
  },
  signal?: AbortSignal,
): Promise<ResearchSeat> {
  
  const title =
    typeof payload.title === "string" && payload.title.trim() !== ""
      ? payload.title.trim()
      : `${String(payload.role).replace(/_/g, " ")} seat`
  const body = await request<{ seat: ResearchSeat }>(seatPath(name, programId), {
    method: "POST",
    body: JSON.stringify({
      role: payload.role,
      mandate: payload.mandate,
      title,
      status: payload.status ?? "active",
      metadata: payload.metadata,
    }),
    signal,
  })
  return body.seat
}

export async function assignTaskToSeat(
  name: string,
  programId: string,
  taskId: string,
  seatId: string,
  signal?: AbortSignal,
): Promise<{ task: ResearchTask; seat?: ResearchSeat }> {
  return request(`${taskPath(name, programId, taskId)}/assign`, {
    method: "POST",
    body: JSON.stringify({ seat_id: seatId }),
    signal,
  })
}

export async function createSeatTask(
  name: string,
  programId: string,
  seatId: string,
  payload: {
    title: string
    instructions?: string
    description?: string
    status?: string
  },
  signal?: AbortSignal,
): Promise<ResearchTask> {
  const body = await request<{ task: ResearchTask }>(`${seatPath(name, programId, seatId)}/tasks`, {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  })
  return body.task
}

function claimPath(name: string, programId: string, suffix = ""): string {
  return `${programPath(name, programId)}/claims${suffix}`
}

function programEvidencePath(name: string, programId: string, evidenceId?: string): string {
  const base = `${programPath(name, programId)}/evidence`
  return evidenceId ? `${base}/${encodeURIComponent(evidenceId)}` : base
}

function claimQuery(params: Record<string, string | number | undefined | null>): string {
  const parts: string[] = []
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      parts.push(`${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`)
    }
  }
  return parts.length > 0 ? `?${parts.join("&")}` : ""
}

type F4WriteOptions = { idempotencyKey?: string; signal?: AbortSignal }

function f4Post<T>(path: string, body: unknown, options?: F4WriteOptions): Promise<T> {
  return request<T>(path, {
    method: "POST",
    body: JSON.stringify(body),
    signal: options?.signal,
    idempotencyKey: options?.idempotencyKey,
  })
}

export async function listClaims(
  name: string,
  programId: string,
  filters?: { status?: string; cursor?: string | null; limit?: number | null },
  signal?: AbortSignal,
): Promise<ClaimsPage> {
  const query = claimQuery({
    status: filters?.status,
    cursor: filters?.cursor,
    limit: filters?.limit,
  })
  return request<ClaimsPage>(`${claimPath(name, programId)}${query}`, { signal })
}

export async function getClaim(
  name: string,
  programId: string,
  claimId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; claim: FleetClaim; claim_version: ClaimVersion | null }> {
  return request(`${claimPath(name, programId)}/${encodeURIComponent(claimId)}`, { signal })
}

export async function listClaimVersions(
  name: string,
  programId: string,
  claimId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; claim_id: string; versions: ClaimVersion[] }> {
  const body = await request<{ project: string; program_id: string; claim_id: string; versions: ClaimVersion[] }>(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/versions`,
    { signal },
  )
  return { ...body, versions: Array.isArray(body.versions) ? body.versions : [] }
}

export async function getClaimVersion(
  name: string,
  programId: string,
  claimId: string,
  claimVersionId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; claim_id: string; claim_version: ClaimVersion }> {
  return request(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/versions/${encodeURIComponent(claimVersionId)}`,
    { signal },
  )
}

export async function getClaimHistory(
  name: string,
  programId: string,
  claimId: string,
  filters?: { cursor?: number | string | null; limit?: number | null },
  signal?: AbortSignal,
): Promise<ClaimHistoryResponse> {
  const query = claimQuery({
    cursor: filters?.cursor,
    limit: filters?.limit,
  })
  const body = await request<ClaimHistoryResponse>(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/history${query}`,
    { signal },
  )
  return {
    ...body,
    events: Array.isArray(body.events) ? body.events : [],
    results: Array.isArray(body.results) ? body.results : [],
    decisions: Array.isArray(body.decisions) ? body.decisions : [],
  }
}

export async function listClaimRelationships(
  name: string,
  programId: string,
  claimId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; claim_id: string; relationships: ClaimRelationship[] }> {
  const body = await request<{
    project: string
    program_id: string
    claim_id: string
    relationships: ClaimRelationship[]
  }>(`${claimPath(name, programId)}/${encodeURIComponent(claimId)}/relationships`, { signal })
  return { ...body, relationships: Array.isArray(body.relationships) ? body.relationships : [] }
}

export async function proposeClaim(
  name: string,
  programId: string,
  payload: ClaimProposeInput,
  options?: F4WriteOptions,
): Promise<ClaimProposeResponse> {
  return f4Post<ClaimProposeResponse>(claimPath(name, programId), payload, {
    idempotencyKey: options?.idempotencyKey ?? payload.idempotency_key,
    signal: options?.signal,
  })
}

export async function listClaimEvidenceLinks(
  name: string,
  programId: string,
  claimId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; claim_id: string; evidence: ClaimEvidenceLink[] }> {
  const body = await request<{
    project: string
    program_id: string
    claim_id: string
    evidence: ClaimEvidenceLink[]
  }>(`${claimPath(name, programId)}/${encodeURIComponent(claimId)}/evidence`, { signal })
  return { ...body, evidence: Array.isArray(body.evidence) ? body.evidence : [] }
}

export async function linkClaimEvidence(
  name: string,
  programId: string,
  claimId: string,
  payload: EvidenceLinkInput,
  options?: F4WriteOptions,
): Promise<EvidenceLinkResponse> {
  return f4Post<EvidenceLinkResponse>(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/evidence`,
    payload,
    {
      idempotencyKey: options?.idempotencyKey ?? payload.idempotency_key,
      signal: options?.signal,
    },
  )
}

export async function createProgramEvidence(
  name: string,
  programId: string,
  payload: EvidenceCreateInput,
  options?: F4WriteOptions,
): Promise<EvidenceCreateResponse> {
  return f4Post<EvidenceCreateResponse>(programEvidencePath(name, programId), payload, {
    idempotencyKey: options?.idempotencyKey ?? payload.idempotency_key,
    signal: options?.signal,
  })
}

export async function getEvidence(
  name: string,
  programId: string,
  evidenceId: string,
  signal?: AbortSignal,
): Promise<{ project: string; program_id: string; evidence: EvidenceRow }> {
  return request(programEvidencePath(name, programId, evidenceId), { signal })
}

export async function requestClaimVerification(
  name: string,
  programId: string,
  claimId: string,
  payload: VerifyClaimInput,
  options?: F4WriteOptions,
): Promise<VerifyClaimResponse> {
  return f4Post<VerifyClaimResponse>(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/verify`,
    payload,
    {
      idempotencyKey: options?.idempotencyKey ?? payload.idempotency_key,
      signal: options?.signal,
    },
  )
}

export async function getClaimVerification(
  name: string,
  programId: string,
  claimId: string,
  signal?: AbortSignal,
): Promise<ClaimVerificationView> {
  return request<ClaimVerificationView>(
    `${claimPath(name, programId)}/${encodeURIComponent(claimId)}/verification`,
    { signal },
  )
}

export async function listProgramEvents(
  name: string,
  programId: string,
  cursor?: number | null,
  signal?: AbortSignal,
): Promise<{ events: ProgramEvent[]; next_cursor: number; has_more: boolean }> {
  const query = cursor != null && cursor > 0 ? `?cursor=${encodeURIComponent(String(cursor))}` : ""
  const body = await request<{
    events: ProgramEvent[]
    next_cursor: number
    has_more: boolean
  }>(`${programPath(name, programId)}/events${query}`, { signal })
  return {
    events: Array.isArray(body.events) ? body.events : [],
    next_cursor: typeof body.next_cursor === "number" ? body.next_cursor : 0,
    has_more: Boolean(body.has_more),
  }
}

function architectPath(name: string, programId: string, suffix = ""): string {
  return `${programPath(name, programId)}/architect${suffix}`
}

export async function getArchitect(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSession> {
  return request(architectPath(name, programId), { signal })
}

export async function enableArchitect(
  name: string,
  programId: string,
  payload: { mandate: string; title?: string },
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSession> {
  return request(architectPath(name, programId, "/enable"), {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  })
}

export async function listArchitectPlans(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectPlan[]> {
  const body = await request<{ plans: import("./types").ArchitectPlan[] }>(
    architectPath(name, programId, "/plans"),
    { signal },
  )
  return Array.isArray(body.plans) ? body.plans : []
}

export async function proposeArchitectPlan(
  name: string,
  programId: string,
  payload: {
    summary: string
    seat_intents: import("./types").ArchitectSeatIntent[]
    coordination_pattern?: string
    revision_of?: string
  },
  signal?: AbortSignal,
): Promise<import("./types").ArchitectPlan> {
  return request(architectPath(name, programId, "/plans"), {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  })
}

export async function updateArchitectPlan(
  name: string,
  programId: string,
  planId: string,
  payload: {
    summary?: string
    seat_intents?: import("./types").ArchitectSeatIntent[]
    coordination_pattern?: string
  },
  signal?: AbortSignal,
): Promise<import("./types").ArchitectPlan> {
  return request(architectPath(name, programId, `/plans/${encodeURIComponent(planId)}`), {
    method: "PATCH",
    body: JSON.stringify(payload),
    signal,
  })
}

export async function approveArchitectPlan(
  name: string,
  programId: string,
  planId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectPlan> {
  return request(architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/approve`), {
    method: "POST",
    body: JSON.stringify({}),
    signal,
  })
}

export async function rejectArchitectPlan(
  name: string,
  programId: string,
  planId: string,
  reason?: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectPlan> {
  return request(architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/reject`), {
    method: "POST",
    body: JSON.stringify(reason ? { reason } : {}),
    signal,
  })
}

export async function armArchitect(
  name: string,
  programId: string,
  payload?: { plan_id?: string; start_attempts?: boolean },
  signal?: AbortSignal,
): Promise<import("./types").ArchitectArmResult> {
  return request(architectPath(name, programId, "/arm"), {
    method: "POST",
    body: JSON.stringify(payload || {}),
    signal,
  })
}

export async function disarmArchitect(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSession> {
  return request(architectPath(name, programId, "/disarm"), {
    method: "POST",
    body: JSON.stringify({}),
    signal,
  })
}

export async function terminateArchitect(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSession> {
  return request(architectPath(name, programId, "/terminate"), {
    method: "POST",
    body: JSON.stringify({}),
    signal,
  })
}

export async function listArchitectSynthesis(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSynthesis[]> {
  const body = await request<{ synthesis: import("./types").ArchitectSynthesis[] }>(
    architectPath(name, programId, "/synthesis"),
    { signal },
  )
  return Array.isArray(body.synthesis) ? body.synthesis : []
}

export async function prepareArchitectFleet(
  name: string,
  programId: string,
  planId: string,
  payload: { fleet_idempotency_key: string; actor?: string },
  signal?: AbortSignal,
): Promise<{
  plan_id: string
  prepared: Array<Record<string, unknown>>
  failed: Array<Record<string, unknown>>
  prepared_count: number
  failed_count: number
  partial: boolean
  all_prepared: boolean
  note?: string
}> {
  return request(
    architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/prepare-fleet`),
    {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Idempotency-Key": payload.fleet_idempotency_key },
      signal,
    },
  )
}

export async function authorizeFleetRun(
  name: string,
  programId: string,
  planId: string,
  payload: { fleet_idempotency_key: string; actor?: string; problem?: Record<string, unknown>; execution?: Record<string, unknown> },
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(
    architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/authorize-fleet-run`),
    {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Idempotency-Key": payload.fleet_idempotency_key },
      signal,
    },
  )
}

export async function fetchFleetGraph(
  name: string,
  programId: string,
  planId: string,
  signal?: AbortSignal,
): Promise<import("./fleet/viz").FleetGraph> {
  return request(
    architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/fleet-graph`),
    { signal },
  )
}

export async function saveBudgets(
  name: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/settings/budgets`, {
    method: "PUT",
    body: JSON.stringify(body),
    signal,
  })
}

export async function getBudgetSettings(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/settings/budgets`, { signal })
}

export async function uploadCorpusDocument(
  name: string,
  file: File,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const form = new FormData()
  form.append("file", file, file.name)
  return request<Record<string, unknown>>(`${projectPath(name)}/corpus/upload`, {
    method: "POST",
    body: form,
    signal,
  })
}

export async function refreshArchitectExecutionResults(
  name: string,
  programId: string,
  planId: string,
  payload: { force?: boolean } = {},
  signal?: AbortSignal,
): Promise<import("./types").ArchitectSynthesis> {
  return request(
    architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/execution-results`),
    {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    },
  )
}

export async function listArchitectPlanAttempts(
  name: string,
  programId: string,
  planId: string,
  signal?: AbortSignal,
): Promise<AttemptStatus[]> {
  const body = await request<{ attempts: AttemptStatus[] }>(
    architectPath(name, programId, `/plans/${encodeURIComponent(planId)}/attempts`),
    { signal },
  )
  return Array.isArray(body.attempts) ? body.attempts : []
}

export async function issueAttemptGrant(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  payload: { idempotency_key: string; plan_id?: string; seat_id?: string } = {
    idempotency_key: `grant-${attemptId}`,
  },
  signal?: AbortSignal,
): Promise<{ grant_id: string; status?: string }> {
  return request(
    `${attemptPath(name, programId, taskId, attemptId)}/grants`,
    {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Idempotency-Key": payload.idempotency_key },
      signal,
    },
  )
}

export async function listAttempts(
  name: string,
  programId: string,
  taskId: string,
  signal?: AbortSignal,
): Promise<AttemptStatus[]> {
  const body = await request<{ attempts: AttemptStatus[] }>(
    attemptPath(name, programId, taskId),
    { signal },
  )
  return Array.isArray(body.attempts) ? body.attempts : []
}

export async function createAttempt(
  name: string,
  programId: string,
  taskId: string,
  payload: { start?: boolean; execution_kind?: string; metadata?: Record<string, unknown> } = {},
  signal?: AbortSignal,
): Promise<AttemptStatus> {
  const body = await request<{ attempt: AttemptStatus }>(attemptPath(name, programId, taskId), {
    method: "POST",
    body: JSON.stringify({
      execution_kind: payload.execution_kind ?? "research_run",
      start: payload.start ?? false,
      metadata: payload.metadata,
    }),
    signal,
  })
  return body.attempt
}

export async function startAttempt(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  payload: { grant_id: string; problem?: Record<string, unknown>; idempotency_key?: string },
  signal?: AbortSignal,
): Promise<AttemptStatus> {
  if (!payload?.grant_id) {
    throw {
      status: 0,
      code: "execution_grant_required",
      message: "Attempt start requires grant_id",
      fields: ["grant_id"],
    } satisfies ApiFailure
  }
  const body = await request<{ attempt: AttemptStatus }>(
    `${attemptPath(name, programId, taskId, attemptId)}/start`,
    {
      method: "POST",
      body: JSON.stringify({
        grant_id: payload.grant_id,
        problem: payload.problem,
        idempotency_key: payload.idempotency_key,
      }),
      signal,
    },
  )
  return body.attempt
}

export async function getAttempt(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  signal?: AbortSignal,
): Promise<AttemptStatus> {
  const body = await request<{ attempt: AttemptStatus }>(
    attemptPath(name, programId, taskId, attemptId),
    { signal },
  )
  return body.attempt
}

export async function cancelAttempt(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  signal?: AbortSignal,
): Promise<AttemptStatus> {
  const body = await request<{ attempt: AttemptStatus }>(
    `${attemptPath(name, programId, taskId, attemptId)}/cancel`,
    { method: "POST", body: "{}", signal },
  )
  return body.attempt
}

export async function retryAttempt(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  start = true,
  signal?: AbortSignal,
): Promise<AttemptStatus> {
  const body = await request<{ attempt: AttemptStatus }>(
    `${attemptPath(name, programId, taskId, attemptId)}/retry`,
    { method: "POST", body: JSON.stringify({ start }), signal },
  )
  return body.attempt
}

export async function listAttemptEvents(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  cursor?: string | null,
  signal?: AbortSignal,
): Promise<AttemptEventBatch> {
  const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : ""
  return request<AttemptEventBatch>(
    `${attemptPath(name, programId, taskId, attemptId)}/events${query}`,
    { signal },
  )
}

export async function getAttemptOutputs(
  name: string,
  programId: string,
  taskId: string,
  attemptId: string,
  signal?: AbortSignal,
): Promise<AttemptOutputs> {
  return request<AttemptOutputs>(
    `${attemptPath(name, programId, taskId, attemptId)}/outputs`,
    { signal },
  )
}

export async function listConversations(name: string, signal?: AbortSignal): Promise<ConversationSummary[]> {
  const body = await request<{ conversations: ConversationSummary[] }>(`${projectPath(name)}/conversations`, { signal })
  return body.conversations
}

export async function createConversation(name: string, title?: string, signal?: AbortSignal): Promise<ConversationThread> {
  const payload: { title?: string } = {}
  if (title) payload.title = title
  const body = await request<{ conversation: ConversationThread }>(`${projectPath(name)}/conversations`, {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  })
  return body.conversation
}

export async function getConversation(name: string, conversationId: string, signal?: AbortSignal): Promise<ConversationThread> {
  const body = await request<{ conversation: ConversationThread }>(
    `${projectPath(name)}/conversations/${encodeURIComponent(conversationId)}`,
    { signal },
  )
  return body.conversation
}

export async function deleteConversation(
  name: string,
  conversationId: string,
  signal?: AbortSignal,
): Promise<{ deleted: string }> {
  return request<{ deleted: string }>(
    `${projectPath(name)}/conversations/${encodeURIComponent(conversationId)}`,
    { method: "DELETE", signal },
  )
}

export async function bindConversationProgram(
  name: string,
  conversationId: string,
  programId: string,
  signal?: AbortSignal,
): Promise<ConversationThread> {
  const body = await request<{ conversation: ConversationThread }>(
    `${projectPath(name)}/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      body: JSON.stringify({ program_id: programId }),
      signal,
    },
  )
  return body.conversation
}

export async function postConversationMessage(
  name: string,
  conversationId: string,
  text: string,
  options?: {
    start_run?: boolean
    entry_mode?: string
    domain?: string
    cost_mode?: string
    program_id?: string
    plan_id?: string
    idempotency_key?: string
  },
  signal?: AbortSignal,
): Promise<ChatMessageResponse> {
  return request<ChatMessageResponse>(
    `${projectPath(name)}/conversations/${encodeURIComponent(conversationId)}/messages`,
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
        idempotency_key: options?.idempotency_key || undefined,
      }),
      signal,
    },
  )
}



export async function listHypotheses(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ hypotheses?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/hypotheses`,
    { signal },
  )
  return Array.isArray(body.hypotheses) ? body.hypotheses : []
}

export async function getHypothesis(
  name: string,
  programId: string,
  hypothesisId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ hypothesis?: Record<string, unknown> }>(
    `${programPath(name, programId)}/hypotheses/${encodeURIComponent(hypothesisId)}`,
    { signal },
  )
  return body.hypothesis || body
}

export async function listReconciliation(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ decisions?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/reconciliation`,
    { signal },
  )
  return Array.isArray(body.decisions) ? body.decisions : []
}

export async function listStrategies(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ strategies?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/strategies`,
    { signal },
  )
  return Array.isArray(body.strategies) ? body.strategies : []
}

export async function listWorkstreams(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ workstreams?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/workstreams`,
    { signal },
  )
  return Array.isArray(body.workstreams) ? body.workstreams : []
}

export async function getWorkstream(
  name: string,
  programId: string,
  workstreamId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ workstream?: Record<string, unknown> }>(
    `${programPath(name, programId)}/workstreams/${encodeURIComponent(workstreamId)}`,
    { signal },
  )
  return body.workstream || body
}

export async function listExperiments(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ experiments?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/experiments`,
    { signal },
  )
  return Array.isArray(body.experiments) ? body.experiments : []
}

export async function getExperiment(
  name: string,
  programId: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ experiment?: Record<string, unknown> }>(
    `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}`,
    { signal },
  )
  return body.experiment || body
}

export async function listExperimentDesigns(
  name: string,
  programId: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{
    designs?: Record<string, unknown>[]
    design_versions?: Record<string, unknown>[]
  }>(
    `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}/designs`,
    { signal },
  )
  if (Array.isArray(body.design_versions)) return body.design_versions
  return Array.isArray(body.designs) ? body.designs : []
}

export async function getExperimentDesign(
  name: string,
  programId: string,
  experimentId: string,
  designVersionId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ design?: Record<string, unknown>; design_version?: Record<string, unknown> }>(
    `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}/designs/${encodeURIComponent(designVersionId)}`,
    { signal },
  )
  return body.design_version || body.design || body
}

export async function listExperimentObservations(
  name: string,
  programId: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ observations?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}/observations`,
    { signal },
  )
  return Array.isArray(body.observations) ? body.observations : []
}

export async function listMeasurementCaptures(
  name: string,
  programId: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ captures?: Record<string, unknown>[]; measurement_captures?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/experiments/${encodeURIComponent(experimentId)}/measurement-captures`,
    { signal },
  )
  if (Array.isArray(body.measurement_captures)) return body.measurement_captures
  return Array.isArray(body.captures) ? body.captures : []
}

export async function getMeasurementCaptureCapabilities(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(
    `${programPath(name, programId)}/measurement-capture/capabilities`,
    { signal },
  )
}

export async function listProgramEvidence(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ evidence?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/evidence`,
    { signal },
  )
  return Array.isArray(body.evidence) ? body.evidence : []
}

export async function getProgramEvidence(
  name: string,
  programId: string,
  evidenceId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ evidence?: Record<string, unknown> }>(
    `${programPath(name, programId)}/evidence/${encodeURIComponent(evidenceId)}`,
    { signal },
  )
  return body.evidence || body
}

export async function listSyntheses(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ syntheses?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/syntheses`,
    { signal },
  )
  return Array.isArray(body.syntheses) ? body.syntheses : []
}

export async function getSynthesis(
  name: string,
  programId: string,
  synthesisId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ synthesis?: Record<string, unknown> }>(
    `${programPath(name, programId)}/syntheses/${encodeURIComponent(synthesisId)}`,
    { signal },
  )
  return body.synthesis || body
}

export async function listEvaluations(
  name: string,
  programId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const body = await request<{ evaluations?: Record<string, unknown>[] }>(
    `${programPath(name, programId)}/evaluations`,
    { signal },
  )
  return Array.isArray(body.evaluations) ? body.evaluations : []
}

export async function getEvaluation(
  name: string,
  programId: string,
  evaluationId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const body = await request<{ evaluation?: Record<string, unknown> }>(
    `${programPath(name, programId)}/evaluations/${encodeURIComponent(evaluationId)}`,
    { signal },
  )
  return body.evaluation || body
}

export async function runStatus(name: string, runId: string, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(runPath(name, runId), { signal })
}

export async function cancelRun(name: string, runId: string, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(`${runPath(name, runId)}/cancel`, { method: "POST", body: "{}", signal })
}

export async function pauseRun(name: string, runId: string, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(`${runPath(name, runId)}/pause`, { method: "POST", body: "{}", signal })
}

export async function resumeRun(name: string, runId: string, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(`${runPath(name, runId)}/resume`, { method: "POST", body: "{}", signal })
}

export async function approveRun(name: string, runId: string, decision: ApprovalDecision, signal?: AbortSignal): Promise<RunStatus> {
  return request<RunStatus>(`${runPath(name, runId)}/approvals`, { method: "POST", body: JSON.stringify(decision), signal })
}

export async function applyIntervention(
  name: string,
  body: {
    intent: string
    run_id: string
    note?: string
    payload?: Record<string, unknown>
    conversation_id?: string
    pause_first?: boolean
  },
  signal?: AbortSignal,
): Promise<InterventionResponse> {
  return request<InterventionResponse>(`${projectPath(name)}/interventions`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function listBranches(name: string, signal?: AbortSignal): Promise<LineageBranch[]> {
  const body = await request<{ branches: LineageBranch[] }>(`${projectPath(name)}/branches`, { signal })
  return Array.isArray(body.branches) ? body.branches : []
}

export async function getLineage(name: string, signal?: AbortSignal): Promise<LineageSnapshot> {
  return request<LineageSnapshot>(`${projectPath(name)}/lineage`, { signal })
}

export async function fetchLabShell(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/lab`, { signal })
}

export async function fetchLabDemo(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/lab/demo`, { signal })
}

export async function labResim(
  name: string,
  body: { acceleration?: number; value?: number; run_id?: string },
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/lab/resim`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchLabSessionLive(
  name: string,
  runId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/session/live`, { signal })
}

export async function fetchLabSessionReport(
  name: string,
  runId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/session/report`, { signal })
}

export async function advanceLabSession(
  name: string,
  runId: string,
  body: {
    approve_step?: boolean
    skip_step?: boolean
    step_id?: string
    tweak_intent?: string
    tweak_payload?: Record<string, unknown>
    max_steps?: number
    pause?: boolean
    abandon?: boolean
    drain_jobs?: boolean
    reconcile_only?: boolean
  } = {},
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/session/advance`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchLabSessionJobs(
  name: string,
  runId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/session/jobs`, { signal })
}

export async function killLabSessionJob(
  name: string,
  runId: string,
  jobId: string,
  body: { reason?: string } = {},
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/session/jobs/${encodeURIComponent(jobId)}/kill`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchLabCoverage(name: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${projectPath(name)}/lab/coverage`, { signal })
}

export async function proposeLabPlan(
  name: string,
  runId: string,
  body: { prompt: string; domains?: string[]; persist?: boolean },
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/lab-plan/propose`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function approveExecution(
  name: string,
  runId: string,
  body: {
    approved_by?: string
    domains?: string[]
    experiment_budget?: number
    start_session?: boolean
    step_approval?: boolean
    proposal_id?: string
    allow_invented_code?: boolean
    invent_and_run_enabled?: boolean
    preferred_sandbox_worker?: "fake" | "docker"
    allow_adaptive_revise?: boolean
    allow_l3?: boolean
    max_wall_s?: number
    max_cpus?: number
    max_memory_mb?: number
    max_egress?: string
    max_spend_usd?: number
  } = {},
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/approve-execution`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchLabPlanProposal(
  name: string,
  runId: string,
  proposalId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return request(
    `${runPath(name, runId)}/lab-plan/proposals/${encodeURIComponent(proposalId)}`,
    { signal },
  )
}

export async function runArtifacts(name: string, runId: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  const body = await request<{ artifacts: Record<string, unknown> }>(`${runPath(name, runId)}/artifacts`, { signal })
  return body.artifacts
}

export async function runArtifact(name: string, runId: string, artifactType: string, artifactId: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/artifacts/${encodeURIComponent(artifactType)}/${encodeURIComponent(artifactId)}`, { signal })
}

export async function listStoredArtifacts(name: string, runId: string, signal?: AbortSignal): Promise<{ artifact_id: string; kind: string; media_type: string }[]> {
  const body = await request<{ artifacts: { artifact_id: string; kind: string; media_type: string }[] }>(`${runPath(name, runId)}/stored`, { signal })
  return Array.isArray(body.artifacts) ? body.artifacts : []
}

export async function storedArtifact(name: string, runId: string, artifactId: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  return request(`${runPath(name, runId)}/stored/${encodeURIComponent(artifactId)}`, { signal })
}

export async function researchReport(name: string, runId: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  const body = await request<{ report: Record<string, unknown> }>(`${runPath(name, runId)}/report`, { signal })
  return body.report
}

export async function runQuestion(name: string, runId: string, signal?: AbortSignal): Promise<string | null> {
  const body = await request<{ stored: { question?: unknown } | null }>(`${runPath(name, runId)}/report`, { signal })
  const question = body.stored?.question
  return typeof question === "string" ? question : null
}

export async function followRunEvents(args: {
  project: string
  runId: string
  signal: AbortSignal
  cursor: () => string | null
  onEvent: (event: RunEvent) => void
  onCaughtUp: () => void
  onReplayUnavailable: (failure: ApiFailure) => void
  onConnection: (state: "connected" | "reconnecting" | "closed") => void
}): Promise<void> {
  const path = `${runPath(args.project, args.runId)}/events/stream`
  const seen = new Set<string>()
  let lastSequence = -1
  const deliver = (event: RunEvent) => {
    if (seen.has(event.event_id) || event.sequence < lastSequence) return
    seen.add(event.event_id)
    lastSequence = Math.max(lastSequence, event.sequence)
    args.onEvent(event)
  }
  let attempt = 0
  while (!args.signal.aborted) {
    const headers = new Headers()
    const cursor = args.cursor()
    if (cursor) headers.set("Last-Event-ID", cursor)
    let response: Response
    try {
      response = await authorizedFetch(path, { headers, signal: args.signal, accept: "text/event-stream" })
    } catch (error) {
      if (isAbort(error) || args.signal.aborted) return
      const failure = asApiFailure(error)
      if (failure.code === "replay_unavailable") {
        args.onReplayUnavailable(failure)
        return
      }
      if (failure.code === "token_expired" || failure.code === "token_invalid" || failure.code === "token_required") return
      if (failure.code === "unknown_project" || failure.code === "unknown_route") {
        args.onConnection("closed")
        return
      }
      args.onConnection("reconnecting")
      await wait(retryDelay(attempt), args.signal)
      attempt += 1
      continue
    }
    attempt = 0
    args.onConnection("connected")
    let outcome: "done" | "retry" | "replay"
    try {
      outcome = await readEventStream(response, args.signal, deliver, args.onCaughtUp, args.onReplayUnavailable)
    } catch (error) {
      if (isAbort(error) || args.signal.aborted) return
      outcome = "retry"
    }
    if (outcome === "done" || outcome === "replay" || args.signal.aborted) {
      args.onConnection("closed")
      return
    }
    args.onConnection("reconnecting")
    await wait(retryDelay(attempt), args.signal)
    attempt += 1
  }
}

async function readEventStream(
  response: Response,
  signal: AbortSignal,
  onEvent: (event: RunEvent) => void,
  onCaughtUp: () => void,
  onReplayUnavailable: (failure: ApiFailure) => void,
): Promise<"done" | "retry" | "replay"> {
  const reader = response.body?.getReader()
  if (!reader) return "retry"
  const decoder = new TextDecoder()
  let buffer = ""
  let caughtUp = false
  while (!signal.aborted) {
    const chunk = await reader.read()
    if (chunk.done) break
    buffer += decoder.decode(chunk.value, { stream: true })
    const consumed = consumeSse(buffer)
    buffer = consumed.rest
    for (const frame of consumed.frames) {
      if (frame.comment?.includes("caught-up")) caughtUp = true
      if (!frame.data) continue
      const parsed = parseJson(frame.data)
      if (frame.event === "replay_unavailable") {
        onReplayUnavailable(failure(409, "replay_unavailable", "that event is outside the retained history for this run", []))
        return "replay"
      }
      const event = asRunEvent(parsed)
      if (event) onEvent(event)
    }
  }
  if (caughtUp) {
    onCaughtUp()
    return "done"
  }
  return signal.aborted ? "done" : "retry"
}

function asRunEvent(value: unknown): RunEvent | null {
  if (!value || typeof value !== "object") return null
  const record = value as Record<string, unknown>
  if (typeof record.event_id !== "string" || typeof record.sequence !== "number" || typeof record.event_type !== "string") return null
  const artifacts = Array.isArray(record.artifacts)
    ? record.artifacts.filter((item): item is { artifact_id: string | null; digest: string | null } => !!item && typeof item === "object")
    : []
  const event: RunEvent = {
    event_id: record.event_id,
    sequence: record.sequence,
    event_type: record.event_type,
    status: typeof record.status === "string" ? record.status : null,
    stage: typeof record.stage === "string" ? record.stage : null,
    operation: typeof record.operation === "string" ? record.operation : null,
    created_at: typeof record.created_at === "string" ? record.created_at : null,
    stop_code: typeof record.stop_code === "string" ? record.stop_code : null,
    stop_category: typeof record.stop_category === "string" ? record.stop_category : null,
    artifacts,
  }
  if (record.delivery === "live" || record.delivery === "replay") event.delivery = record.delivery
  if (record.ops && typeof record.ops === "object") event.ops = record.ops as RunEvent["ops"]
  if (record.tokens && typeof record.tokens === "object") event.tokens = record.tokens as RunEvent["tokens"]
  if (record.budget && typeof record.budget === "object") event.budget = record.budget as RunEvent["budget"]
  if (typeof record.action_id === "string") event.action_id = record.action_id
  if (typeof record.action_type === "string") event.action_type = record.action_type
  if (typeof record.decision_id === "string") event.decision_id = record.decision_id
  return event
}

function projectPath(name: string): string {
  return `/projects/${encodeURIComponent(name)}`
}

function runPath(name: string, runId: string): string {
  return `/projects/${encodeURIComponent(name)}/runs/${encodeURIComponent(runId)}`
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      clearTimeout(timer)
      signal.removeEventListener("abort", finish)
      resolve()
    }
    const timer = setTimeout(finish, ms)
    signal.addEventListener("abort", finish)
  })
}

export async function health(signal?: AbortSignal): Promise<{ status: string; bind: string }> {
  return request("/health", { signal })
}

type ArcRequestInit = RequestInit & { accept?: string; idempotencyKey?: string }

export async function request<T>(path: string, init: ArcRequestInit = {}): Promise<T> {
  const response = await authorizedFetch(path, init)
  const text = await response.text()
  return (text ? parseJson(text) : null) as T
}

async function authorizedFetch(path: string, init: ArcRequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  headers.set("Accept", init.accept ?? "application/json")
  const method = (init.method ?? "GET").toUpperCase()
  const token = currentToken()
  if (token) headers.set("Authorization", `Bearer ${token}`)
  if (token && (method === "POST" || method === "PUT" || method === "PATCH" || method === "DELETE")) {
    headers.set("X-ARC-CSRF", token)
  }
  if (init.idempotencyKey) headers.set("Idempotency-Key", init.idempotencyKey)
  if (init.body !== undefined && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json")
  }
  let response: Response
  try {
    response = await fetch(path, { ...init, method, headers })
  } catch (error) {
    if (isAbort(error)) throw error
    throw failure(0, "unavailable", "The local ARC process is not responding.", [])
  }
  if (!response.ok) {
    const text = await response.text()
    const error = readFailure(response.status, text ? parseJson(text) : null)
    if (error.code === "token_expired" || error.code === "token_invalid" || error.code === "token_required") {
      disconnect()
      authFailure(error)
    }
    throw error
  }
  return response
}

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError"
}

function asApiFailure(error: unknown): ApiFailure {
  if (error && typeof error === "object" && "code" in error && "message" in error) return error as ApiFailure
  return failure(0, "unavailable", "The local ARC process is not responding.", [])
}

function lines(value: string): string[] {
  return value
    .split(/\r?\n/)
    .map((item) => item.trim())
    .filter((item) => item.length > 0)
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text) as unknown
  } catch {
    return null
  }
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
