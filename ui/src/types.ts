export type ProjectSummary = {
  name: string
  fingerprint: string
  schema_version: number
  profile?: string
  invent_and_run_enabled?: boolean
}

export type RunStatus = {
  run_id: string
  state: string
  lifecycle: string | null
  stage: string | null
  stop_reason: string | null
  checkpoint_id: string | null
  recoverable: boolean
  recovery_error: string | null
}

export type HistoryRun = RunStatus & {
  question: string
  created_at: string | null
  updated_at: string | null
}

export type RunEvent = {
  event_id: string
  sequence: number
  event_type: string
  status: string | null
  stage: string | null
  operation: string | null
  created_at: string | null
  stop_code: string | null
  stop_category: string | null
  artifacts: { artifact_id: string | null; digest: string | null }[]
  delivery?: "live" | "replay"
  ops?: {
    query?: string
    subquestion?: string
    hypothesis_id?: string
    blocker?: string
    tool?: string
    detail?: string
    role?: string
    spend_usd?: string
    hit_count?: number
    source_count?: number
    span_count?: number
    spec_count?: number
    input_tokens?: number
    output_tokens?: number
    total_tokens?: number
    execution_implied?: boolean
  }
  tokens?: {
    input_tokens?: number
    output_tokens?: number
    total_tokens?: number
  }
  budget?: {
    resource?: string
    amount?: number
    limit?: number
    remaining?: number
    reservation_id?: string
  }
  action_id?: string
  action_type?: string
  decision_id?: string
}

export type ApprovalDecision = {
  action_id: string
  action_type: string
  decision: "approved" | "rejected"
  decision_id: string
}

export type CapabilityManifest = {
  id: string
  version: string
  title: string
  capability_class: string
}

export type Capabilities = {
  project: string
  enabled: string[]
  manifests: CapabilityManifest[]
}

export type ProviderSetting = {
  name: string
  kind: string
  locality: string
  credential: string | null
}

export type Providers = {
  project: string
  providers: ProviderSetting[]
}

export type Activity = "literature" | "computation" | "method_development"

export type ConversationSummary = {
  conversation_id: string
  title: string
  created_at: string | null
  updated_at: string | null
  active_run_id: string | null
  message_count: number
}

export type ConversationMessage = {
  message_id: string
  role: "user" | "assistant" | "system"
  text: string
  created_at: string
  metadata?: Record<string, unknown>
}

export type ConversationThread = {
  conversation_id: string
  title: string
  created_at: string
  updated_at: string
  active_run_id: string | null
  messages: ConversationMessage[]
  program_id?: string | null
  resource_refs?: Record<string, unknown>
}

export type ChatArchitectPayload = {
  operation_id?: string
  intent?: Record<string, unknown>
  plan_id?: string | null
  status?: string
  proposal?: Record<string, unknown> | null
  objective?: Record<string, unknown> | null
  resource_refs?: Record<string, unknown>
}

export type ChatMessageResponse = {
  project: string
  conversation: ConversationThread
  user_message: ConversationMessage
  assistant_message: ConversationMessage
  reply: string
  formalisation: Record<string, unknown> | null
  abstentions: { field?: string; code?: string; message?: string }[]
  can_start_run: boolean
  run: RunStatus | null
  problem: Record<string, unknown> | null
  intervention?: Record<string, unknown> | null
  branch?: LineageBranch | null
  c1?: ChatArchitectPayload | null
}

export type LineageBranch = {
  branch_id: string
  parent_id: string | null
  run_id: string | null
  label: string
  created_at: string
  status: string
  supersedes?: string | null
}

export type LineageSnapshot = {
  project: string
  branches: LineageBranch[]
  nodes: Record<string, unknown>[]
  interventions: Record<string, unknown>[]
}

export type InterventionResponse = {
  project: string
  intervention: Record<string, unknown>
  branch: LineageBranch | null
  parent_branch: LineageBranch | null
  run: RunStatus | null
  explanation: string
}

export type AttemptStatus = {
  kind: string
  schema_version: number
  attempt_id: string
  program_id: string
  task_id: string
  
  seat_id?: string | null
  workspace: string
  status: string
  execution_kind: string
  placement: string
  runtime_execution_id: string | null
  run_id: string | null
  lab_session_id: string | null
  retry_of: string | null
  attempt_number: number
  error: { code: string; message: string; runtime_lifecycle?: string; stop_reason?: string } | null
  output_refs: { kind: string; ref: string; run_id?: string }[]
  metadata: Record<string, unknown>
  created_at: string
  updated_at: string
  started_at: string | null
  finished_at: string | null
}

export type AttemptRef = {
  programId: string
  taskId: string
  attemptId: string
}


export type SeatRole = "researcher" | "theorist" | "builder" | "analyst" | "red_team" | "verifier"

export type ArchitectSession = {
  kind?: string
  program_id: string
  architect_seat_id?: string | null
  enabled: boolean
  armed: boolean
  approval_required_for_plan?: boolean
  active_plan_id?: string | null
  round: number
  max_rounds?: number
  termination_reason?: string | null
  seat?: {
    seat_id?: string
    role?: string
    title?: string
    mandate?: string
    status?: string
  } | null
  updated_at?: string | null
}

export type ArchitectSeatIntent = {
  role: SeatRole | string
  title: string
  mandate: string
  task_title?: string
  task_instructions?: string
  declared_deliverables?: string[]
}

export type ArchitectPlan = {
  plan_id: string
  program_id: string
  coordination_pattern: string
  status: "proposed" | "approved" | "rejected" | "superseded" | "executed" | string
  round?: number
  summary: string
  seat_intents: ArchitectSeatIntent[]
  revision_of?: string | null
  approved_at?: string | null
  approved_by?: string | null
  spawned?: Array<Record<string, unknown>>
  created_at?: string
  updated_at?: string
}

export type ArchitectSynthesis = {
  synthesis_id: string
  program_id: string
  plan_id?: string | null
  round?: number
  coordination_pattern?: string
  summary: string
  attempt_refs?: Array<Record<string, unknown>>
  verified: boolean
  uncertainty: string
  created_at?: string
  
  draft_phase?: "plan_setup" | "execution_results" | string
  fleet_outcome?: string
  seat_outcomes?: Array<Record<string, unknown>>
  contradictions?: string[]
}

export type ArchitectArmResult = {
  session: ArchitectSession
  plan: ArchitectPlan
  spawned: Array<Record<string, unknown>>
  synthesis?: ArchitectSynthesis
  started_attempts?: Array<Record<string, unknown>>
}

export type SeatStatus = "draft" | "active" | "deactivated" | "archived"

export type ResearchProgram = {
  kind?: string
  schema_version?: number
  program_id: string
  title: string
  objective: string
  description?: string | null
  status: string
  coordination_mode?: string
  budgets?: {
    max_seats?: number | null
    max_rounds?: number | null
    max_concurrent_attempts?: number | null
    spend_usd?: number | null
  }
  metadata?: Record<string, unknown>
  created_at?: string
  updated_at?: string
  task_count?: number
  seat_ids?: string[]
  seat_count?: number
  tasks?: ResearchTask[]
}

export type ResearchTask = {
  task_id: string
  program_id: string
  title: string
  description?: string | null
  instructions?: string | null
  status: string
  priority?: number | null
  order?: number | null
  metadata?: Record<string, unknown>
  attempt_ids?: string[]
  seat_id?: string | null
  created_at?: string
  updated_at?: string
}

export type ResearchSeat = {
  kind?: string
  schema_version?: number
  seat_id: string
  program_id: string
  workspace?: string
  role: string
  title: string
  mandate: string
  status: string
  capabilities?: string[]
  model_policy?: { mode: string }
  assigned_task_ids: string[]
  metadata?: Record<string, unknown>
  created_at?: string
  updated_at?: string
  deactivated_at?: string | null
  
  busy?: boolean
  
  active_attempts?: Array<{
    attempt_id?: string
    task_id?: string
    status?: string
    run_id?: string | null
    runtime_execution_id?: string | null
  }>
  
  active_attempt_id?: string | null
  active_attempt?: AttemptStatus | null
}

export type ProgramEvent = {
  event_id: string
  sequence: number
  program_id: string
  event_type: string
  seat_id?: string | null
  task_id?: string | null
  attempt_id?: string | null
  payload?: Record<string, unknown>
  created_at?: string
}

export type AttemptEventBatch = {
  project?: string
  program_id: string
  task_id: string
  attempt_id: string
  run_id: string | null
  events: RunEvent[]
  next_cursor: string | null
  exhausted: boolean
}

export type AttemptOutputs = {
  project?: string
  program_id: string
  task_id: string
  attempt_id: string
  run_id: string | null
  attempt?: AttemptStatus
  output_refs: { kind: string; ref: string; run_id?: string }[]
}

export const SEAT_ROLES: SeatRole[] = [
  "researcher",
  "theorist",
  "builder",
  "analyst",
  "red_team",
  "verifier",
]

export const ACTIVE_ATTEMPT_STATUSES = new Set([
  "queued",
  "starting",
  "running",
  "cancel_requested",
])

export const TERMINAL_ATTEMPT_STATUSES = new Set([
  "completed",
  "failed",
  "cancelled",
  "interrupted",
])

export const CONCURRENCY_ERROR_CODES = new Set([
  "capacity",
  "program_concurrency_exceeded",
  "seat_active_attempt_exists",
  "seat_cap_exceeded",
  "active_attempt_exists",
])

export type EntryMode = "" | "idea" | "gap" | "hybrid"
export type CostMode = "" | "economical" | "balanced" | "high_rigor"

export type ProblemDraft = {
  question: string
  entryMode: EntryMode
  costMode: CostMode
  objective: string
  scope: string
  domain: string
  investigation: Activity[]
  assumptions: string
  constraints: string
  equations: string
  predictions: string
  failureConditions: string
  gapLimitation: string
  gapDoi: string
  gapArxiv: string
  gapUrl: string
  recordComputation: boolean
}


export type ClaimStatus =
  | "Proposed"
  | "Supported"
  | "Verification pending"
  | "Verified"
  | "Refuted"
  | "Contested"
  | "Inconclusive"

export type FleetClaimActor = {
  actor_kind?: string
  seat_id?: string | null
  task_id?: string | null
  attempt_id?: string | null
  run_id?: string | null
}

export type ClaimVersion = {
  kind?: string
  schema_version?: number
  claim_version_id: string
  claim_id: string
  program_id: string
  sequence?: number
  statement: string
  normalized_statement?: string
  content_hash?: string
  domain_tags?: string[]
  predicate?: Record<string, unknown> | null
  created_at?: string
  created_by?: FleetClaimActor
  supersedes_version_id?: string | null
  notes?: string | null
}

export type FleetClaim = {
  kind?: string
  schema_version?: number
  claim_id: string
  program_id: string
  status: ClaimStatus | string
  head_version_id: string
  created_at?: string
  updated_at?: string
  created_by?: FleetClaimActor
  source_attribution?: Record<string, unknown>
  evidence_ids?: string[]
  relation_ids?: string[]
  active_verification_task_id?: string | null
  last_decision_id?: string | null
  idempotency_key?: string
  metadata?: Record<string, unknown>
  entity_version?: number
  audit_pending?: boolean
  head_version?: ClaimVersion
}

export type ClaimsPage = {
  project?: string
  program_id: string
  claims: FleetClaim[]
  next_cursor: string | null
}

export type ClaimProposeInput = {
  statement: string
  predicate?: Record<string, unknown> | null
  metadata?: Record<string, unknown> | null
  source?: {
    task_id?: string | null
    seat_id?: string | null
    attempt_id?: string | null
    run_id?: string | null
  } | null
  idempotency_key: string
  correlation_id?: string | null
  domain_tags?: string[] | null
  notes?: string | null
}

export type ClaimProposeResponse = {
  project: string
  program_id: string
  claim: FleetClaim
  claim_version: ClaimVersion
  replayed?: boolean
}

export type ClaimRelationship = {
  relation_id?: string
  type?: string
  other_claim_id?: string
  from_claim_id?: string
  to_claim_id?: string
  created_at?: string
  actor?: FleetClaimActor
}

export type ClaimHistoryResponse = {
  project: string
  program_id: string
  claim_id: string
  events: ProgramEvent[]
  results: VerificationResultSummary[]
  decisions: VerificationDecisionSummary[]
  next_cursor: number
}

export type EvidenceSourceInlineInput = {
  origin_kind: string
  canonical_key: string
  idempotency_key?: string | null
  uri?: string | null
  doi?: string | null
}

export type EvidenceCreateInput = {
  kind: string
  role_class?: string
  idempotency_key: string
  statement?: string | null
  polarity_default?: string
  source_ids?: string[] | null
  source?: EvidenceSourceInlineInput | null
  content_ref?: Record<string, unknown> | null
  spans?: Record<string, unknown>[] | null
}

export type EvidenceRow = {
  evidence_id: string
  program_id: string
  kind?: string
  role_class?: string
  statement?: string | null
  polarity_default?: string
  source_ids?: string[]
  content_ref?: Record<string, unknown> | null
  spans?: Record<string, unknown>[] | null
  idempotency_key?: string
  created_at?: string
  created_by?: Record<string, unknown>
  metadata?: Record<string, unknown>
}

export type EvidenceCreateResponse = {
  project?: string
  program_id: string
  evidence: EvidenceRow
  replayed?: boolean
}

export type ClaimEvidenceLink = {
  link_id?: string
  claim_id?: string
  claim_version_id?: string
  evidence_id?: string
  polarity?: string
  idempotency_key?: string
  span_ids?: string[]
  attached_by?: Record<string, unknown>
  created_at?: string
}

export type EvidenceLinkInput = {
  evidence_id?: string
  evidence?: EvidenceCreateInput
  polarity?: string | null
  role?: string | null
  idempotency_key: string
  claim_version_id?: string | null
  span_ids?: string[] | null
}

export type EvidenceLinkResponse = {
  project: string
  program_id: string
  claim_id: string
  claim?: FleetClaim
  link: ClaimEvidenceLink
  replayed?: boolean
}

export type VerifyClaimInput = {
  claim_version_id?: string | null
  mode?: string | null
  verification_mode?: string | null
  seat_id?: string | null
  allowed_evidence_source_ids?: string[] | null
  allowed_mechanism_ids?: string[] | null
  mechanism_hint?: string | null
  instructions?: string | null
  start?: boolean
  idempotency_key: string
  correlation_id?: string | null
}

export type VerificationAttemptSummary = {
  attempt_id?: string
  task_id?: string
  status?: string
  run_id?: string | null
  seat_id?: string | null
}

export type VerificationResultSummary = {
  verification_result_id?: string
  claim_id?: string
  claim_version_id?: string
  finding?: string
  mechanism_id?: string
  verification_attempt_id?: string
  created_at?: string
}

export type VerificationDecisionSummary = {
  decision_id?: string
  claim_id?: string
  claim_version_id?: string
  outcome?: string
  mechanism_id?: string
  created_at?: string
}

export type VerifyClaimResponse = {
  project: string
  program_id: string
  claim_id: string
  claim: FleetClaim
  verification_task: ResearchTask
  attempt?: VerificationAttemptSummary | null
  replayed?: boolean
}

export type ClaimVerificationView = {
  project: string
  program_id: string
  claim_id: string
  claim: FleetClaim
  verification: {
    task: ResearchTask
    active: boolean
    attempts: VerificationAttemptSummary[]
    results: VerificationResultSummary[]
  } | null
}
