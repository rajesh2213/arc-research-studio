export type CycleStepStatus = "pending" | "active" | "complete" | "blocked"

export type CycleStep = {
  step_id: string
  label: string
  status: CycleStepStatus
  detail?: string | null
  refs?: Record<string, unknown>
  blocking_reasons?: string[]
}

export type ProposedNextAction = {
  kind?: string
  action_id?: string
  label?: string
  rationale?: string
  verified?: boolean
  auto_execute_forbidden?: boolean
  suggested_operator_steps?: string[]
  round_id?: string
}

export type OperatorGates = {
  next_experiment?: {
    required?: boolean
    auto_execute_forbidden?: boolean
    description?: string
  }
  replan_accept?: {
    required?: boolean
    auto_execute_forbidden?: boolean
    description?: string
  }
}

export type ExperimentCyclePayload = {
  kind?: string
  program_id?: string
  experiment_id?: string
  experiment_status?: string
  hypothesis_version_ids?: string[]
  design_version_id?: string | null
  design_content_hash?: string | null
  steps?: CycleStep[]
  active_step_index?: number
  proposed_next_actions?: ProposedNextAction[]
  replan_pending_review?: { chain_id?: string; round_id?: string; round_number?: number }[]
  latest_evaluation?: {
    evaluation_id?: string
    evaluation_version_id?: string
    outcome?: string
    verified?: boolean
  } | null
  operator_gates?: OperatorGates
  auto_loop_execution?: boolean
}

export type ProgramCyclePayload = {
  kind?: string
  program_id?: string
  primary_experiment_id?: string | null
  cycles?: ExperimentCyclePayload[]
  operator_gates?: OperatorGates
  auto_loop_execution?: boolean
}

export const CYCLE_STEP_ORDER = [
  "hypothesis",
  "experiment",
  "execution",
  "measurement",
  "evaluation",
  "revision_proposal",
  "next_experiment",
] as const