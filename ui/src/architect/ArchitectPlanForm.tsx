import { useEffect, useMemo, useState } from "react"
import { SEAT_ROLES, type ArchitectSeatIntent, type ArchitectPlan, type SeatRole } from "../types"

export const DEFAULT_SEAT_INTENTS_JSON = `[{"role":"researcher","title":"Explorer A","mandate":"Independently investigate the objective.","task_title":"Primary exploration","task_instructions":"Ground claims in retrieved workspace sources.","declared_deliverables":["specialization:general literature"]},{"role":"researcher","title":"Explorer B","mandate":"Independently investigate from another angle.","task_title":"Complementary exploration","task_instructions":"Seek alternative evidence and contradicting claims.","declared_deliverables":["specialization:counter-perspective"]}]`

export const COORDINATION_PATTERNS = [
  "independent_exploration",
  "specialist_collaboration",
  "adversarial_review",
] as const

export type TeamTemplateId =
  | "independent_exploration"
  | "research_then_review"
  | "adversarial_review"
  | "specialized_researchers"

type SeatDraft = {
  key: string
  role: SeatRole
  title: string
  mandate: string
  taskTitle: string
  taskInstructions: string
  specialization: string
  evidenceResponsibilities: string
  dependencies: string
}

export type ArchitectPlanFormProps = {
  planSummary: string
  planPattern: string
  planIntentsJson: string
  disabled: boolean
  onPlanSummary: (value: string) => void
  onPlanPattern: (value: string) => void
  onPlanIntentsJson: (value: string) => void
  onPropose: () => void
}

const ROLE_OPTIONS: SeatRole[] = [...SEAT_ROLES]

function newKey(): string {
  return `seat-${Math.random().toString(36).slice(2, 10)}`
}

function intentToDraft(intent: ArchitectSeatIntent, index: number): SeatDraft {
  const deliverables = Array.isArray(intent.declared_deliverables)
    ? intent.declared_deliverables.map(String)
    : []
  const specialization =
    deliverables.find((item) => item.startsWith("specialization:"))?.slice("specialization:".length)
    || ""
  const dependencies = deliverables
    .filter((item) => item.startsWith("depends:"))
    .map((item) => item.slice("depends:".length))
    .join(", ")
  const evidenceFromDeliverable = deliverables
    .filter((item) => item.startsWith("evidence:"))
    .map((item) => item.slice("evidence:".length))
    .join("; ")
  return {
    key: newKey(),
    role: (ROLE_OPTIONS.includes(intent.role as SeatRole) ? intent.role : "researcher") as SeatRole,
    title: String(intent.title || `Researcher ${index + 1}`),
    mandate: String(intent.mandate || ""),
    taskTitle: String(intent.task_title || ""),
    taskInstructions: String(intent.task_instructions || ""),
    specialization,
    evidenceResponsibilities: evidenceFromDeliverable || String(intent.task_instructions || ""),
    dependencies,
  }
}

export function draftsToSeatIntents(drafts: SeatDraft[]): ArchitectSeatIntent[] {
  return drafts.map((draft) => {
    const declared: string[] = []
    if (draft.specialization.trim()) declared.push(`specialization:${draft.specialization.trim()}`)
    if (draft.evidenceResponsibilities.trim()) {
      declared.push(`evidence:${draft.evidenceResponsibilities.trim()}`)
    }
    for (const dep of draft.dependencies.split(",").map((part) => part.trim()).filter(Boolean)) {
      declared.push(`depends:${dep}`)
    }
    const instructions = [
      draft.taskInstructions.trim(),
      draft.evidenceResponsibilities.trim()
        ? `Evidence / sources: ${draft.evidenceResponsibilities.trim()}`
        : "",
      draft.dependencies.trim() ? `Supported dependencies: ${draft.dependencies.trim()}` : "",
    ]
      .filter(Boolean)
      .join("\n")
    return {
      role: draft.role,
      title: draft.title.trim() || "Researcher",
      mandate: draft.mandate.trim() || "Investigate the objective.",
      task_title: draft.taskTitle.trim() || draft.specialization.trim() || draft.title.trim() || "Research task",
      task_instructions: instructions || draft.mandate.trim(),
      declared_deliverables: declared,
    }
  })
}

export function templateSeats(template: TeamTemplateId): { pattern: string; seats: SeatDraft[] } {
  if (template === "research_then_review") {
    return {
      pattern: "specialist_collaboration",
      seats: [
        {
          key: newKey(),
          role: "researcher",
          title: "Primary researcher",
          mandate: "Gather and synthesise evidence for the research objective.",
          taskTitle: "Evidence gathering",
          taskInstructions: "Produce grounded findings with citations.",
          specialization: "literature synthesis",
          evidenceResponsibilities: "Primary corpus and granted scholarly sources",
          dependencies: "",
        },
        {
          key: newKey(),
          role: "verifier",
          title: "Reviewer",
          mandate: "Review the primary researcher’s claims for gaps and unsupported leaps.",
          taskTitle: "Critical review",
          taskInstructions: "Challenge weak evidence; do not invent support.",
          specialization: "verification",
          evidenceResponsibilities: "Audit citations against source passages",
          dependencies: "Primary researcher",
        },
      ],
    }
  }
  if (template === "adversarial_review") {
    return {
      pattern: "adversarial_review",
      seats: [
        {
          key: newKey(),
          role: "researcher",
          title: "Proponent",
          mandate: "Argue the strongest grounded case for the working hypothesis.",
          taskTitle: "Supporting case",
          taskInstructions: "Cite only retrieved evidence.",
          specialization: "advocacy",
          evidenceResponsibilities: "Supporting passages",
          dependencies: "",
        },
        {
          key: newKey(),
          role: "red_team",
          title: "Adversary",
          mandate: "Find contrary evidence and failure modes for the same objective.",
          taskTitle: "Counter-case",
          taskInstructions: "Prefer disconfirming sources when available.",
          specialization: "red team",
          evidenceResponsibilities: "Contrary and limiting passages",
          dependencies: "Proponent",
        },
      ],
    }
  }
  if (template === "specialized_researchers") {
    return {
      pattern: "specialist_collaboration",
      seats: [
        {
          key: newKey(),
          role: "theorist",
          title: "Mechanisms",
          mandate: "Explain how the method works and what claims follow from the primary sources.",
          taskTitle: "Mechanism analysis",
          taskInstructions: "Separate mechanism claims from empirical results.",
          specialization: "theory / mechanisms",
          evidenceResponsibilities: "Method sections and formal claims",
          dependencies: "",
        },
        {
          key: newKey(),
          role: "analyst",
          title: "Tradeoffs",
          mandate: "Compare memory, quality, and adaptation tradeoffs claimed by the authors.",
          taskTitle: "Tradeoff analysis",
          taskInstructions: "Tabulate claimed tradeoffs with provenance.",
          specialization: "comparative analysis",
          evidenceResponsibilities: "Results and limitation sections",
          dependencies: "",
        },
        {
          key: newKey(),
          role: "builder",
          title: "Repro notes",
          mandate: "Extract implementable details and missing setup information.",
          taskTitle: "Reproducibility notes",
          taskInstructions: "List what would be required to re-run or approximate the work.",
          specialization: "implementation detail",
          evidenceResponsibilities: "Experimental setup passages",
          dependencies: "Mechanisms",
        },
      ],
    }
  }
  return {
    pattern: "independent_exploration",
    seats: [
      {
        key: newKey(),
        role: "researcher",
        title: "Explorer A",
        mandate: "Independently investigate the objective.",
        taskTitle: "Primary exploration",
        taskInstructions: "Ground claims in retrieved workspace sources.",
        specialization: "general literature",
        evidenceResponsibilities: "Workspace corpus",
        dependencies: "",
      },
      {
        key: newKey(),
        role: "researcher",
        title: "Explorer B",
        mandate: "Independently investigate from another angle.",
        taskTitle: "Complementary exploration",
        taskInstructions: "Seek alternative evidence and contradicting claims.",
        specialization: "counter-perspective",
        evidenceResponsibilities: "Workspace corpus",
        dependencies: "",
      },
    ],
  }
}

function intentToDraftsFromJson(json: string): SeatDraft[] {
  try {
    const parsed = JSON.parse(json) as unknown
    if (!Array.isArray(parsed) || parsed.length === 0) {
      return templateSeats("independent_exploration").seats
    }
    return parsed.map((item, index) => intentToDraft(item as ArchitectSeatIntent, index))
  } catch {
    return templateSeats("independent_exploration").seats
  }
}

export function ArchitectPlanForm({
  planSummary,
  planPattern,
  planIntentsJson,
  disabled,
  onPlanSummary,
  onPlanPattern,
  onPlanIntentsJson,
  onPropose,
}: ArchitectPlanFormProps) {
  const [seats, setSeats] = useState<SeatDraft[]>(() => intentToDraftsFromJson(planIntentsJson))
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [jsonError, setJsonError] = useState<string | null>(null)

  const serialized = useMemo(() => JSON.stringify(draftsToSeatIntents(seats), null, 2), [seats])

  useEffect(() => {
    onPlanIntentsJson(serialized)
    setJsonError(null)
    
    
  }, [serialized])

  function updateSeat(key: string, patch: Partial<SeatDraft>) {
    setSeats((current) => current.map((seat) => (seat.key === key ? { ...seat, ...patch } : seat)))
  }

  function addSeat() {
    setSeats((current) => [
      ...current,
      {
        key: newKey(),
        role: "researcher",
        title: `Researcher ${current.length + 1}`,
        mandate: "Investigate an assigned facet of the objective.",
        taskTitle: "Assigned subquestion",
        taskInstructions: "Ground every substantive claim in retrieved passages.",
        specialization: "",
        evidenceResponsibilities: "Workspace corpus and granted sources",
        dependencies: "",
      },
    ])
  }

  function removeSeat(key: string) {
    setSeats((current) => (current.length <= 1 ? current : current.filter((seat) => seat.key !== key)))
  }

  function applyTemplate(template: TeamTemplateId) {
    const next = templateSeats(template)
    setSeats(next.seats)
    onPlanPattern(next.pattern)
  }

  function onAdvancedJsonChange(value: string) {
    onPlanIntentsJson(value)
    const parsed = parseSeatIntentsJson(value)
    if ("error" in parsed) {
      setJsonError(parsed.error.message)
      return
    }
    setJsonError(null)
    setSeats(parsed.map((item, index) => intentToDraft(item, index)))
  }

  return (
    <div data-testid="architect-plan-form" className="architect-plan-form">
      <label htmlFor="plan-summary">Plan summary</label>
      <input
        id="plan-summary"
        value={planSummary}
        onChange={(event) => onPlanSummary(event.target.value)}
        placeholder="Short intent"
      />

      <div className="architect-templates" data-testid="architect-team-templates">
        <p className="muted">Team templates</p>
        <div className="actions">
          <button type="button" className="quiet" disabled={disabled} onClick={() => applyTemplate("independent_exploration")}>
            Independent exploration
          </button>
          <button type="button" className="quiet" disabled={disabled} onClick={() => applyTemplate("research_then_review")}>
            Research then review
          </button>
          <button type="button" className="quiet" disabled={disabled} onClick={() => applyTemplate("adversarial_review")}>
            Adversarial review
          </button>
          <button type="button" className="quiet" disabled={disabled} onClick={() => applyTemplate("specialized_researchers")}>
            Specialized researchers
          </button>
        </div>
      </div>

      <label htmlFor="plan-pattern">Coordination pattern</label>
      <select
        id="plan-pattern"
        value={planPattern}
        onChange={(event) => onPlanPattern(event.target.value)}
        data-testid="architect-coordination-pattern"
      >
        {COORDINATION_PATTERNS.map((pattern) => (
          <option key={pattern} value={pattern}>
            {pattern}
          </option>
        ))}
      </select>

      <div className="architect-seat-grid" data-testid="architect-seat-builder">
        {seats.map((seat, index) => (
          <article key={seat.key} className="architect-seat-card" data-testid={`architect-seat-card-${index}`}>
            <header className="architect-seat-card-head">
              <h4>{seat.title || `Seat ${index + 1}`}</h4>
              <button
                type="button"
                className="quiet"
                disabled={disabled || seats.length <= 1}
                onClick={() => removeSeat(seat.key)}
                aria-label={`Remove ${seat.title || `seat ${index + 1}`}`}
              >
                Remove
              </button>
            </header>
            <label>
              Role
              <select
                value={seat.role}
                onChange={(event) => updateSeat(seat.key, { role: event.target.value as SeatRole })}
                disabled={disabled}
              >
                {ROLE_OPTIONS.map((role) => (
                  <option key={role} value={role}>
                    {role}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Display name
              <input
                value={seat.title}
                onChange={(event) => updateSeat(seat.key, { title: event.target.value })}
                disabled={disabled}
              />
            </label>
            <label>
              Research mandate
              <textarea
                rows={3}
                value={seat.mandate}
                onChange={(event) => updateSeat(seat.key, { mandate: event.target.value })}
                disabled={disabled}
              />
            </label>
            <label>
              Assigned subquestion
              <input
                value={seat.taskTitle}
                onChange={(event) => updateSeat(seat.key, { taskTitle: event.target.value })}
                disabled={disabled}
              />
            </label>
            <label>
              Specialization
              <input
                value={seat.specialization}
                onChange={(event) => updateSeat(seat.key, { specialization: event.target.value })}
                disabled={disabled}
                placeholder="e.g. quantization methods"
              />
            </label>
            <label>
              Evidence / source responsibilities
              <textarea
                rows={2}
                value={seat.evidenceResponsibilities}
                onChange={(event) => updateSeat(seat.key, { evidenceResponsibilities: event.target.value })}
                disabled={disabled}
              />
            </label>
            <label>
              Task instructions
              <textarea
                rows={2}
                value={seat.taskInstructions}
                onChange={(event) => updateSeat(seat.key, { taskInstructions: event.target.value })}
                disabled={disabled}
              />
            </label>
            <label>
              Supported dependencies
              <input
                value={seat.dependencies}
                onChange={(event) => updateSeat(seat.key, { dependencies: event.target.value })}
                disabled={disabled}
                placeholder="Comma-separated seat names"
              />
            </label>
          </article>
        ))}
      </div>

      <div className="actions">
        <button type="button" className="quiet" disabled={disabled || seats.length >= 16} onClick={addSeat} data-testid="architect-add-seat">
          Add researcher
        </button>
      </div>

      <details
        className="architect-advanced"
        open={showAdvanced}
        onToggle={(event) => setShowAdvanced((event.target as HTMLDetailsElement).open)}
      >
        <summary>Advanced — raw seat intents (JSON)</summary>
        <p className="muted">Edits sync back into the seat cards when the JSON is valid.</p>
        <label htmlFor="plan-intents" className="sr-only">
          Seat intents JSON
        </label>
        <textarea
          id="plan-intents"
          rows={6}
          value={planIntentsJson}
          onChange={(event) => onAdvancedJsonChange(event.target.value)}
          data-testid="architect-seat-intents-json"
        />
        {jsonError ? <p className="alert" role="alert">{jsonError}</p> : null}
      </details>

      <div className="actions">
        <button
          type="button"
          disabled={disabled || planSummary.trim() === "" || seats.length === 0}
          onClick={() => onPropose()}
          data-testid="architect-propose-plan"
        >
          Propose plan
        </button>
      </div>
    </div>
  )
}

export function parseSeatIntentsJson(
  planIntentsJson: string,
): ArchitectPlan["seat_intents"] | { error: ApiInvalidPlan } {
  try {
    const intents = JSON.parse(planIntentsJson) as unknown
    if (!Array.isArray(intents) || intents.length === 0) {
      return {
        error: {
          status: 0,
          code: "invalid_plan",
          message: "seat_intents must be a non-empty JSON array.",
          fields: ["seat_intents"],
        },
      }
    }
    return intents as ArchitectPlan["seat_intents"]
  } catch {
    return {
      error: {
        status: 0,
        code: "invalid_plan",
        message: "seat_intents must be valid JSON.",
        fields: ["seat_intents"],
      },
    }
  }
}

type ApiInvalidPlan = {
  status: number
  code: string
  message: string
  fields: string[]
}
