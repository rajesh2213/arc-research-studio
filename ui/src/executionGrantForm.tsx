import { useMemo, useState } from "react"

export const DEFAULT_GRANT_CHECKS = [
  {
    id: "generate_neq_run",
    label: "I understand generate ≠ run — proposing a plan did not execute invented code.",
  },
  {
    id: "sandbox_only",
    label: "Invented code may run only in a capped sandbox (fake/Docker), never as host execution.",
  },
  {
    id: "not_discovery",
    label: "A successful sandbox job is not proof of novelty or scientific discovery.",
  },
  {
    id: "step_gates",
    label: "Each invented step still needs explicit approval before a sandbox job is enqueued.",
  },
] as const

export type GrantCheckId = (typeof DEFAULT_GRANT_CHECKS)[number]["id"]

export function ExecutionGrantForm({
  proposalId,
  disabled,
  pending,
  onApprove,
  checks = DEFAULT_GRANT_CHECKS,
}: {
  proposalId?: string | null
  disabled?: boolean
  pending?: boolean
  onApprove: () => void | Promise<void>
  checks?: readonly { id: string; label: string }[]
}) {
  const [selected, setSelected] = useState<Record<string, boolean>>({})
  const allChecked = useMemo(
    () => checks.every((item) => selected[item.id] === true),
    [checks, selected],
  )

  function toggle(id: string) {
    setSelected((current) => ({ ...current, [id]: !current[id] }))
  }

  return (
    <div className="execution-grant-form" data-testid="execution-grant-form">
      <h3>Execution grant checklist</h3>
      <p className="muted">
        Complete every honesty item before approving invent execution
        {proposalId ? <> for <code>{proposalId}</code></> : null}.
      </p>
      <ul className="grant-checklist">
        {checks.map((item) => (
          <li key={item.id}>
            <label>
              <input
                type="checkbox"
                checked={selected[item.id] === true}
                disabled={disabled || pending}
                onChange={() => toggle(item.id)}
                data-testid={`grant-check-${item.id}`}
              />
              {" "}
              {item.label}
            </label>
          </li>
        ))}
      </ul>
      <div className="actions">
        <button
          type="button"
          disabled={disabled || pending || !proposalId || !allChecked}
          onClick={() => void onApprove()}
          data-testid="grant-approve"
        >
          {pending ? "Approving…" : "Approve invent execution"}
        </button>
      </div>
      {!allChecked ? (
        <p className="muted">All checklist items must be accepted before the grant can proceed.</p>
      ) : null}
    </div>
  )
}
