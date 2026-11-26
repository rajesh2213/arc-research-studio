import { useMemo, useState, type FormEvent } from "react"
import {
  listCredentials,
  saveProvider,
  saveRoute,
  storeCredential,
  testProvider,
  type ApiFailure,
} from "../api"
import { PROVIDER_PRESETS, presetById, type StructuredOutput } from "../providerPresets"
import styles from "./onboarding.module.css"
import { saveBudgets } from "./wizardApi"
import { EMPTY_WIZARD_DRAFT, WIZARD_STEPS, type WizardDraft, type WizardStepId } from "./wizardTypes"

type Props = {
  name: string
  onDone: (message: string) => void
  onError: (failure: ApiFailure) => void
  onClose?: () => void
}

const MODEL_CAPABILITY_DEFAULT = ["text", "structured_json"] as const

export function ProviderOnboardingWizard({ name, onDone, onError, onClose }: Props) {
  const [stepIndex, setStepIndex] = useState(0)
  const [draft, setDraft] = useState<WizardDraft>(EMPTY_WIZARD_DRAFT)
  const [busy, setBusy] = useState(false)

  const step = WIZARD_STEPS[stepIndex]
  const groupedPresets = useMemo(() => ({
    native: PROVIDER_PRESETS.filter((item) => item.group === "native"),
    hosted: PROVIDER_PRESETS.filter((item) => item.group === "hosted" || item.group === "custom"),
    local: PROVIDER_PRESETS.filter((item) => item.group === "local"),
  }), [])

  function go(next: number) {
    setStepIndex(Math.max(0, Math.min(WIZARD_STEPS.length - 1, next)))
  }

  function applyPreset(presetId: string) {
    const preset = presetById(presetId)
    if (!preset) return
    const suggestedName = draft.providerName.trim() || preset.id.replace(/_/g, "-")
    setDraft((prev) => ({
      ...prev,
      presetId,
      kind: preset.kind,
      locality: preset.locality,
      baseUrl: preset.default_base_url || "",
      structuredOutput: preset.suggested_structured_output ?? prev.structuredOutput,
      providerName: suggestedName,
      credentialRef: prev.credentialRef || (preset.credential_required ? `${suggestedName}-key` : ""),
    }))
  }

  async function storeCredentialStep(event: FormEvent) {
    event.preventDefault()
    const ref = draft.credentialRef.trim()
    const secret = draft.credentialSecret.trim()
    const preset = presetById(draft.presetId)
    if (preset?.credential_required && (!ref || !secret)) {
      onError({
        status: 400,
        code: "invalid_credential",
        message: "This preset requires a stored credential reference and secret.",
        fields: ref ? ["secret"] : ["credentialRef"],
      })
      return
    }
    if (!preset?.credential_required && !ref && !secret) {
      go(stepIndex + 1)
      return
    }
    setBusy(true)
    try {
      const listed = await listCredentials()
      const rows = (listed.credentials as { reference: string; configured: boolean }[] | undefined) ?? []
      const exists = rows.some((item) => item.reference === ref)
      await storeCredential(ref, secret, exists)
      setDraft((prev) => ({ ...prev, credentialRef: ref, credentialSecret: "" }))
      go(stepIndex + 1)
    } catch (reason) {
      onError(asFailure(reason))
    } finally {
      setBusy(false)
    }
  }

  async function runConnectivityTest() {
    const providerName = draft.providerName.trim()
    if (!providerName) {
      onError({ status: 400, code: "invalid_provider", message: "Enter a provider name on the preset step.", fields: ["providerName"] })
      return
    }
    setBusy(true)
    try {
      await persistProviderPartial(providerName)
      const body = await testProvider(name, providerName)
      const provider = body.provider as { status?: string; detail?: string } | undefined
      setDraft((prev) => ({
        ...prev,
        testStatus: String(provider?.status || "unknown"),
        testDetail: String(provider?.detail || ""),
      }))
    } catch (reason) {
      onError(asFailure(reason))
    } finally {
      setBusy(false)
    }
  }

  async function persistProviderPartial(providerName: string) {
    const body: Record<string, unknown> = {
      kind: draft.kind,
      locality: draft.locality,
      base_url: draft.baseUrl.trim() || null,
      credential: draft.credentialRef.trim() || null,
      enabled: draft.enabled,
    }
    if (draft.kind === "openai_compatible") {
      body.structured_output = draft.structuredOutput
    }
    const modelId = draft.modelId.trim()
    if (modelId) {
      const provenance: Record<string, string> = {}
      for (const capability of MODEL_CAPABILITY_DEFAULT) {
        provenance[capability] = "provider_declared"
      }
      body.models = {
        [modelId]: {
          capabilities: [...MODEL_CAPABILITY_DEFAULT],
          capability_provenance: provenance,
        },
      }
    }
    await saveProvider(name, providerName, body)
  }

  async function commitWizard() {
    const providerName = draft.providerName.trim()
    const modelId = draft.modelId.trim()
    if (!providerName || !modelId) {
      onError({ status: 400, code: "invalid_review", message: "Provider name and model id are required.", fields: ["modelId"] })
      return
    }
    if (draft.maxConcurrentRuns > 1 && !draft.acknowledgeConcurrency) {
      onError({
        status: 400,
        code: "concurrency_ack_required",
        message: "Acknowledge workspace parallelism before raising max_concurrent_runs.",
        fields: ["acknowledgeConcurrency"],
      })
      return
    }
    setBusy(true)
    try {
      await persistProviderPartial(providerName)
      await saveRoute(name, {
        role: draft.routeRole.trim() || "default",
        provider: providerName,
        model: modelId,
        fallback_provider: null,
        fallback_model: null,
        fallback_on: [],
      })
      const budgetBody: Record<string, unknown> = {
        max_spend_usd: draft.maxSpendUsd,
        max_concurrent_runs: draft.maxConcurrentRuns,
      }
      if (draft.maxConcurrentRuns > 1 || draft.acknowledgeConcurrency) {
        budgetBody.acknowledge_concurrency = draft.acknowledgeConcurrency || draft.maxConcurrentRuns > 1
      }
      try {
        await saveBudgets(name, budgetBody)
      } catch (reason) {
        const failure = asFailure(reason)
        if (failure.status === 404) {
          onDone(
            `Provider ${providerName} and route saved. Budget API is not wired yet — set max_spend_usd=${draft.maxSpendUsd} and max_concurrent_runs=${draft.maxConcurrentRuns} when PUT …/settings/budgets is available.`,
          )
          onClose?.()
          return
        }
        throw reason
      }
      onDone(`Guided setup complete for ${providerName} (${modelId}). Budget and concurrency saved.`)
      onClose?.()
    } catch (reason) {
      onError(asFailure(reason))
    } finally {
      setBusy(false)
    }
  }

  function renderStep(id: WizardStepId) {
    switch (id) {
      case "preset":
        return (
          <div>
            <p className={styles.lead}>
              Choose a hosted, native, or local preset. ARC copies kind, locality, and default base URL — you keep control of names and credentials.
            </p>
            <div className={styles.fieldGrid}>
              <div>
                <label htmlFor="wizard-provider-name">Provider name</label>
                <input
                  id="wizard-provider-name"
                  value={draft.providerName}
                  onChange={(event) => setDraft({ ...draft, providerName: event.target.value })}
                  placeholder="short identifier, e.g. openrouter-lab"
                />
              </div>
            </div>
            <div className={styles.presetList} role="listbox" aria-label="Provider presets">
              {(
                [
                  ["Native", groupedPresets.native],
                  ["Hosted", groupedPresets.hosted],
                  ["Local", groupedPresets.local],
                ] as const
              ).map(([label, items]) => (
                <div key={label}>
                  <p className={styles.eyebrow}>{label}</p>
                  {items.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      role="option"
                      aria-selected={draft.presetId === item.id}
                      data-selected={draft.presetId === item.id}
                      className={styles.presetButton}
                      onClick={() => applyPreset(item.id)}
                    >
                      <strong>{item.label}</strong>
                      <p className={styles.presetMeta}>{item.note}{item.credential_required ? " API key required." : ""}</p>
                    </button>
                  ))}
                </div>
              ))}
            </div>
          </div>
        )
      case "credential":
        return (
          <form onSubmit={(event) => void storeCredentialStep(event)}>
            <p className={styles.lead}>Reference names never hold the secret. Store the key once, then providers link by reference only.</p>
            <div className={styles.fieldGrid}>
              <div>
                <label htmlFor="wizard-cred-ref">Credential reference</label>
                <input
                  id="wizard-cred-ref"
                  value={draft.credentialRef}
                  onChange={(event) => setDraft({ ...draft, credentialRef: event.target.value })}
                  autoComplete="off"
                />
              </div>
              <div>
                <label htmlFor="wizard-cred-secret">Secret</label>
                <input
                  id="wizard-cred-secret"
                  type="password"
                  value={draft.credentialSecret}
                  onChange={(event) => setDraft({ ...draft, credentialSecret: event.target.value })}
                  autoComplete="new-password"
                />
              </div>
            </div>
            <p className={styles.compact}>Skip when the preset does not require a key (local Ollama, etc.).</p>
            <div className={styles.actions}>
              <button type="submit" disabled={busy}>Continue</button>
            </div>
          </form>
        )
      case "test":
        return (
          <div>
            <p className={styles.lead}>Save the provider row, then probe reachability. Status reflects credential and /models checks — not capability provenance.</p>
            {draft.testStatus ? (
              <p className={draft.testStatus === "ready" ? styles.statusOk : styles.statusBad}>
                Last probe: {draft.testStatus}. {draft.testDetail}
              </p>
            ) : null}
            <div className={styles.actions}>
              <button type="button" onClick={() => void runConnectivityTest()} disabled={busy}>
                {busy ? "Testing…" : "Save & test connection"}
              </button>
              <button type="button" className="quiet" onClick={() => go(stepIndex + 1)} disabled={busy}>
                Skip test
              </button>
            </div>
          </div>
        )
      case "model":
        return (
          <div>
            <p className={styles.lead}>Pick the default model for the primary research route. Capability declarations default to text + structured_json (operator).</p>
            <div className={styles.fieldGrid}>
              <div>
                <label htmlFor="wizard-model-id">Model id</label>
                <input id="wizard-model-id" value={draft.modelId} onChange={(event) => setDraft({ ...draft, modelId: event.target.value })} />
              </div>
              <div>
                <label htmlFor="wizard-route-role">Route role</label>
                <input id="wizard-route-role" value={draft.routeRole} onChange={(event) => setDraft({ ...draft, routeRole: event.target.value })} />
              </div>
              {draft.kind === "openai_compatible" ? (
                <div>
                  <label htmlFor="wizard-structured">Structured output mode</label>
                  <select
                    id="wizard-structured"
                    value={draft.structuredOutput}
                    onChange={(event) => setDraft({ ...draft, structuredOutput: event.target.value as StructuredOutput })}
                  >
                    <option value="json_schema">json_schema</option>
                    <option value="json_object">json_object</option>
                  </select>
                </div>
              ) : null}
            </div>
          </div>
        )
      case "budget":
        return (
          <div>
            <p className={styles.lead}>
              Default research spend cap per run (USD). Estimates use your read-only pricing table — never metered provider bills.
            </p>
            <div className={styles.fieldGrid}>
              <div>
                <label htmlFor="wizard-max-spend">max_spend_usd</label>
                <input
                  id="wizard-max-spend"
                  type="number"
                  min={0}
                  step={0.5}
                  value={draft.maxSpendUsd}
                  onChange={(event) => setDraft({ ...draft, maxSpendUsd: Number(event.target.value) })}
                />
              </div>
            </div>
            <p className={styles.compact}>Spend basis: estimate_from_user_prices or estimate_override — not actual_metered.</p>
          </div>
        )
      case "concurrency":
        return (
          <div>
            <p className={styles.lead}>Workspace concurrency defaults to 1. Raising max_concurrent_runs overlaps runs — acknowledge explicitly.</p>
            <div className={styles.fieldGrid}>
              <div>
                <label htmlFor="wizard-concurrency">max_concurrent_runs</label>
                <input
                  id="wizard-concurrency"
                  type="number"
                  min={1}
                  max={16}
                  value={draft.maxConcurrentRuns}
                  onChange={(event) => setDraft({ ...draft, maxConcurrentRuns: Number(event.target.value) })}
                />
              </div>
              {draft.maxConcurrentRuns > 1 ? (
                <div className={`${styles.callout} ${styles.calloutWarn}`}>
                  <label>
                    <input
                      type="checkbox"
                      checked={draft.acknowledgeConcurrency}
                      onChange={(event) => setDraft({ ...draft, acknowledgeConcurrency: event.target.checked })}
                    />
                    {" "}
                    I understand this workspace may run up to {draft.maxConcurrentRuns} overlapping runs.
                  </label>
                </div>
              ) : (
                <p className={styles.compact}>Default 1 — sequential run capacity.</p>
              )}
            </div>
          </div>
        )
      case "review":
        return (
          <div>
            <table className={styles.reviewTable} data-testid="wizard-review">
              <tbody>
                <tr><th>Preset</th><td>{draft.presetId || "custom"}</td></tr>
                <tr><th>Provider</th><td>{draft.providerName} ({draft.kind}, {draft.locality})</td></tr>
                <tr><th>Credential ref</th><td>{draft.credentialRef || "none"}</td></tr>
                <tr><th>Model / role</th><td>{draft.modelId} / {draft.routeRole}</td></tr>
                <tr><th>Probe</th><td>{draft.testStatus ? `${draft.testStatus}: ${draft.testDetail}` : "not run"}</td></tr>
                <tr><th>Budget</th><td>max_spend_usd {draft.maxSpendUsd} (estimate basis)</td></tr>
                <tr><th>Concurrency</th><td>{draft.maxConcurrentRuns}{draft.maxConcurrentRuns > 1 ? " (acknowledged)" : " (default)"}</td></tr>
              </tbody>
            </table>
            <div className={styles.actions}>
              <button type="button" onClick={() => void commitWizard()} disabled={busy}>
                {busy ? "Applying…" : "Apply configuration"}
              </button>
            </div>
          </div>
        )
      default:
        return null
    }
  }

  return (
    <section className={styles.shell} data-testid="provider-onboarding-wizard">
      <div className={styles.header}>
        <div>
          <p className={styles.eyebrow}>Guided setup</p>
          <h2>Provider &amp; research budget</h2>
        </div>
        {onClose ? (
          <button type="button" className="quiet" onClick={onClose}>Dismiss</button>
        ) : null}
      </div>
      <nav className={styles.timeline} aria-label="Setup steps">
        {WIZARD_STEPS.map((item, index) => (
          <div
            key={item.id}
            className={[
              styles.timelineItem,
              index === stepIndex ? styles.timelineActive : "",
              index < stepIndex ? styles.timelineDone : "",
            ].filter(Boolean).join(" ")}
          >
            {item.title}
          </div>
        ))}
      </nav>
      <div className={styles.body}>
        {renderStep(step.id)}
        {step.id !== "credential" && step.id !== "review" && step.id !== "test" ? (
          <div className={styles.actions}>
            <button type="button" className="quiet" onClick={() => go(stepIndex - 1)} disabled={stepIndex === 0 || busy}>
              Back
            </button>
            <button
              type="button"
              onClick={() => go(stepIndex + 1)}
              disabled={busy || (step.id === "preset" && !draft.presetId)}
            >
              Continue
            </button>
          </div>
        ) : step.id === "test" ? (
          <div className={styles.actions}>
            <button type="button" className="quiet" onClick={() => go(stepIndex - 1)} disabled={busy}>Back</button>
            <button type="button" onClick={() => go(stepIndex + 1)} disabled={busy}>Continue</button>
          </div>
        ) : step.id === "credential" ? (
          <div className={styles.actions}>
            <button type="button" className="quiet" onClick={() => go(stepIndex - 1)} disabled={busy}>Back</button>
          </div>
        ) : (
          <div className={styles.actions}>
            <button type="button" className="quiet" onClick={() => go(stepIndex - 1)} disabled={busy}>Back</button>
          </div>
        )}
      </div>
    </section>
  )
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason && "message" in reason) {
    return reason as ApiFailure
  }
  return { status: 0, code: "unavailable", message: "The local ARC process is not responding.", fields: [] }
}