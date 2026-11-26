import { useEffect, useState, type FormEvent } from "react"
import {
  deleteCredential,
  listCorpus,
  listCredentials,
  registerCorpus,
  removeCorpus,
  saveCapabilities,
  saveLiteratureGrants,
  saveProvider,
  saveRoute,
  scholarlySearch,
  storeCredential,
  testProvider,
  workspaceSettings,
  type ApiFailure,
} from "./api"
import { ProviderOnboardingWizard } from "./onboarding"
import { PROVIDER_PRESETS, presetById, type StructuredOutput } from "./providerPresets"
import {
  readResearchSourcePrefs,
  writeResearchSourcePrefs,
  type ResearchSourcePrefs,
} from "./research/sourcesPrefs"
import { Alert, asFailure } from "./views"

type CapabilityProvenance = "provider_declared" | "model_documented" | "endpoint_probed" | "arc_integration_tested"

type ModelCapabilityEntry = {
  capability: string
  on_model: boolean
  adapter_implements: boolean
  provenance: CapabilityProvenance | null
  status: string
  source: string
}

type ModelCapabilityView = {
  provider: string
  model: string
  kind: string
  adapter_implements: string[]
  model_capabilities: string[]
  capability_provenance: Record<string, CapabilityProvenance>
  record_source: string
  unknown_capabilities: string[]
  capabilities: ModelCapabilityEntry[]
  structured_path_valid: boolean
  note: string
}

type CapabilityRegistry = {
  adapter_implements: string[]
  adapter_note: string
  models: ModelCapabilityView[]
  connectivity_vs_capabilities: string
}

type ProviderRow = {
  name: string
  kind: string
  locality: string
  credential: string | null
  status: string
  detail: string
  models: string[]
  granted: boolean
  base_url: string | null
  structured_output?: StructuredOutput | null
  models_config?: Record<string, { capabilities: string[]; capability_provenance: Record<string, string> }>
  capability_registry?: CapabilityRegistry
}

type Settings = {
  providers: ProviderRow[]
  routing: { role: string; provider: string; model: string; fallbacks: { provider: string; model: string }[]; fallback_on: string[] }[]
  budgets: Record<string, number>
  capabilities: { enabled: string[] }
  permissions: {
    capability_classes: string[]
    execution_classes: string[]
    datasets: string[]
    literature_sources?: string[]
    source_actions?: Record<string, string[]>
  }
  scholarly?: {
    available_sources?: string[]
    live_connectors_enabled?: boolean
    note?: string
  }
  execution: { experiment_budget: number; unavailable_classes: string[]; note: string }
}

type ProviderLocality = "local" | "remote"

const MODEL_CAPABILITY_NAMES = [
  "text",
  "structured_json",
  "tools",
  "streaming",
  "vision",
  "embeddings",
  "rerank",
] as const

const PROVENANCE_OPTIONS: CapabilityProvenance[] = [
  "provider_declared",
  "model_documented",
  "endpoint_probed",
  "arc_integration_tested",
]

const EMPTY_PROVIDER: {
  name: string
  presetId: string
  kind: string
  locality: ProviderLocality
  base_url: string
  credential: string
  structured_output: StructuredOutput
  enabled: boolean
  modelId: string
  modelCapabilities: string[]
  modelProvenance: CapabilityProvenance
} = {
  name: "",
  presetId: "vllm",
  kind: "openai_compatible",
  locality: "local",
  base_url: "http://127.0.0.1:8000/v1",
  credential: "",
  structured_output: "json_object",
  enabled: false,
  modelId: "",
  modelCapabilities: ["text", "structured_json"],
  modelProvenance: "provider_declared",
}

export function SettingsView({ name }: { name: string }) {
  const [settings, setSettings] = useState<Settings | null>(null)
  const [credentials, setCredentials] = useState<{ reference: string; configured: boolean }[]>([])
  const [documents, setDocuments] = useState<{ document_id: string; source_path: string | null; status: string; source_sha256: string | null }[]>([])
  const [error, setError] = useState<ApiFailure | null>(null)
  const [notice, setNotice] = useState("")
  const [showOnboarding, setShowOnboarding] = useState(false)

  function reload(signal?: AbortSignal) {
    setError(null)
    Promise.all([workspaceSettings(name, signal), listCredentials(signal), listCorpus(name, signal)])
      .then(([next, credentialBody, corpusBody]) => {
        if (signal?.aborted) return
        setSettings(next as Settings)
        const listed = (credentialBody.credentials as { reference: string; configured: boolean }[] | undefined) ?? []
        setCredentials(listed)
        const docs = (corpusBody.documents as { document_id: string; source_path: string | null; status: string; source_sha256: string | null }[] | undefined) ?? []
        setDocuments(docs)
        
        const providers = ((next as Settings).providers || []) as ProviderRow[]
        const missing = providers.some((row) => row.status === "credential_missing")
        if (listed.length === 0 || missing) {
          setNotice("")
        }
      })
      .catch((reason: unknown) => {
        if (!signal?.aborted) setError(asFailure(reason))
      })
  }

  useEffect(() => {
    const controller = new AbortController()
    reload(controller.signal)
    return () => controller.abort()
  }, [name])

  return (
    <section>
      <div className="bar">
        <h1>Settings</h1>
        <a className="button quiet" href={`#/p/${name}`}>{name}</a>
      </div>
      {error ? <Alert failure={error} /> : null}
      {notice ? <p className="ok">{notice}</p> : null}
      {settings === null && error === null ? <p>Loading settings…</p> : null}
      {settings ? (
        <>
          <ResearchSourcesSection
            onSaved={(message) => {
              setNotice(message)
            }}
          />
          <section className="panel">
            <h2>Guided provider setup</h2>
            <p className="muted">Preset → credential → connectivity test → model → research budget → concurrency → review.</p>
            {!showOnboarding ? (
              <div className="actions">
                <button type="button" onClick={() => { setShowOnboarding(true); setNotice("") }}>
                  Open setup wizard
                </button>
              </div>
            ) : (
              <ProviderOnboardingWizard
                name={name}
                onDone={(message) => { setShowOnboarding(false); setError(null); setNotice(message); reload() }}
                onError={setError}
                onClose={() => setShowOnboarding(false)}
              />
            )}
          </section>
          <details className="settings-advanced" data-testid="settings-advanced">
            <summary>Advanced — providers, credentials, routing, and budgets</summary>
          <ProviderSection
            name={name}
            providers={settings.providers}
            onDone={(message) => { setNotice(message); reload() }}
            onError={setError}
          />
          <CredentialSection
            credentials={credentials}
            onDone={(message) => { setError(null); setNotice(message); reload() }}
            onError={(failure) => { setNotice(""); setError(failure) }}
          />
          <RouteSection name={name} settings={settings} onDone={(message) => { setNotice(message); reload() }} onError={setError} />
          <section className="panel">
            <h2>Budgets and permissions</h2>
            <p>{settings.execution.note}</p>
            <p>Experiment budget {settings.execution.experiment_budget}. This screen cannot raise it.</p>
            <ul>
              {Object.entries(settings.budgets).map(([key, value]) => <li key={key}>{key}: {value}</li>)}
            </ul>
            <p>Granted capability classes: {settings.permissions.capability_classes.join(", ") || "none"}</p>
            <p>Granted execution classes: {settings.permissions.execution_classes.join(", ") || "none"}</p>
            <p>Unavailable execution classes: {settings.execution.unavailable_classes.join(", ")}</p>
            <p className="muted">A grant on this page does not authorize experiment execution.</p>
            <CapabilityForm
              enabled={settings.capabilities.enabled}
              onSubmit={async (enabled) => {
                try {
                  await saveCapabilities(name, enabled)
                  setNotice("Capabilities saved.")
                  reload()
                } catch (reason) {
                  setError(asFailure(reason))
                }
              }}
            />
            <LiteratureSection
              settings={settings}
              onSave={async (sources) => {
                try {
                  await saveLiteratureGrants(name, sources)
                  setNotice("Literature source grants saved. Search stays fail-closed without grants.")
                  reload()
                } catch (reason) {
                  setError(asFailure(reason))
                }
              }}
              onSearch={async (query) => {
                try {
                  const body = await scholarlySearch(name, query)
                  const count = Array.isArray(body.papers) ? body.papers.length : 0
                  const status = String(body.status || body.code || "done")
                  setNotice(`Scholarly search: ${status} · ${count} paper(s). Sources: ${(body.enabled_connectors as string[] | undefined)?.join(", ") || "none"}.`)
                  return body
                } catch (reason) {
                  setError(asFailure(reason))
                  return null
                }
              }}
            />
          </section>
          </details>
          <CorpusSection
            documents={documents}
            onRegister={async (path) => {
              try {
                await registerCorpus(name, path)
                setNotice("Document registration finished.")
                reload()
              } catch (reason) {
                setError(asFailure(reason))
              }
            }}
            onRemove={async (documentId) => {
              try {
                await removeCorpus(name, documentId)
                setNotice("The index record was removed. The source file was kept.")
                reload()
              } catch (reason) {
                setError(asFailure(reason))
              }
            }}
          />
        </>
      ) : null}
    </section>
  )
}

function ProviderSection({ name, providers, onDone, onError }: { name: string; providers: ProviderRow[]; onDone: (message: string) => void; onError: (failure: ApiFailure) => void }) {
  const [draft, setDraft] = useState(EMPTY_PROVIDER)

  function applyPreset(presetId: string) {
    const preset = presetById(presetId)
    if (!preset) return
    setDraft((prev) => ({
      ...prev,
      presetId,
      kind: preset.kind,
      locality: preset.locality,
      base_url: preset.default_base_url || "",
      structured_output: preset.suggested_structured_output ?? prev.structured_output,
      modelCapabilities: prev.modelCapabilities.length ? prev.modelCapabilities : ["text", "structured_json"],
      modelProvenance: prev.modelProvenance || "provider_declared",
    }))
  }

  const activePreset = presetById(draft.presetId)
  const nativePresets = PROVIDER_PRESETS.filter((item) => item.group === "native")
  const hostedPresets = PROVIDER_PRESETS.filter((item) => item.group === "hosted" || item.group === "custom")
  const localPresets = PROVIDER_PRESETS.filter((item) => item.group === "local")

  return (
    <section className="panel">
      <h2>Providers</h2>
      <p className="muted">Choose a preset for native APIs, hosted gateways, or local inference, then save. Model IDs are set under Model routing. OpenRouter remains an OpenAI-compatible gateway — not a native Anthropic/Gemini adapter.</p>
      {providers.length === 0 ? <p className="muted">No providers are configured.</p> : null}
      <ul>
        {providers.map((item) => (
          <li key={item.name} data-testid={`provider-${item.name}`}>
            <strong>{item.name}</strong> · {item.kind} · {item.locality} · {item.status}
            <div className="muted">{item.detail}</div>
            <div>Credential reference {item.credential || "none"} · models {item.models.join(", ") || "none selected"}</div>
            <CapabilitySection registry={item.capability_registry} />
            <button type="button" className="quiet" onClick={() => {
              const firstModel = item.models[0] || Object.keys(item.models_config || {})[0] || ""
              const recorded = firstModel ? item.models_config?.[firstModel] : undefined
              setDraft({
                name: item.name,
                presetId: "",
                kind: item.kind,
                locality: (item.locality === "remote" ? "remote" : "local") as ProviderLocality,
                base_url: item.base_url || "",
                credential: item.credential || "",
                structured_output: item.structured_output || "json_schema",
                enabled: item.granted,
                modelId: firstModel,
                modelCapabilities: recorded?.capabilities?.length ? recorded.capabilities : ["text", "structured_json"],
                modelProvenance: (recorded?.capability_provenance?.text as CapabilityProvenance)
                  || (recorded?.capability_provenance?.structured_json as CapabilityProvenance)
                  || "provider_declared",
              })
            }}>Edit</button>
            <button type="button" onClick={() => {
              testProvider(name, item.name).then((body) => {
                const provider = body.provider as ProviderRow
                onDone(`${item.name}: ${provider.status}. ${provider.detail}`)
              }).catch((reason: unknown) => onError(asFailure(reason)))
            }}>Test configuration</button>
          </li>
        ))}
      </ul>
      <form onSubmit={(event) => {
        event.preventDefault()
        const body: Record<string, unknown> = {
          kind: draft.kind,
          locality: draft.locality,
          base_url: draft.base_url.trim() || null,
          credential: draft.credential.trim() || null,
          enabled: draft.enabled,
        }
        if (draft.kind === "openai_compatible") {
          body.structured_output = draft.structured_output
        }
        const modelId = draft.modelId.trim()
        if (modelId && draft.modelCapabilities.length > 0) {
          const provenance: Record<string, string> = {}
          for (const capability of draft.modelCapabilities) {
            provenance[capability] = draft.modelProvenance
          }
          const previous = providers.find((item) => item.name === draft.name.trim())?.models_config || {}
          body.models = {
            ...previous,
            [modelId]: {
              capabilities: draft.modelCapabilities,
              capability_provenance: provenance,
            },
          }
        }
        saveProvider(name, draft.name.trim(), body).then(() => {
          setDraft(EMPTY_PROVIDER)
          onDone("Provider configuration saved.")
        }).catch((reason: unknown) => onError(asFailure(reason)))
      }}>
        <h3>{draft.name ? "Edit provider" : "Add provider"}</h3>
        <label htmlFor="provider-preset">Preset</label>
        <select
          id="provider-preset"
          value={draft.presetId}
          onChange={(event) => applyPreset(event.target.value)}
        >
          <option value="">Custom (manual fields)</option>
          <optgroup label="Native (Anthropic / Gemini protocol)">
            {nativePresets.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </optgroup>
          <optgroup label="Hosted (remote API or gateway)">
            {hostedPresets.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </optgroup>
          <optgroup label="Local (loopback inference)">
            {localPresets.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </optgroup>
        </select>
        {activePreset ? <p className="muted">{activePreset.note}{activePreset.credential_required ? " API key required." : " No API key required."}</p> : null}
        <label htmlFor="provider-name">Name</label>
        <input id="provider-name" value={draft.name} onChange={(event) => setDraft({ ...draft, name: event.target.value })} />
        <label htmlFor="provider-kind">Kind</label>
        <select id="provider-kind" value={draft.kind} onChange={(event) => setDraft({ ...draft, kind: event.target.value })}>
          <option value="openai_compatible">openai_compatible</option>
          <option value="anthropic">anthropic (native Messages API)</option>
          <option value="gemini">gemini (native generateContent)</option>
          <option value="scripted">scripted</option>
        </select>
        <label htmlFor="provider-locality">Locality</label>
        <select id="provider-locality" value={draft.locality} onChange={(event) => setDraft({ ...draft, locality: event.target.value as ProviderLocality })}>
          <option value="local">local</option>
          <option value="remote">remote</option>
        </select>
        <label htmlFor="provider-url">Base URL</label>
        <input
          id="provider-url"
          value={draft.base_url}
          onChange={(event) => setDraft({ ...draft, base_url: event.target.value, presetId: "" })}
          placeholder={
            draft.kind === "anthropic"
              ? (draft.locality === "remote" ? "empty = https://api.anthropic.com" : "http://127.0.0.1:… (native Messages proxy)")
              : draft.kind === "gemini"
                ? (draft.locality === "remote" ? "empty = https://generativelanguage.googleapis.com" : "http://127.0.0.1:… (native Gemini proxy)")
                : (draft.locality === "remote" ? "https://…/v1 (empty = OpenAI default when applicable)" : "http://127.0.0.1:…/v1")
          }
        />
        <label htmlFor="provider-credential">Credential reference</label>
        <input id="provider-credential" value={draft.credential} onChange={(event) => setDraft({ ...draft, credential: event.target.value })} autoComplete="off" placeholder="Reference name only — never paste the secret here" />
        {draft.kind === "openai_compatible" ? (
          <>
            <label htmlFor="provider-structured">Structured output mode</label>
            <select
              id="provider-structured"
              value={draft.structured_output}
              onChange={(event) => setDraft({ ...draft, structured_output: event.target.value as StructuredOutput })}
            >
              <option value="json_schema">json_schema (hosted APIs)</option>
              <option value="json_object">json_object (many local servers)</option>
            </select>
            <p className="muted">ARC still validates JSON against the graph schema. Local Ollama/LM Studio/vLLM often need json_object.</p>
          </>
        ) : null}
        {draft.kind === "anthropic" || draft.kind === "gemini" ? (
          <p className="muted">
            Native adapters use protocol-native structured JSON extraction. OpenAI structured_output modes do not apply.
            Do not point this kind at OpenRouter — use openai_compatible + OpenRouter preset for gateway routes.
          </p>
        ) : null}
        <fieldset data-testid="model-capability-editor">
          <legend>Model capability declaration (operator)</legend>
          <p className="muted">Distinct from connectivity probes. Do not mark endpoint_probed or arc_integration_tested unless that work actually happened. Adapter support is separate and shown on each provider row.</p>
          <label htmlFor="provider-model-id">Model id</label>
          <input id="provider-model-id" value={draft.modelId} onChange={(event) => setDraft({ ...draft, modelId: event.target.value })} placeholder="e.g. gpt-4o-mini (optional until declaring)" />
          <div>
            {MODEL_CAPABILITY_NAMES.map((capability) => (
              <label key={capability} style={{ display: "inline-block", marginRight: "0.75rem" }}>
                <input
                  type="checkbox"
                  checked={draft.modelCapabilities.includes(capability)}
                  onChange={(event) => {
                    const next = event.target.checked
                      ? [...draft.modelCapabilities, capability]
                      : draft.modelCapabilities.filter((item) => item !== capability)
                    setDraft({ ...draft, modelCapabilities: next })
                  }}
                />{" "}
                {capability}
              </label>
            ))}
          </div>
          <label htmlFor="provider-provenance">Provenance for selected capabilities</label>
          <select
            id="provider-provenance"
            value={draft.modelProvenance}
            onChange={(event) => setDraft({ ...draft, modelProvenance: event.target.value as CapabilityProvenance })}
          >
            {PROVENANCE_OPTIONS.map((item) => (
              <option key={item} value={item}>{item}</option>
            ))}
          </select>
        </fieldset>
        <label><input type="checkbox" checked={draft.enabled} onChange={(event) => setDraft({ ...draft, enabled: event.target.checked })} /> Enabled for use</label>
        <div className="actions"><button type="submit">Save provider</button></div>
      </form>
    </section>
  )
}

function CapabilitySection({ registry }: { registry?: CapabilityRegistry }) {
  if (!registry) return null
  return (
    <div className="capability-registry" data-testid="capability-registry">
      <div>
        <strong>Adapter implements</strong>: {registry.adapter_implements.join(", ") || "none"}
      </div>
      <p className="muted">{registry.adapter_note}</p>
      <p className="muted">{registry.connectivity_vs_capabilities}</p>
      {registry.models.length === 0 ? (
        <p className="muted">No routed models yet — set model ids under Model routing, then declare capabilities here.</p>
      ) : (
        <ul>
          {registry.models.map((model) => (
            <li key={`${model.provider}/${model.model}`}>
              <strong>{model.model}</strong>
              {" · "}
              source {model.record_source}
              {" · "}
              model [{model.model_capabilities.join(", ") || "none"}]
              {" · "}
              unknown [{model.unknown_capabilities.join(", ")}]
              <ul>
                {model.capabilities.map((entry) => (
                  <li key={entry.capability}>
                    {entry.capability}: {entry.status}
                    {entry.provenance ? ` · ${entry.provenance}` : ""}
                    {entry.source === "operator_declared" ? " · operator" : entry.source === "adapter_default" ? " · adapter default" : " · unknown"}
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function CredentialSection({ credentials, onDone, onError }: { credentials: { reference: string; configured: boolean }[]; onDone: (message: string) => void; onError: (failure: ApiFailure) => void }) {
  const [reference, setReference] = useState("")
  const [secret, setSecret] = useState("")
  const [replace, setReplace] = useState(false)
  const [saving, setSaving] = useState(false)
  async function submit(event: FormEvent) {
    event.preventDefault()
    const ref = reference.trim()
    const value = secret.trim()
    if (!ref) {
      onError({ status: 400, code: "invalid_reference", message: "Enter a credential reference name (e.g. openai_key).", fields: ["reference"] })
      return
    }
    if (!value) {
      onError({
        status: 400,
        code: "invalid_value",
        message: "Secret is empty. Paste the API key into Secret, then save. Checking Replace alone does nothing.",
        fields: ["secret"],
      })
      return
    }
    if (value !== secret) {
      onError({
        status: 400,
        code: "invalid_value",
        message: "Remove leading/trailing spaces from the secret, then save again.",
        fields: ["secret"],
      })
      return
    }
    setSaving(true)
    try {
      const body = await storeCredential(ref, value, replace || credentials.some((item) => item.reference === ref))
      if (body && body.ok === false) {
        onError({
          status: 400,
          code: String(body.code || "store_failed"),
          message: String(body.message || "Credential was not stored"),
          fields: body.reference ? [String(body.reference)] : [],
        })
        return
      }
      // Authoritative success is the write response (`configured: true`). Secrets are
      // write-only — never infer failure from inability to read the secret back.
      const writeConfigured = body?.configured === true
      const listed = await listCredentials()
      const rows = (listed.credentials as { reference: string; configured: boolean }[] | undefined) ?? []
      const listedConfigured = rows.some((item) => item.reference === ref && item.configured)
      if (!writeConfigured && !listedConfigured) {
        onError({
          status: 500,
          code: "store_not_visible",
          message: "Credential save did not report configured status. Try again or restart arc ui.",
          fields: ["reference"],
        })
        return
      }
      setSecret("")
      setReference("")
      setReplace(false)
      onDone(
        replace
          ? "Credential replaced. Reference is configured (secret stays write-only)."
          : listedConfigured
            ? "Credential stored and verified."
            : "Credential stored. Reference is configured (secret stays write-only).",
      )
    } catch (reason: unknown) {
      onError(asFailure(reason))
    } finally {
      setSaving(false)
    }
  }
  return (
    <section className="panel">
      <h2>Credentials</h2>
      <p className="muted">Stored values are write-only. Paste the API key in Secret — Replace only overwrites an existing name.</p>
      {credentials.length === 0 ? <p data-testid="credentials-empty">No credential is configured.</p> : (
        <ul data-testid="credentials-list">
          {credentials.map((item) => (
            <li key={item.reference}>
              {item.reference} · {item.configured ? "configured" : "missing"}
              <button type="button" className="quiet" onClick={() => {
                deleteCredential(item.reference).then(() => onDone("Credential deleted.")).catch((reason: unknown) => onError(asFailure(reason)))
              }}>Delete</button>
            </li>
          ))}
        </ul>
      )}
      <form onSubmit={(event) => void submit(event)}>
        <label htmlFor="credential-reference">Reference</label>
        <input id="credential-reference" value={reference} onChange={(event) => setReference(event.target.value)} autoComplete="off" />
        <label htmlFor="credential-secret">Secret</label>
        <input id="credential-secret" type="password" value={secret} onChange={(event) => setSecret(event.target.value)} autoComplete="new-password" />
        <label><input type="checkbox" checked={replace} onChange={(event) => setReplace(event.target.checked)} /> Replace an existing credential</label>
        <div className="actions">
          <button type="submit" disabled={saving || reference.trim() === "" || secret.trim() === ""}>
            {saving ? "Saving…" : "Save credential"}
          </button>
        </div>
      </form>
    </section>
  )
}

function RouteSection({ name, settings, onDone, onError }: { name: string; settings: Settings; onDone: (message: string) => void; onError: (failure: ApiFailure) => void }) {
  const current = settings.routing[0]
  const [role, setRole] = useState(current?.role || "default")
  const [provider, setProvider] = useState(current?.provider || "")
  const [model, setModel] = useState(current?.model || "")
  const [fallbackProvider, setFallbackProvider] = useState(current?.fallbacks[0]?.provider || "")
  const [fallbackModel, setFallbackModel] = useState(current?.fallbacks[0]?.model || "")
  return (
    <section className="panel">
      <h2>Model routing</h2>
      {settings.routing.length === 0 ? <p className="muted">No route is configured.</p> : (
        <ul>
          {settings.routing.map((item) => (
            <li key={item.role}>{item.role}: {item.provider} / {item.model}{item.fallbacks.length ? ` · fallback ${item.fallbacks.map((entry) => `${entry.provider}/${entry.model}`).join(", ")}` : ""}</li>
          ))}
        </ul>
      )}
      <form onSubmit={(event) => {
        event.preventDefault()
        saveRoute(name, {
          role,
          provider,
          model,
          fallback_provider: fallbackProvider || null,
          fallback_model: fallbackModel || null,
          fallback_on: fallbackProvider ? ["timeout", "connection"] : [],
        }).then(() => onDone("Route saved.")).catch((reason: unknown) => onError(asFailure(reason)))
      }}>
        <label htmlFor="route-role">Role</label>
        <input id="route-role" value={role} onChange={(event) => setRole(event.target.value)} />
        <label htmlFor="route-provider">Provider</label>
        <select id="route-provider" value={provider} onChange={(event) => setProvider(event.target.value)}>
          <option value="">Select a provider</option>
          {settings.providers.map((item) => <option key={item.name} value={item.name}>{item.name} ({item.status})</option>)}
        </select>
        <label htmlFor="route-model">Model</label>
        <input id="route-model" value={model} onChange={(event) => setModel(event.target.value)} />
        <label htmlFor="fallback-provider">Fallback provider</label>
        <input id="fallback-provider" value={fallbackProvider} onChange={(event) => setFallbackProvider(event.target.value)} />
        <label htmlFor="fallback-model">Fallback model</label>
        <input id="fallback-model" value={fallbackModel} onChange={(event) => setFallbackModel(event.target.value)} />
        <div className="actions"><button type="submit">Save route</button></div>
      </form>
    </section>
  )
}

function ResearchSourcesSection({ onSaved }: { onSaved: (message: string) => void }) {
  const [prefs, setPrefs] = useState<ResearchSourcePrefs>(() => readResearchSourcePrefs())

  return (
    <section className="panel" data-testid="research-sources-settings">
      <h2>Research sources</h2>
      <p className="muted">
        Corpus stays product-owned whenever documents are indexed. Scholarly connectors are
        configured under Literature grants. Here you only enable or disable uploads and web use
        for the Research composer.
      </p>
      <form
        onSubmit={(event: FormEvent) => {
          event.preventDefault()
          writeResearchSourcePrefs(prefs)
          onSaved("Research source preferences saved.")
        }}
      >
        <label>
          <input
            type="checkbox"
            checked={prefs.uploads}
            onChange={(event) => setPrefs((current) => ({ ...current, uploads: event.target.checked }))}
          />{" "}
          Allow file uploads from Research chat
        </label>
        <label>
          <input
            type="checkbox"
            checked={prefs.web}
            onChange={(event) => setPrefs((current) => ({ ...current, web: event.target.checked }))}
          />{" "}
          Allow web / literature connectors during research
        </label>
        <p className="muted">Local corpus indexing remains on whenever documents exist in this workspace.</p>
        <div className="actions">
          <button type="submit">Save research sources</button>
        </div>
      </form>
    </section>
  )
}

function CapabilityForm({ enabled, onSubmit }: { enabled: string[]; onSubmit: (enabled: string[]) => void }) {
  const [literature, setLiterature] = useState(enabled.includes("literature_review"))
  return (
    <form onSubmit={(event) => {
      event.preventDefault()
      const next = enabled.filter((item) => item !== "literature_review")
      if (literature) next.push("literature_review")
      onSubmit(next)
    }}>
      <label><input type="checkbox" checked={literature} onChange={(event) => setLiterature(event.target.checked)} /> literature review</label>
      <p className="muted">Local corpus search needs a catalog. Online paper search needs literature source grants below.</p>
      <div className="actions"><button type="submit">Save capabilities</button></div>
    </form>
  )
}

const SCHOLARLY_SOURCES = ["arxiv", "openalex", "crossref"] as const

function LiteratureSection({
  settings,
  onSave,
  onSearch,
}: {
  settings: Settings
  onSave: (sources: string[]) => void | Promise<void>
  onSearch: (query: string) => Promise<Record<string, unknown> | null>
}) {
  const granted = new Set(settings.permissions.literature_sources || [])
  const [selected, setSelected] = useState(() => SCHOLARLY_SOURCES.filter((item) => granted.has(item)))
  const [query, setQuery] = useState("")
  const [hits, setHits] = useState<{ title?: string; doi?: string; arxiv_id?: string; connector_id?: string }[]>([])
  const [pending, setPending] = useState(false)

  useEffect(() => {
    const next = new Set(settings.permissions.literature_sources || [])
    setSelected(SCHOLARLY_SOURCES.filter((item) => next.has(item)))
  }, [settings.permissions.literature_sources])

  return (
    <div className="literature-grants" data-testid="literature-grants">
      <h3>Online paper sources</h3>
      <p className="muted">
        {settings.scholarly?.note
          || "Fail-closed: grant arxiv / openalex / crossref explicitly. No grant means no scholarly HTTP."}
      </p>
      <p className="muted">
        Live connectors {settings.scholarly?.live_connectors_enabled ? "enabled" : "disabled"} by product flags.
      </p>
      <form
        onSubmit={(event) => {
          event.preventDefault()
          void onSave(selected)
        }}
      >
        {SCHOLARLY_SOURCES.map((source) => (
          <label key={source}>
            <input
              type="checkbox"
              checked={selected.includes(source)}
              onChange={(event) => {
                setSelected((prev) =>
                  event.target.checked ? [...prev, source] : prev.filter((item) => item !== source),
                )
              }}
            />{" "}
            {source}
          </label>
        ))}
        <div className="actions"><button type="submit">Save literature grants</button></div>
      </form>
      <form
        onSubmit={async (event) => {
          event.preventDefault()
          const trimmed = query.trim()
          if (!trimmed) return
          setPending(true)
          try {
            const body = await onSearch(trimmed)
            const papers = (body?.papers as { title?: string; doi?: string; arxiv_id?: string; connector_id?: string }[] | undefined) || []
            setHits(papers.slice(0, 8))
          } finally {
            setPending(false)
          }
        }}
      >
        <label htmlFor="scholarly-query">Search authorized paper sources</label>
        <input
          id="scholarly-query"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="e.g. LoRA low-rank adaptation"
        />
        <div className="actions">
          <button type="submit" disabled={pending || selected.length === 0}>
            {pending ? "Searching…" : "Search papers"}
          </button>
        </div>
      </form>
      {hits.length > 0 ? (
        <ul className="event-snip">
          {hits.map((item, index) => (
            <li key={`${item.doi || item.arxiv_id || item.title || "hit"}-${index}`}>
              <strong>{item.title || "Untitled"}</strong>
              <span className="muted">
                {" "}
                · {item.connector_id || "source"}
                {item.doi ? ` · ${item.doi}` : ""}
                {item.arxiv_id ? ` · arXiv:${item.arxiv_id}` : ""}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

function CorpusSection({ documents, onRegister, onRemove }: { documents: { document_id: string; source_path: string | null; status: string; source_sha256: string | null }[]; onRegister: (path: string) => void; onRemove: (documentId: string) => void }) {
  const [path, setPath] = useState("")
  return (
    <section className="panel">
      <h2>Local corpus</h2>
      {documents.length === 0 ? <p className="muted">No documents are indexed.</p> : (
        <ul>
          {documents.map((item) => (
            <li key={item.document_id}>
              {item.source_path || "path not stored"} · {item.status} · {item.source_sha256 || "no source hash"}
              <button type="button" className="quiet" onClick={() => onRemove(item.document_id)}>Remove index record</button>
            </li>
          ))}
        </ul>
      )}
      <form onSubmit={(event) => { event.preventDefault(); onRegister(path.trim()); setPath("") }}>
        <label htmlFor="corpus-path">Workspace-relative path</label>
        <input id="corpus-path" value={path} onChange={(event) => setPath(event.target.value)} />
        <div className="actions"><button type="submit">Register document</button></div>
      </form>
    </section>
  )
}
