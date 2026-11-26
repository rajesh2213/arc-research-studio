import type { StructuredOutput } from "../providerPresets"

export type WizardStepId =
  | "preset"
  | "credential"
  | "test"
  | "model"
  | "budget"
  | "concurrency"
  | "review"

export type ProviderLocality = "local" | "remote"

export type WizardDraft = {
  presetId: string
  providerName: string
  kind: string
  locality: ProviderLocality
  baseUrl: string
  structuredOutput: StructuredOutput
  credentialRef: string
  credentialSecret: string
  modelId: string
  routeRole: string
  maxSpendUsd: number
  maxConcurrentRuns: number
  acknowledgeConcurrency: boolean
  enabled: boolean
  testStatus: string
  testDetail: string
}

export const WIZARD_STEPS: { id: WizardStepId; title: string }[] = [
  { id: "preset", title: "Provider preset" },
  { id: "credential", title: "Credential" },
  { id: "test", title: "Connectivity" },
  { id: "model", title: "Model & route" },
  { id: "budget", title: "Research budget" },
  { id: "concurrency", title: "Concurrency" },
  { id: "review", title: "Review" },
]

export const EMPTY_WIZARD_DRAFT: WizardDraft = {
  presetId: "",
  providerName: "",
  kind: "openai_compatible",
  locality: "remote",
  baseUrl: "",
  structuredOutput: "json_schema",
  credentialRef: "",
  credentialSecret: "",
  modelId: "",
  routeRole: "default",
  maxSpendUsd: 5,
  maxConcurrentRuns: 1,
  acknowledgeConcurrency: false,
  enabled: true,
  testStatus: "",
  testDetail: "",
}