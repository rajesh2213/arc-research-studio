

export type StructuredOutput = "json_schema" | "json_object"

export type ProviderKind = "openai_compatible" | "anthropic" | "gemini"

export type ProviderPreset = {
  id: string
  label: string
  locality: "local" | "remote"
  kind: ProviderKind
  default_base_url: string | null
  
  suggested_structured_output: StructuredOutput | null
  credential_required: boolean
  note: string
  group: "hosted" | "local" | "custom" | "native"
}


export const PROVIDER_PRESETS: ProviderPreset[] = [
  {
    id: "openai",
    label: "OpenAI",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: null,
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted direct API. Leave base URL empty for the default OpenAI v1 endpoint.",
  },
  {
    id: "anthropic_native",
    label: "Anthropic (native)",
    locality: "remote",
    kind: "anthropic",
    default_base_url: null,
    suggested_structured_output: null,
    credential_required: true,
    group: "native",
    note: "Direct Anthropic Messages API (native). Not an OpenAI-compatible gateway — use OpenRouter for gateway routes. OpenAI structured_output modes do not apply.",
  },
  {
    id: "gemini_native",
    label: "Gemini (native)",
    locality: "remote",
    kind: "gemini",
    default_base_url: null,
    suggested_structured_output: null,
    credential_required: true,
    group: "native",
    note: "Direct Gemini generateContent API (native). Not an OpenAI-compatible gateway — use OpenRouter for gateway routes. OpenAI structured_output modes do not apply.",
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: "https://openrouter.ai/api/v1",
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted multi-model gateway (OpenAI-compatible), including Anthropic/Gemini proxy routes.",
  },
  {
    id: "deepseek",
    label: "DeepSeek",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: "https://api.deepseek.com/v1",
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted DeepSeek API.",
  },
  {
    id: "groq",
    label: "Groq",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: "https://api.groq.com/openai/v1",
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted Groq inference.",
  },
  {
    id: "together",
    label: "Together",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: "https://api.together.xyz/v1",
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted Together AI API.",
  },
  {
    id: "fireworks",
    label: "Fireworks",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: "https://api.fireworks.ai/inference/v1",
    suggested_structured_output: "json_schema",
    credential_required: true,
    group: "hosted",
    note: "Hosted Fireworks AI API.",
  },
  {
    id: "custom_openai_compatible",
    label: "Custom OpenAI-compatible",
    locality: "remote",
    kind: "openai_compatible",
    default_base_url: null,
    suggested_structured_output: "json_schema",
    credential_required: false,
    group: "custom",
    note: "Any remote OpenAI-compatible HTTPS endpoint; you supply base URL.",
  },
  {
    id: "ollama",
    label: "Ollama",
    locality: "local",
    kind: "openai_compatible",
    default_base_url: "http://127.0.0.1:11434/v1",
    suggested_structured_output: "json_object",
    credential_required: false,
    group: "local",
    note: "Local Ollama. Prefer json_object when schema mode is unsupported.",
  },
  {
    id: "lm_studio",
    label: "LM Studio",
    locality: "local",
    kind: "openai_compatible",
    default_base_url: "http://127.0.0.1:1234/v1",
    suggested_structured_output: "json_object",
    credential_required: false,
    group: "local",
    note: "Local LM Studio server.",
  },
  {
    id: "vllm",
    label: "vLLM",
    locality: "local",
    kind: "openai_compatible",
    default_base_url: "http://127.0.0.1:8000/v1",
    suggested_structured_output: "json_object",
    credential_required: false,
    group: "local",
    note: "Local vLLM OpenAI server.",
  },
]

export function presetById(id: string): ProviderPreset | undefined {
  return PROVIDER_PRESETS.find((item) => item.id === id)
}
