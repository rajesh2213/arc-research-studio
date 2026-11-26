export { ResultsPanel, type ResultsPanelProps } from "./ResultsPanel"
export { useProgramResults } from "./useProgramResults"
export { aggregateProgramResults, type AggregateProgramResultsInput } from "./aggregate"
export type { ProgramResultsAggregate, ResultsFinding } from "./types"
export {
  PROVENANCE_KIND_LABELS,
  PROVENANCE_KIND_NOTES,
  provenanceBadgeClass,
  type ProvenanceKind,
} from "./provenance"
export { ProvenanceChip } from "./ProvenanceChip"
export {
  planLifecycleBadgeClass,
  planLifecycleFootnote,
  planLifecycleLabel,
} from "./planLifecycle"
export {
  dedupeExecutionResultsSyntheses,
  executionResultsPresentationKey,
  shouldSkipDuplicateExecutionResultsMessage,
} from "./dedupe"