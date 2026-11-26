import { PROVENANCE_KIND_LABELS, PROVENANCE_KIND_NOTES, provenanceBadgeClass, type ProvenanceKind } from "./provenance"

export function ProvenanceChip({ kind }: { kind: ProvenanceKind }) {
  const note = PROVENANCE_KIND_NOTES[kind]
  return (
    <span
      className={`badge ${provenanceBadgeClass(kind)}`}
      title={note}
      data-testid={`provenance-${kind}`}
    >
      {PROVENANCE_KIND_LABELS[kind]}
    </span>
  )
}