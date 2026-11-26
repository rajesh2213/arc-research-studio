"""Optional canonical-chunk provenance checks for graph evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from knowledge_graph.models import GraphRelationship


class ChunkProvenanceLookup(Protocol):
    """Batch lookup of persisted corpus chunks for a paper.

    Implementations must return only chunks that belong to ``paper_id``.
    Missing chunk IDs are omitted from the mapping (not an infrastructure error).
    """

    def get_chunks_by_ids(
        self,
        paper_id: str,
        chunk_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]: ...


def validate_relationship_chunk_provenance(
    relationship: GraphRelationship,
    *,
    paper_id: str,
    persisted_chunks: Mapping[str, dict[str, Any]],
) -> None:
    """Raise ``ValueError`` when evidence does not match persisted chunk rows.

    ``persisted_chunks`` maps chunk_id → metadata that must include ``paper_id``
    and may include ``page_start`` / ``page_end``.
    """
    rel_label = (
        f"{relationship.relationship_type.value} "
        f"({relationship.source_id} -> {relationship.target_id})"
    )
    for evidence in relationship.evidence:
        if evidence.paper_id != paper_id:
            raise ValueError(
                f"{rel_label}: evidence paper_id {evidence.paper_id!r} "
                f"does not match extraction paper {paper_id!r}"
            )

        stored = persisted_chunks.get(evidence.chunk_id)
        if stored is None:
            raise ValueError(
                f"{rel_label}: evidence references unknown persisted chunk "
                f"{evidence.chunk_id!r} for paper {paper_id!r}"
            )

        stored_paper = stored.get("paper_id")
        if stored_paper is not None and str(stored_paper) != paper_id:
            raise ValueError(
                f"{rel_label}: persisted chunk {evidence.chunk_id!r} belongs to "
                f"paper {stored_paper!r}, not {paper_id!r}"
            )

        stored_start = stored.get("page_start")
        stored_end = stored.get("page_end")
        if (
            evidence.page_start is not None
            and evidence.page_end is not None
            and stored_start is not None
            and stored_end is not None
            and (
                int(stored_start) != evidence.page_start
                or int(stored_end) != evidence.page_end
            )
        ):
            raise ValueError(
                f"{rel_label}: evidence page range "
                f"{evidence.page_start}-{evidence.page_end} does not match "
                f"persisted chunk {evidence.chunk_id!r} pages "
                f"{stored_start}-{stored_end}"
            )
