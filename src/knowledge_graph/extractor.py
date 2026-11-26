"""LLM-backed extraction of research graph entities and relationships."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable

from knowledge_graph.ids import stable_hash
from knowledge_graph.models import (
    EntityType,
    Evidence,
    GraphEntity,
    GraphRelationship,
    RelationshipType,
    validate_relationship_types,
)


def normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def deterministic_entity_id(
    entity_type: EntityType,
    canonical_name: str,
    paper_id: str,
) -> str:
    # Preserve the existing paper catalog ID.
    if entity_type == EntityType.PAPER:
        return paper_id

    digest = hashlib.sha256(
        canonical_name.casefold().strip().encode("utf-8")
    ).hexdigest()[:24]
    return f"{entity_type.value.lower()}_{digest}"


def build_extraction_prompt(
    paper_id: str,
    paper_title: str,
    chunks: list[dict[str, Any]],
) -> str:
    source = [
        {
            "chunk_id": chunk["chunk_id"],
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "text": chunk["text"],
        }
        for chunk in chunks
    ]

    return f"""
Extract a research knowledge graph from the supplied paper passages.
PAPER ID: {paper_id}
PAPER TITLE: {paper_title}

Return one JSON object with:
{{
  "entities": [
    {{
      "local_id": "e1",
      "type": "Method",
      "canonical_name": "actual method name",
      "attributes": {{}}
    }}
  ],
  "relationships": [
    {{
      "source_local_id": "paper",
      "type": "INTRODUCES",
      "target_local_id": "e1",
      "confidence": null,
      "evidence": [
        {{
          "chunk_id": "actual supplied chunk ID",
          "quote": "verbatim supporting excerpt",
          "role": "general"
        }}
      ]
    }}
  ]
}}

Allowed entity types:
Paper, Method, Dataset, Metric, Claim, Limitation.

Allowed relationship types:
INTRODUCES, EXTENDS, USES, EVALUATES_ON, REPORTS,
IDENTIFIES_LIMITATION, SUPPORTS, CONTRADICTS.

Rules:
- Use only facts supported by the supplied passages.
- Include the paper entity using local_id "paper" (type Paper).
- Use "paper" as the source for paper-level relationships.
- Do not invent entities, IDs, quotes, datasets, or relationships.
- Every relationship must refer to an existing local entity.
- Quotes must be verbatim excerpts from the specified chunk.
- Use an empty attributes object if no attributes are supported.
- Do not infer that two findings contradict each other merely because
  their conclusions differ.
- CONTRADICTS requires two Claim endpoints and at least two evidence
  items with roles "source_claim" and "target_claim" citing distinct quotes.
- evidence must be an array; do not reuse one quote for both CONTRADICTS sides.
- Return empty arrays if no supported graph facts can be extracted.
- Return JSON only.

PASSAGES:
{json.dumps(source, ensure_ascii=False)}
""".strip()


def _parse_evidence_list(
    item: dict[str, Any],
    *,
    paper_id: str,
    chunk_by_id: dict[str, dict[str, Any]],
) -> tuple[Evidence, ...]:
    """Accept evidence[] or legacy single evidence_chunk_id / evidence_quote."""
    raw_list = item.get("evidence")
    if raw_list is None:
        chunk_id = item.get("evidence_chunk_id")
        quote = item.get("evidence_quote")
        role = item.get("evidence_role", "general")
        raw_list = [
            {"chunk_id": chunk_id, "quote": quote, "role": role},
        ]

    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("Relationship evidence must be a non-empty list.")

    evidence_items: list[Evidence] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            raise ValueError("Evidence entry must be an object.")
        chunk_id = entry.get("chunk_id")
        quote = entry.get("quote")
        role = entry.get("role", "general")

        if chunk_id not in chunk_by_id:
            raise ValueError(f"Relationship references an unknown chunk ID: {chunk_id}")
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("Evidence quote is required.")

        entry_paper = entry.get("paper_id")
        if entry_paper is not None and str(entry_paper).strip() != paper_id:
            raise ValueError(
                f"Evidence paper_id {entry_paper!r} does not match "
                f"extraction paper {paper_id!r}"
            )

        chunk = chunk_by_id[chunk_id]
        chunk_paper = chunk.get("paper_id")
        if chunk_paper is not None and str(chunk_paper) != paper_id:
            raise ValueError(
                f"Evidence chunk {chunk_id!r} belongs to paper {chunk_paper!r}, "
                f"not {paper_id!r}"
            )

        normalized_text = normalize_quote(chunk["text"])
        normalized_quote = normalize_quote(quote)
        if normalized_quote not in normalized_text:
            raise ValueError("Evidence quote does not match any chunk text.")

        evidence_items.append(
            Evidence(
                paper_id=paper_id,
                chunk_id=str(chunk_id),
                quote=quote,
                page_start=chunk.get("page_start"),
                page_end=chunk.get("page_end"),
                role=str(role or "general"),
            )
        )
    return tuple(evidence_items)


def extract_graph(
    *,
    paper_id: str,
    paper_title: str,
    chunks: list[dict[str, Any]],
    generate_json: Callable[[str], str],
    strict: bool = True,
    relationship_errors: list[str] | None = None,
) -> tuple[list[GraphEntity], list[GraphRelationship]]:
    if not paper_id.strip():
        raise ValueError("Paper ID is required")
    if not chunks:
        return [], []

    chunk_by_id: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")
        if not chunk_id or not isinstance(text, str):
            raise ValueError("Invalid chunk data")
        if chunk_id in chunk_by_id:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")
        chunk_by_id[str(chunk_id)] = chunk

    prompt = build_extraction_prompt(paper_id, paper_title, chunks)
    try:
        raw = generate_json(prompt)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Graph extraction generator failed: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Extractor returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Invalid JSON response")

    raw_entities = payload.get("entities")
    raw_relationships = payload.get("relationships")
    if not isinstance(raw_entities, list):
        raise ValueError("Entities must be a list")
    if not isinstance(raw_relationships, list):
        raise ValueError("Relationships must be a list")

    entities: dict[str, GraphEntity] = {
        "paper": GraphEntity(
            id=paper_id,
            entity_type=EntityType.PAPER,
            canonical_name=paper_title,
            attributes={},
        )
    }

    for item in raw_entities:
        if not isinstance(item, dict):
            raise ValueError("Entity must be a dictionary")

        local_id = item.get("local_id")
        if not isinstance(local_id, str) or not local_id.strip():
            raise ValueError("Entity local_id is required.")
        if local_id == "paper":
            # Catalog paper is already registered; ignore LLM redefinition.
            continue
        if local_id in entities:
            raise ValueError(f"Duplicate local ID: {local_id}")

        try:
            entity_type = EntityType(item["type"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unknown or missing entity type: {item.get('type')}") from exc

        if entity_type == EntityType.PAPER:
            raise ValueError(
                "Do not invent Paper entities; use local_id 'paper' for the catalog paper."
            )

        name = item.get("canonical_name")
        attributes = item.get("attributes", {})
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Entity canonical_name is required.")
        if not isinstance(attributes, dict):
            raise ValueError("Entity attributes must be an object.")

        entity_id = deterministic_entity_id(entity_type, name, paper_id)
        entities[local_id] = GraphEntity(
            id=entity_id,
            entity_type=entity_type,
            canonical_name=name.strip(),
            attributes=attributes,
        )

    relationships: list[GraphRelationship] = []
    entity_by_id = {entity.id: entity for entity in entities.values()}

    for item in raw_relationships:
        candidate_label = "relationship"
        try:
            if not isinstance(item, dict):
                raise ValueError("Relationship must be a dictionary")

            source_local = item.get("source_local_id")
            target_local = item.get("target_local_id")
            rel_type_raw = item.get("type")
            candidate_label = (
                f"{rel_type_raw or '?'} ({source_local!r} -> {target_local!r})"
            )
            if source_local not in entities or target_local not in entities:
                raise ValueError(
                    f"{candidate_label}: relationship references an unknown local ID."
                )

            try:
                relationship_type = RelationshipType(item["type"])
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"{candidate_label}: unknown or missing relationship type: "
                    f"{item.get('type')}"
                ) from exc

            evidence = _parse_evidence_list(
                item, paper_id=paper_id, chunk_by_id=chunk_by_id
            )

            source = entities[source_local]
            target = entities[target_local]
            relation_id = "rel_" + stable_hash(
                source.id,
                relationship_type.value,
                target.id,
            )[:32]

            confidence = item.get("confidence")
            if confidence is not None:
                confidence = float(confidence)

            relationship = GraphRelationship(
                id=relation_id,
                source_id=source.id,
                target_id=target.id,
                relationship_type=relationship_type,
                evidence=evidence,
                confidence=confidence,
            )
            validate_relationship_types(relationship, entity_by_id)
        except ValueError as exc:
            if strict:
                raise
            message = str(exc)
            if candidate_label not in message:
                message = f"{candidate_label}: {message}"
            if relationship_errors is not None:
                relationship_errors.append(message)
            continue

        relationships.append(relationship)

    unique_entities = {entity.id: entity for entity in entities.values()}
    return list(unique_entities.values()), relationships
