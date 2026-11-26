"""Deterministic evidence extraction and coverage checks for a later refinement loop.

Lexical overlap is a heuristic. It does not prove that a chunk answers a
requirement, and these helpers do not call a model.
"""

from __future__ import annotations

from typing import Any

from retrieval.keyword_search import tokenize

_MIN_TOKEN_LENGTH = 4
_CHUNK_OPTIONAL = (
    "paper_title",
    "page_start",
    "page_end",
    "section",
    "score",
    "retrieval_method",
    "content_kind",
    "arxiv_id",
    "doi",
    "source_url",
    "connector_id",
)
_QUOTE_OPTIONAL = ("page_start", "page_end", "role")


def track_round_metadata(
    evidence: list[Any],
    query: str,
    round_number: int,
) -> list[dict[str, Any]]:
    """Build parallel query/round records. Does not read or modify envelopes."""
    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list")
    if not isinstance(query, str):
        raise ValueError("Query must be a string")
    if isinstance(round_number, bool) or not isinstance(round_number, int):
        raise ValueError("Round must be an integer")
    return [{"query": query, "round": round_number} for _item in evidence]


def extract_evidence_records(
    evidence: list[Any],
    metadata: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Copy retrieval chunks and graph quotes from successful envelopes.

    ``metadata`` is aligned by index with ``evidence``. Raw envelopes are not
    modified. Paper catalog records and relationship ids are not chunks.
    """
    if not isinstance(evidence, list) or not isinstance(metadata, list):
        raise ValueError("Evidence and metadata must be lists")
    if len(evidence) != len(metadata):
        raise ValueError("Evidence and metadata lengths must match")

    chunks: list[dict[str, Any]] = []
    graph_quotes: list[dict[str, Any]] = []
    for index, envelope in enumerate(evidence):
        query, round_number = _read_metadata(metadata[index])
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            continue
        result = envelope.get("result")
        if not isinstance(result, dict) or result.get("ok") is not True:
            continue
        if result.get("found") is not True:
            continue
        tool = envelope.get("tool")
        if tool == "retrieve_evidence":
            chunks.extend(_retrieval_chunks(result.get("evidence"), query, round_number))
        elif tool == "federated_scholarly_search":
            # Only materialized passages count. Titles / metadata-only catalog
            # rows from ``papers`` are deliberately ignored.
            chunks.extend(_retrieval_chunks(result.get("passages"), query, round_number))
        elif tool == "query_research_graph":
            graph_quotes.extend(_graph_quotes(result.get("relationships"), query, round_number))
    return {"chunks": chunks, "graph_quotes": graph_quotes}


def dedupe_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first record for each ``chunk_id``, including its query and round."""
    if not isinstance(chunks, list):
        raise ValueError("Chunks must be a list")
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or chunk_id in seen:
            continue
        seen.add(chunk_id)
        kept.append(chunk)
    return kept


def assess_required_evidence(
    requirements: list[Any],
    chunks: list[dict[str, Any]],
    graph_quotes: list[dict[str, Any]] | None = None,
    *,
    rounds_completed: int,
) -> dict[str, Any]:
    """Record which original requirements share a token of at least four characters.

    A shared token is not semantic sufficiency. ``sufficient`` is true only when
    every requirement matched and at least one retrieval chunk was supplied.
    Quote-only matches do not satisfy that chunk requirement.
    """
    if not isinstance(requirements, list) or not isinstance(chunks, list):
        raise ValueError("Requirements and chunks must be lists")
    if graph_quotes is None:
        graph_quotes = []
    if not isinstance(graph_quotes, list):
        raise ValueError("Graph quotes must be a list")
    if isinstance(rounds_completed, bool) or not isinstance(rounds_completed, int):
        raise ValueError("Rounds completed must be an integer")

    covered: list[dict[str, Any]] = []
    missing: list[Any] = []
    for requirement in requirements:
        chunk_ids = _matching_chunk_ids(requirement, chunks, graph_quotes)
        if chunk_ids:
            covered.append({"requirement": requirement, "chunk_ids": chunk_ids})
        else:
            missing.append(requirement)
    return {
        "sufficient": not missing and bool(requirements) and bool(chunks),
        "covered": covered,
        "missing": missing,
        "rounds_completed": rounds_completed,
    }


def refinement_queries(missing: list[Any], prior_queries: list[Any]) -> list[str]:
    """Use stripped missing requirements that are not blank or already queried.

    Comparison is strip-and-casefold. The returned query keeps the first
    stripped spelling.
    """
    if not isinstance(missing, list) or not isinstance(prior_queries, list):
        raise ValueError("Missing requirements and prior queries must be lists")
    seen = {_query_key(query) for query in prior_queries}
    seen.discard("")
    queries: list[str] = []
    for requirement in missing:
        if not isinstance(requirement, str):
            continue
        stripped = requirement.strip()
        key = stripped.casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        queries.append(stripped)
    return queries


def _read_metadata(item: Any) -> tuple[str, int]:
    if not isinstance(item, dict):
        raise ValueError("Envelope metadata must be a dict")
    query = item.get("query")
    round_number = item.get("round")
    if not isinstance(query, str):
        raise ValueError("Envelope metadata query must be a string")
    if isinstance(round_number, bool) or not isinstance(round_number, int):
        raise ValueError("Envelope metadata round must be an integer")
    return query, round_number


def _retrieval_chunks(evidence: Any, query: str, round_number: int) -> list[dict[str, Any]]:
    if not isinstance(evidence, list):
        return []
    chunks: list[dict[str, Any]] = []
    for hit in evidence:
        if not isinstance(hit, dict):
            continue
        chunk_id = _nonempty_string(hit.get("chunk_id"))
        paper_id = _nonempty_string(hit.get("paper_id"))
        text = _nonempty_string(hit.get("text"))
        if chunk_id is None or paper_id is None or text is None:
            continue
        record: dict[str, Any] = {
            "chunk_id": chunk_id,
            "paper_id": paper_id,
            "text": text,
            "query": query,
            "round": round_number,
        }
        _copy_present(record, hit, _CHUNK_OPTIONAL)
        chunks.append(record)
    return chunks


def _graph_quotes(
    relationships: Any,
    query: str,
    round_number: int,
) -> list[dict[str, Any]]:
    if not isinstance(relationships, list):
        return []
    quotes: list[dict[str, Any]] = []
    for relationship in relationships:
        if not isinstance(relationship, dict):
            continue
        items = relationship.get("evidence")
        if not isinstance(items, list):
            continue
        relationship_id = _nonempty_string(relationship.get("id"))
        for item in items:
            if not isinstance(item, dict):
                continue
            chunk_id = _nonempty_string(item.get("chunk_id"))
            paper_id = _nonempty_string(item.get("paper_id"))
            quote = _nonempty_string(item.get("quote"))
            if chunk_id is None or paper_id is None or quote is None:
                continue
            record: dict[str, Any] = {
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "quote": quote,
                "query": query,
                "round": round_number,
            }
            if relationship_id is not None:
                record["relationship_id"] = relationship_id
            _copy_present(record, item, _QUOTE_OPTIONAL)
            quotes.append(record)
    return quotes


def _matching_chunk_ids(
    requirement: Any,
    chunks: list[dict[str, Any]],
    graph_quotes: list[dict[str, Any]],
) -> list[str]:
    if not isinstance(requirement, str):
        return []
    required_tokens = _content_tokens(requirement)
    if not required_tokens:
        return []
    matched: list[str] = []
    seen: set[str] = set()
    for source, field in ((chunks, "text"), (graph_quotes, "quote")):
        for item in source:
            if not isinstance(item, dict):
                continue
            chunk_id = item.get("chunk_id")
            if not isinstance(chunk_id, str) or chunk_id in seen:
                continue
            if required_tokens & _content_tokens(item.get(field)):
                seen.add(chunk_id)
                matched.append(chunk_id)
    return matched


def _content_tokens(text: Any) -> set[str]:
    if not isinstance(text, str):
        return set()
    return {token for token in tokenize(text) if len(token) >= _MIN_TOKEN_LENGTH}


def _copy_present(record: dict[str, Any], source: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        if field in source and source[field] is not None:
            record[field] = source[field]


def _nonempty_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.strip():
        return None
    return value


def _query_key(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().casefold()
