import json
import logging
from pathlib import Path
from typing import Any

from config.settings import production_retrieval_kwargs
from safe_logging import log_handled_failure
from retrieval.facade import RetrievalFacade
from ingestion.repository import ResearchCorpusRepository
from knowledge_graph.models import RelationshipType
from knowledge_graph.repository import KnowledgeGraphRepository

logger = logging.getLogger(__name__)

_PAPERS_PATH = (
    Path(__file__).resolve().parents[2] / "datasets" / "research" / "papers.json"
)
_OPTIONAL_STRING_FIELDS = (
    "published_at",
    "doi",
    "arxiv_id",
    "source_url",
    "pdf_path",
    "abstract",
)
_paper_catalog: list[dict[str, Any]] | None = None

def get_paper_details(paper_id: str, repository: ResearchCorpusRepository) -> dict[str, Any]:
    paper_id = paper_id.strip()
    if not paper_id:
        return {
            "ok": False,
            "found": False,
            "paper": None,
            "error": "Paper ID is required",
        }
    try:
        paper = repository.get_paper(paper_id)
        if paper is None:
            return {
                "ok": True,
                "found": False,
                "paper": None,
                "error": None,
            }
        return {
            "ok": True,
            "found": True,
            "paper": paper,
            "error": None,
        }
    except Exception:
        log_handled_failure(logger, "Error getting paper details")
        return {
            "ok": False,
            "found": False,
            "paper": None,
            "error": "Error getting paper details",
        }


def retrieve_evidence(
    question: str,
    retrieval_facade: RetrievalFacade,
    top_k: int = 5
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        return {
            "ok": False,
            "found": False,
            "evidence": None,
            "error": "Question is required",
        }
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
        or top_k > 10
    ):
        return {
            "ok": False,
            "found": False,
            "evidence": None,
            "error": "Top K must be a positive integer between 1 and 10",
        }
    try:
        retrieve_kwargs = production_retrieval_kwargs()
        evidence = retrieval_facade.retrieve(
            question,
            top_k=top_k,
            **retrieve_kwargs,
        )
        selection = getattr(retrieval_facade, "last_selection", None)
        diagnostics = _retrieval_diagnostics(retrieve_kwargs, selection, evidence)
        if not evidence:
            return {
                "ok": True,
                "found": False,
                "evidence": None,
                "error": None,
                "evidence_span_ids": [],
                "evidence_store": None,
                "evidence_store_fingerprint": None,
                "source_count": 0,
                "outcome": "no_matching_results",
                **diagnostics,
            }
        from evidence.literature_bridge import attach_store_provenance, ingest_retrieval_passages

        # Copy passages so EvidenceStore annotation does not mutate facade objects.
        passages = [dict(item) if isinstance(item, dict) else item for item in evidence]
        store, span_ids = ingest_retrieval_passages(passages, query=question)
        return attach_store_provenance(
            {
                "ok": True,
                "found": True,
                "evidence": passages,
                "error": None,
                "source_count": len(passages),
                "outcome": "passages_retrieved",
                **diagnostics,
            },
            store,
            span_ids,
        )
    except ValueError as exc:
        message = str(exc)
        if "Unsupported retrieval mode" in message:
            log_handled_failure(logger, "Unsupported retrieval mode")
            return {
                "ok": False,
                "found": False,
                "evidence": None,
                "error": "Unsupported retrieval mode",
                "outcome": "unsupported_mode",
                "source_count": 0,
                "retrieval_mode_requested": production_retrieval_kwargs().get("mode"),
                "retrieval_mode_selected": None,
                "retrieval_mode_reason": "unsupported_mode",
            }
        log_handled_failure(logger, "Error retrieving evidence")
        return {
            "ok": False,
            "found": False,
            "evidence": None,
            "error": "Error retrieving evidence",
            "outcome": "retrieval_exception",
            "source_count": 0,
        }
    except Exception:
        log_handled_failure(logger, "Error retrieving evidence")
        return {
            "ok": False,
            "found": False,
            "evidence": None,
            "error": "Error retrieving evidence",
            "outcome": "retrieval_exception",
            "source_count": 0,
        }


def _retrieval_diagnostics(
    retrieve_kwargs: dict[str, Any],
    selection: Any,
    evidence: list[Any] | None,
) -> dict[str, Any]:
    """Surface requested vs selected retrieval mode for run events."""
    requested = retrieve_kwargs.get("mode")
    if isinstance(selection, dict):
        return {
            "retrieval_mode_requested": selection.get("requested", requested),
            "retrieval_mode_selected": selection.get("selected"),
            "retrieval_mode_reason": selection.get("reason"),
            "retrieval_mode_fallback": bool(selection.get("fallback")),
        }
    selected = None
    if evidence:
        first = evidence[0]
        if isinstance(first, dict) and isinstance(first.get("retrieval_method"), str):
            selected = first["retrieval_method"]
    return {
        "retrieval_mode_requested": requested,
        "retrieval_mode_selected": selected,
        "retrieval_mode_reason": "unknown",
        "retrieval_mode_fallback": False,
    }


def _merge_one_hop(
    outgoing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine one-hop edges, keeping the first copy of each relationship id."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in list(outgoing) + list(incoming):
        rel_id = row.get("id")
        if isinstance(rel_id, str) and rel_id in seen:
            continue
        if isinstance(rel_id, str):
            seen.add(rel_id)
        merged.append(row)
    return merged


def query_research_graph(
    entity: str,
    repository: KnowledgeGraphRepository | None = None,
    relationship_type: str | None = None,
) -> dict[str, Any]:
    """One-hop graph lookup for a single entity.

    ``found`` is True only when one entity is resolved. An unknown name is a
    successful lookup with no matches. ``relationship_type=None`` returns every
    one-hop relationship the repository already stores. When no graph repository
    is wired (typical local packaged UI), return a successful empty lookup.
    """
    entity = entity.strip()
    if not entity:
        return {
            "ok": False,
            "found": False,
            "entity": None,
            "relationships": None,
            "error": "Entity is required",
        }
    if repository is None:
        return {
            "ok": True,
            "found": False,
            "entity": None,
            "relationships": None,
            "error": None,
        }

    if relationship_type is None:
        selected_type: str | None = None
    elif isinstance(relationship_type, str):
        try:
            selected_type = RelationshipType(relationship_type.strip()).value
        except ValueError:
            return {
                "ok": False,
                "found": False,
                "entity": None,
                "relationships": None,
                "error": "Unknown relationship type",
            }
    else:
        return {
            "ok": False,
            "found": False,
            "entity": None,
            "relationships": None,
            "error": "Unknown relationship type",
        }

    try:
        resolved = repository.get_entity(entity)
        if resolved is None:
            matches = repository.find_entities(entity)
            if not matches:
                return {
                    "ok": True,
                    "found": False,
                    "entity": None,
                    "relationships": [],
                    "error": None,
                }
            if len(matches) > 1:
                return {
                    "ok": False,
                    "found": False,
                    "entity": None,
                    "relationships": None,
                    "matches": matches,
                    "error": "Ambiguous entity name",
                }
            resolved = matches[0]

        outgoing = repository.get_outgoing_relationships(resolved["id"])
        incoming = repository.get_incoming_relationships(resolved["id"])
        relationships = _merge_one_hop(outgoing, incoming)
        if selected_type is not None:
            relationships = [
                row
                for row in relationships
                if row.get("relationship_type") == selected_type
            ]
        return {
            "ok": True,
            "found": True,
            "entity": resolved,
            "relationships": relationships,
            "error": None,
        }
    except Exception:
        log_handled_failure(logger, "Error querying research graph")
        return {
            "ok": False,
            "found": False,
            "entity": None,
            "relationships": None,
            "error": "Error querying research graph",
        }


def _read_catalog_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _nonempty_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_paper(paper: dict[str, Any]) -> dict[str, Any]:
    """Reject a record that lacks a usable id, title, or authors list.

    One bad record fails the whole catalog load. Returned values are strings or
    a new list of strings, so later copies do not share nested mutable objects.
    """
    paper_id = _nonempty_string(paper.get("id"))
    title = _nonempty_string(paper.get("title"))
    authors = paper.get("authors")
    if paper_id is None or title is None:
        raise ValueError("Paper catalog record requires a non-empty id and title")
    if not isinstance(authors, list) or any(_nonempty_string(author) is None for author in authors):
        raise ValueError("Paper catalog record has a malformed authors field")

    normalized: dict[str, Any] = {
        "id": paper_id,
        "title": title,
        "authors": [str(author).strip() for author in authors],
    }
    for field in _OPTIONAL_STRING_FIELDS:
        if field not in paper or paper[field] is None:
            continue
        if not isinstance(paper[field], str):
            raise ValueError(f"Paper catalog field {field!r} must be a string")
        normalized[field] = paper[field]

    known = {"id", "title", "authors", *_OPTIONAL_STRING_FIELDS}
    for key, value in paper.items():
        if key in known:
            continue
        if isinstance(value, (dict, list)) or not isinstance(value, (str, int, float, bool)):
            raise ValueError("Paper catalog record contains an unsupported value")
        normalized[key] = value
    return normalized


def _load_paper_catalog() -> list[dict[str, Any]]:
    """Load and cache the local papers catalog. Does not write the file."""
    global _paper_catalog
    if _paper_catalog is not None:
        return _paper_catalog

    parsed = json.loads(_read_catalog_text(_PAPERS_PATH))
    if not isinstance(parsed, list):
        raise ValueError("Paper catalog is malformed")
    normalized: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("Paper catalog is malformed")
        normalized.append(_normalize_paper(item))
    _paper_catalog = normalized
    return _paper_catalog


def _catalog_haystack(paper: dict[str, Any]) -> str:
    parts = [paper["id"], paper["title"], *paper["authors"]]
    for field in ("arxiv_id", "doi", "abstract"):
        value = paper.get(field)
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts).casefold()


def _copy_paper(paper: dict[str, Any]) -> dict[str, Any]:
    copied = dict(paper)
    copied["authors"] = list(paper["authors"])
    return copied


def search_papers(
    query: str,
    limit: int = 5,
) -> dict[str, Any]:
    """Search the local ``papers.json`` catalog. Does not discover external papers."""
    query = query.strip()
    if not query:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "error": "Query is required",
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 10:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "error": "Limit must be a positive integer between 1 and 10",
        }

    try:
        catalog = _load_paper_catalog()
        needle = query.casefold()
        matches = [
            _copy_paper(paper)
            for paper in catalog
            if needle in _catalog_haystack(paper)
        ][:limit]
        from evidence.literature_bridge import attach_store_provenance, ingest_paper_catalog_hits

        store, span_ids = ingest_paper_catalog_hits(matches, query=query)
        return attach_store_provenance(
            {
                "ok": True,
                "found": bool(matches),
                "papers": matches,
                "error": None,
            },
            store,
            span_ids,
        )
    except Exception:
        log_handled_failure(logger, "Error searching papers")
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "error": "Error searching papers",
        }


def _scholarly_fabric(
    literature_authorizer: Any | None,
    connector_fabric: Any | None,
) -> Any:
    from connectors.fabric import ConnectorFabric

    fabric = connector_fabric
    if fabric is None:
        fabric = ConnectorFabric(authorizer=literature_authorizer)
    elif literature_authorizer is not None and getattr(fabric, "authorizer", None) is None:
        fabric.authorizer = literature_authorizer
    return fabric


def search_arxiv(
    query: str,
    literature_authorizer: Any | None = None,
    connector_fabric: Any | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Search arXiv behind a literature_source grant (fixtures by default)."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Query is required",
            "status": "error",
            "code": "empty_query",
            "network_used": False,
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 10:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Limit must be a positive integer between 1 and 10",
            "status": "error",
            "code": "invalid_limit",
            "network_used": False,
        }
    try:
        return _scholarly_fabric(literature_authorizer, connector_fabric).search_arxiv(query, limit=limit)
    except Exception:
        log_handled_failure(logger, "Error searching arXiv")
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Error searching arXiv",
            "status": "error",
            "code": "execution_failed",
            "network_used": False,
        }


def search_openalex(
    query: str,
    literature_authorizer: Any | None = None,
    connector_fabric: Any | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Search OpenAlex behind a literature_source grant (fixtures by default)."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Query is required",
            "status": "error",
            "code": "empty_query",
            "network_used": False,
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 10:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Limit must be a positive integer between 1 and 10",
            "status": "error",
            "code": "invalid_limit",
            "network_used": False,
        }
    try:
        return _scholarly_fabric(literature_authorizer, connector_fabric).search_openalex(query, limit=limit)
    except Exception:
        log_handled_failure(logger, "Error searching OpenAlex")
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Error searching OpenAlex",
            "status": "error",
            "code": "execution_failed",
            "network_used": False,
        }


def resolve_doi(
    doi: str,
    literature_authorizer: Any | None = None,
    connector_fabric: Any | None = None,
) -> dict[str, Any]:
    """Resolve a DOI via Crossref behind a literature_source grant."""
    doi = doi.strip() if isinstance(doi, str) else ""
    if not doi:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "DOI is required",
            "status": "error",
            "code": "empty_doi",
            "network_used": False,
        }
    try:
        return _scholarly_fabric(literature_authorizer, connector_fabric).resolve_doi(doi)
    except Exception:
        log_handled_failure(logger, "Error resolving DOI")
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "error": "Error resolving DOI",
            "status": "error",
            "code": "execution_failed",
            "network_used": False,
        }


def federated_scholarly_search(
    query: str,
    literature_authorizer: Any | None = None,
    connector_fabric: Any | None = None,
    retrieval_facade: Any | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Diversified multi-connector search with DOI/arXiv dedupe and evidence materialization."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "passages": [],
            "error": "Query is required",
            "status": "error",
            "code": "empty_query",
            "network_used": False,
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 10:
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "passages": [],
            "error": "Limit must be a positive integer between 1 and 10",
            "status": "error",
            "code": "invalid_limit",
            "network_used": False,
        }
    try:
        return _scholarly_fabric(literature_authorizer, connector_fabric).federated_search(
            query,
            limit_per_connector=limit,
            materialize_evidence=True,
            retrieval_facade=retrieval_facade,
        )
    except Exception:
        log_handled_failure(logger, "Error in federated scholarly search")
        return {
            "ok": False,
            "found": False,
            "papers": None,
            "results": [],
            "passages": [],
            "error": "Error in federated scholarly search",
            "status": "error",
            "code": "execution_failed",
            "network_used": False,
        }
