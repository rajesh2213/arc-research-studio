from tools.schemas import (
    SEARCH_PAPERS_SCHEMA,
    RETRIEVE_EVIDENCE_SCHEMA,
    GET_PAPER_DETAILS_SCHEMA,
    QUERY_RESEARCH_GRAPH_SCHEMA,
    SEARCH_ARXIV_SCHEMA,
    SEARCH_OPENALEX_SCHEMA,
    RESOLVE_DOI_SCHEMA,
    FEDERATED_SCHOLARLY_SEARCH_SCHEMA,
)

from tools.wrappers import (
    search_papers,
    retrieve_evidence,
    get_paper_details,
    query_research_graph,
    search_arxiv,
    search_openalex,
    resolve_doi,
    federated_scholarly_search,
)

TOOLS_REGISTRY = {
    "search_papers": {
        "schema": SEARCH_PAPERS_SCHEMA,
        "function": search_papers,
    },
    "retrieve_evidence": {
        "schema": RETRIEVE_EVIDENCE_SCHEMA,
        "function": retrieve_evidence,
    },
    "get_paper_details": {
        "schema": GET_PAPER_DETAILS_SCHEMA,
        "function": get_paper_details,
    },
    "query_research_graph": {
        "schema": QUERY_RESEARCH_GRAPH_SCHEMA,
        "function": query_research_graph,
    },
    "search_arxiv": {
        "schema": SEARCH_ARXIV_SCHEMA,
        "function": search_arxiv,
    },
    "search_openalex": {
        "schema": SEARCH_OPENALEX_SCHEMA,
        "function": search_openalex,
    },
    "resolve_doi": {
        "schema": RESOLVE_DOI_SCHEMA,
        "function": resolve_doi,
    },
    "federated_scholarly_search": {
        "schema": FEDERATED_SCHOLARLY_SEARCH_SCHEMA,
        "function": federated_scholarly_search,
    },
}