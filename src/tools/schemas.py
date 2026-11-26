from knowledge_graph.models import RelationshipType

SEARCH_PAPERS_SCHEMA = {
    "name": "search_papers",
    "description": "Search for papers related to the given query",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The query to search for papers",
            },
            "limit": {
                "type": "integer",
                "description": "The maximum number of papers to return",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

RETRIEVE_EVIDENCE_SCHEMA = {
    "name": "retrieve_evidence",
    "description": "Retrieve evidence for the given question",
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to retrieve evidence for",
            },
            "top_k": {
                "type": "integer",
                "description": "The maximum number of evidence to return",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    }
}

GET_PAPER_DETAILS_SCHEMA = {
    "name": "get_paper_details",
    "description": "Get the details of the given paper",
    "input_schema": {
        "type": "object",
        "properties": {
            "paper_id": {
                "type": "string",
                "description": "The ID of the paper to get the details for",
            },
        },
        "required": ["paper_id"],
        "additionalProperties": False,
    },
}

QUERY_RESEARCH_GRAPH_SCHEMA = {
    "name": "query_research_graph",
    "description": "Query the research graph for the given entity",
    "input_schema": {
        "type": "object",
        "properties": {
            "entity": {
                "type": "string",
                "description": "The entity to query the research graph for",
            },
            "relationship_type": {
                "type": "string",
                "description": "The type of relationship to query the research graph for",
                "enum": [relationship.value for relationship in RelationshipType],
            },
        },
        "required": ["entity"],
        "additionalProperties": False,
    },
}

SEARCH_ARXIV_SCHEMA = {
    "name": "search_arxiv",
    "description": (
        "Search arXiv for papers related to the query. Requires a literature_source "
        "grant for arxiv. Uses recorded fixtures unless an explicit live probe is enabled."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The query or arXiv id to search for",
            },
            "limit": {
                "type": "integer",
                "description": "The maximum number of papers to return",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

SEARCH_OPENALEX_SCHEMA = {
    "name": "search_openalex",
    "description": (
        "Search OpenAlex works for the query. Requires a literature_source grant for openalex."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

RESOLVE_DOI_SCHEMA = {
    "name": "resolve_doi",
    "description": "Resolve a DOI via Crossref. Requires a literature_source grant for crossref.",
    "input_schema": {
        "type": "object",
        "properties": {
            "doi": {"type": "string", "description": "DOI to resolve"},
        },
        "required": ["doi"],
        "additionalProperties": False,
    },
}

FEDERATED_SCHOLARLY_SEARCH_SCHEMA = {
    "name": "federated_scholarly_search",
    "description": (
        "Diversified search across granted scholarly connectors (arXiv, OpenAlex, Crossref) "
        "with DOI/arXiv dedupe."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

TOOL_SCHEMAS = [
    SEARCH_PAPERS_SCHEMA,
    RETRIEVE_EVIDENCE_SCHEMA,
    GET_PAPER_DETAILS_SCHEMA,
    QUERY_RESEARCH_GRAPH_SCHEMA,
    SEARCH_ARXIV_SCHEMA,
    SEARCH_OPENALEX_SCHEMA,
    RESOLVE_DOI_SCHEMA,
    FEDERATED_SCHOLARLY_SEARCH_SCHEMA,
]