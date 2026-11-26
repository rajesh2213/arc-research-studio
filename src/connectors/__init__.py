"""Federated scholarly connector fabric (Prompts 61–62)."""

from __future__ import annotations

from connectors.arxiv import CONNECTOR_ID as ARXIV_CONNECTOR_ID
from connectors.arxiv import ArxivConnector, normalize_arxiv_id
from connectors.crossref import CONNECTOR_ID as CROSSREF_CONNECTOR_ID
from connectors.crossref import CrossrefConnector
from connectors.dedupe import dedupe_hits, normalize_doi
from connectors.fabric import (
    DEFAULT_FIXTURE_DIR,
    LIVE_ENV,
    ConnectorFabric,
    live_network_gate,
    live_probe_enabled,
)
from connectors.openalex import CONNECTOR_ID as OPENALEX_CONNECTOR_ID
from connectors.openalex import OpenAlexConnector
from connectors.protocol import ScholarlyConnector
from connectors.query_planner import diversify_connector_plan
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport

__all__ = [
    "ARXIV_CONNECTOR_ID",
    "CROSSREF_CONNECTOR_ID",
    "OPENALEX_CONNECTOR_ID",
    "ArxivConnector",
    "ConnectorFabric",
    "CrossrefConnector",
    "DEFAULT_FIXTURE_DIR",
    "LIVE_ENV",
    "MinIntervalLimiter",
    "OpenAlexConnector",
    "RecordedHttpTransport",
    "ScholarlyConnector",
    "dedupe_hits",
    "diversify_connector_plan",
    "live_network_gate",
    "live_probe_enabled",
    "normalize_arxiv_id",
    "normalize_doi",
]
