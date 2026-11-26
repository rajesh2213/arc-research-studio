"""Literature domain pack — wraps ``literature_review`` capability."""

from __future__ import annotations

from capabilities.builtins import literature_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.registry import PackBundle


def literature_pack() -> PackBundle:
    capability = literature_manifest()
    manifest = validate_domain_pack_manifest(
        {
            "id": "literature.local",
            "version": "1.0.0",
            "title": "Local literature pack",
            "summary": "Pack shape over the Release-1 local corpus literature capability.",
            "domains": ["literature", "general"],
            "task_types": ["retrieve_evidence", "investigate_gap"],
            "capability_ids": [capability.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [],
            "visualization_renderer_ids": ["literature.evidence_list"],
            "execution_levels_supported": ["L1"],
            "known_limitations": [
                "Local corpus only; absence locally is not absence from the literature.",
                "Pack registration does not enable live scholarly connectors.",
            ],
            "extension_points": {"capability_class": "literature", "r1_capability_id": capability.id},
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[capability],
        handlers={},
        experiment_templates=[],
        source="builtin",
    )
