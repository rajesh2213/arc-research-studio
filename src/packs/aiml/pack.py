"""AI/ML interactive model laboratory pack factory ()."""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.aiml.artifacts import compare_weight_digests, export_weight_artifact, refuse_third_party_weights
from packs.aiml.curves import RENDERER_ID
from packs.aiml.lab import lab_catalog, lab_predict, run_lab_session
from packs.aiml.templates import pack_experiment_templates
from packs.aiml.train import run_bounded_train_eval
from packs.aiml.workflow import investigate_architecture_idea
from packs.registry import PackBundle

TRAIN_EVAL_ID = "aiml:train_eval"
LAB_SESSION_ID = "aiml:lab_session"
PREDICT_ID = "aiml:predict"
INVESTIGATE_ID = "aiml:investigate_architecture_idea"
WEIGHTS_ID = "aiml:weight_artifacts"
CATALOG_ID = "aiml:lab_catalog"


def _capability(
    *,
    capability_id: str,
    title: str,
    summary: str,
    task_types: list[str],
) -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": capability_id,
            "version": "1.0.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "aiml_pack_request",
                    "description": "Train/eval, lab, predict, or idea-investigation payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "aiml_pack_result",
                    "description": "Train/eval report, curves, predictions, or investigation bundle.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [
                {
                    "id": "synthetic_or_registered",
                    "description": "Synthetic in-repo data or ARC-run registered weight artifacts only.",
                }
            ],
            "postconditions": [
                {
                    "id": "honesty_labelled",
                    "description": "Results refuse novelty/discovery claims and third-party weight scrape.",
                }
            ],
            "evidence_kinds": ["software", "mathematical"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 0.5,
                "max_input_bytes": 65536,
                "max_output_bytes": 2097152,
            },
            "cost": {
                "max_model_calls": 0,
                "max_input_tokens": None,
                "max_output_tokens": None,
                "external_spend_usd": "0",
            },
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": [
                "L1 NumPy logistic on synthetic data only; not a general trainer or AutoML.",
                "supervised_worker FU-05 path remains disabled/refused.",
                "No third-party proprietary weight download or scrape.",
                "Novelty claims forbidden without separate evidence.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def _train_handler(payload: Any) -> dict[str, Any]:
    return run_bounded_train_eval(payload if isinstance(payload, dict) else {})


def _lab_handler(payload: Any) -> dict[str, Any]:
    return run_lab_session(payload if isinstance(payload, dict) else {})


def _predict_handler(payload: Any) -> dict[str, Any]:
    return lab_predict(payload if isinstance(payload, dict) else {})


def _investigate_handler(payload: Any) -> dict[str, Any]:
    return investigate_architecture_idea(payload if isinstance(payload, dict) else {})


def _catalog_handler(_payload: Any) -> dict[str, Any]:
    return lab_catalog()


def _weights_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    action = str(body.get("action") or "export")
    if body.get("third_party") or body.get("hf_repo") or body.get("download_url"):
        return refuse_third_party_weights(action)
    if action == "compare":
        return compare_weight_digests(str(body.get("left_id") or ""), str(body.get("right_id") or ""))
    if action == "refuse_demo":
        return refuse_third_party_weights("download")
    return export_weight_artifact(
        artifact_id=body.get("artifact_id") if isinstance(body.get("artifact_id"), str) else None
    )


def aiml_lab_pack() -> PackBundle:
    train = _capability(
        capability_id=TRAIN_EVAL_ID,
        title="AI/ML bounded train/eval",
        summary="Authorized L1 NumPy logistic train/eval on synthetic data with curves and baselines.",
        task_types=["benchmark", "verify_claim", "demo"],
    )
    lab = _capability(
        capability_id=LAB_SESSION_ID,
        title="AI/ML interactive lab session",
        summary="Choose dataset, run eval, inspect curves, compare baselines under cost-mode caps.",
        task_types=["demo", "benchmark"],
    )
    predict = _capability(
        capability_id=PREDICT_ID,
        title="AI/ML prediction playground",
        summary="Predict from ARC-run registered weight artifacts only.",
        task_types=["demo", "verify_claim"],
    )
    investigate = _capability(
        capability_id=INVESTIGATE_ID,
        title="AI/ML architecture idea investigation",
        summary="Scenario 1: idea → prior art → authorized train/eval → curves → predict → qualified conclusion.",
        task_types=["investigate_idea", "benchmark", "demo"],
    )
    weights = _capability(
        capability_id=WEIGHTS_ID,
        title="AI/ML weight artifact export/compare",
        summary="Export/compare digests of ARC-run models; refuse third-party weight scrape.",
        task_types=["verify_claim", "demo"],
    )
    catalog = _capability(
        capability_id=CATALOG_ID,
        title="AI/ML lab catalog",
        summary="List datasets, baselines, architectures, registered models, and cost-mode caps.",
        task_types=["demo"],
    )
    templates = pack_experiment_templates()
    manifest = validate_domain_pack_manifest(
        {
            "id": "aiml.lab",
            "version": "1.0.0",
            "title": "AI/ML interactive model laboratory",
            "summary": (
                "Bounded L1 train/eval on synthetic data, interactive lab with curves and baselines, "
                "prediction playground on ARC-run artifacts, weight digest export/compare with ethical limits."
            ),
            "domains": ["machine_learning", "artificial_intelligence"],
            "task_types": ["verify_claim", "benchmark", "investigate_idea", "demo"],
            "capability_ids": [train.id, lab.id, predict.id, investigate.id, weights.id, catalog.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": [RENDERER_ID],
            "execution_levels_supported": ["L1", "L2"],
            "known_limitations": [
                "Synthetic in-repo datasets and NumPy logistic only; not GPU AutoML.",
                "FU-05 supervised_worker path remains refused/disabled.",
                "No third-party proprietary weight download or scrape.",
                "Novelty/discovery claims forbidden without separate evidence.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "pack_operations": [
                    TRAIN_EVAL_ID,
                    LAB_SESSION_ID,
                    PREDICT_ID,
                    INVESTIGATE_ID,
                    WEIGHTS_ID,
                    CATALOG_ID,
                ],
                "scenario": "Scenario 1 — New AI/ML idea",
                "extends": "agents.bounded_ml_training",
                "ui_renderer": "ui/src/visualize.tsx#ChartView",
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[train, lab, predict, investigate, weights, catalog],
        handlers={
            TRAIN_EVAL_ID: _train_handler,
            LAB_SESSION_ID: _lab_handler,
            PREDICT_ID: _predict_handler,
            INVESTIGATE_ID: _investigate_handler,
            WEIGHTS_ID: _weights_handler,
            CATALOG_ID: _catalog_handler,
        },
        experiment_templates=templates,
        source="builtin",
    )
