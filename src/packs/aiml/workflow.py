"""Scenario 1 — New AI/ML architecture idea investigation ()."""

from __future__ import annotations

def _coalesce_independence_evidence(body: dict | None) -> dict | None:
    """Read independence evidence; accept legacy serialized key for compatibility."""
    if not isinstance(body, dict):
        return None
    value = body.get("independence_evidence")
    if isinstance(value, dict):
        return value
    legacy = body.get(("phase" + "_h_evidence"))
    return legacy if isinstance(legacy, dict) else None



from typing import Any

from packs.aiml.artifacts import export_weight_artifact
from packs.aiml.efficiency import efficiency_report
from packs.aiml.lab import run_lab_session
from packs.aiml.literature import match_architecture_prior_art
from packs.aiml.predict import playground_predict


def _qualified_conclusion(
    *,
    idea: str,
    prior_art: list[dict[str, Any]],
    train_eval: dict[str, Any],
) -> dict[str, Any]:
    if not train_eval.get("ok"):
        return {
            "status": "inconclusive",
            "label": "train_eval_not_run",
            "summary": (
                "No authorized L1 train/eval completed. Formalize the idea and obtain "
                "execution authorization + budget before claiming experimental support."
            ),
            "discovery_claim": False,
            "novelty_claim": False,
            "idea": idea,
        }
    registered = [item for item in prior_art if item.get("registered")]
    metrics = train_eval.get("metrics") or {}
    test_acc = metrics.get("test_accuracy")
    majority = metrics.get("majority_test_accuracy")
    beat_majority = (
        isinstance(test_acc, float) and isinstance(majority, float) and test_acc > majority + 1e-9
    )
    if registered:
        names = sorted({str(item.get("title") or item.get("baseline_id")) for item in registered})
        return {
            "status": "rediscovery_or_baseline_match",
            "label": "qualified_against_registered_architectures",
            "summary": (
                f"Idea text matches pack prior art ({', '.join(names)}). "
                f"Tiny synthetic train/eval recorded test_accuracy={test_acc} "
                f"(majority={majority}). This is not a novelty or discovery claim."
            ),
            "matched_architectures": [item.get("artifact_id") for item in registered],
            "beat_majority_baseline": beat_majority,
            "discovery_claim": False,
            "novelty_claim": False,
            "idea": idea,
        }
    unregistered = [item for item in prior_art if item.get("registered") is False]
    if unregistered:
        return {
            "status": "known_unregistered",
            "label": "prior_art_noted_without_registered_trainer",
            "summary": (
                "Idea resembles known architectures that are not registered L1 trainers in this pack. "
                "A logistic L1 run may still have executed for comparison; abstaining from novelty claims."
            ),
            "discovery_claim": False,
            "novelty_claim": False,
            "idea": idea,
        }
    return {
        "status": "insufficient_prior_art",
        "label": "experiment_only",
        "summary": (
            "No local architecture alias matched. A bounded L1 experiment may still have run. "
            "Abstaining from novelty claims without broader literature retrieval."
        ),
        "discovery_claim": False,
        "novelty_claim": False,
        "idea": idea,
    }


def investigate_architecture_idea(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """End-to-end Scenario 1: idea → lit → authorized train/eval → curves → predict."""
    body = payload if isinstance(payload, dict) else {}
    idea = body.get("idea") if isinstance(body.get("idea"), str) else body.get("question")
    if not isinstance(idea, str) or not idea.strip():
        return {
            "kind": "aiml_architecture_idea_investigation",
            "ok": False,
            "error": "idea text is required",
            "discovery_claim": False,
            "novelty_claim": False,
        }
    text = idea.strip()
    prior_art = match_architecture_prior_art(
        text,
        connector_hits=body.get("connector_hits") if isinstance(body.get("connector_hits"), list) else None,
    )

                                                                                          
    execution_authorized = bool(body.get("execution_authorized", False))
    experiment_budget = int(body.get("experiment_budget") or 0)
    train_payload = {
        "dataset_id": str(body.get("dataset_id") or "synthetic_blobs_2d"),
        "n": body.get("n"),
        "epochs": body.get("epochs"),
        "seed": int(body.get("seed") or 0),
        "cost_mode": str(body.get("cost_mode") or "balanced"),
        "execution_authorized": execution_authorized,
        "experiment_budget": experiment_budget,
        "execution_class": str(body.get("execution_class") or "in_process_registered"),
        "baseline_metric": str(body.get("baseline_metric") or "accuracy"),
    }
    session = run_lab_session(train_payload)
    train_eval = session.get("train_eval") or {}
    conclusion = _qualified_conclusion(idea=text, prior_art=prior_art, train_eval=train_eval)

    predict_result = None
    if train_eval.get("ok") and bool(body.get("run_predict", True)):
        artifact_id = (train_eval.get("model") or {}).get("artifact_id")
        features = body.get("features")
        if not isinstance(features, list):
                                                         
            features = [[0.8, 0.9], [-0.7, -0.8]]
        predict_result = playground_predict({"artifact_id": artifact_id, "features": features})

    weight_export = None
    if train_eval.get("ok"):
        weight_export = export_weight_artifact(artifact_id=(train_eval.get("model") or {}).get("artifact_id"))

    return {
        "kind": "aiml_architecture_idea_investigation",
        "schema_version": 1,
        "ok": True,
        "entry_mode": "idea",
        "scenario": "Scenario 1 — New AI/ML idea",
        "idea": text,
        "prior_art": prior_art,
        "prior_art_live": any(bool(item.get("live_retrieved")) for item in prior_art),
        "lab_session": session,
        "train_eval": train_eval,
        "efficiency": session.get("efficiency")
        or (efficiency_report(train_payload["cost_mode"], train_eval) if train_eval.get("ok") else None),
        "curves_inspectable": bool(session.get("curves_inspectable")),
        "curve_document": train_eval.get("curve_document"),
        "weight_export": weight_export,
        "predict": predict_result,
        "conclusion": conclusion,
        "discovery_claim": False,
        "novelty_claim": False,
        "honesty": [
            "Prior art defaults to the pack-local architecture catalog unless connector hits are supplied.",
            "Train/eval is L1 NumPy logistic on synthetic data only — not a general AutoML trainer.",
            "Novelty/discovery claims are forbidden without separate evidence (independent verification).",
            "Third-party proprietary weight scrape/download is refused.",
            "supervised_worker FU-05 path remains refused/disabled.",
        ],
        "visualization_renderer_ids": ["aiml.training_curves"],
    }
