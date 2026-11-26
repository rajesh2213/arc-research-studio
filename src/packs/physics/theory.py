"""Theory mode: assumptions → predictions → simulation → sensitivity / counterexamples."""

from __future__ import annotations

from typing import Any

from packs.physics.lab import run_lab_simulation
from packs.physics.models import HONESTY_LABELS, get_model


def _extract_prediction_bounds(predictions: list[str]) -> list[dict[str, Any]]:
    """Very small heuristic parser for demo predictions like 'x never exceeds 2'."""
    bounds: list[dict[str, Any]] = []
    for text in predictions:
        lowered = text.lower()
        if "never exceeds" in lowered or "stays below" in lowered or "less than" in lowered:
            tokens = lowered.replace(",", " ").split()
            for index, token in enumerate(tokens):
                try:
                    value = float(token)
                except ValueError:
                    continue
                quantity = "x"
                if index > 0 and tokens[index - 1] in {"x", "y", "v", "speed"}:
                    quantity = tokens[index - 1]
                bounds.append({"kind": "upper", "quantity": quantity, "value": value, "text": text})
                break
    return bounds


def _series_extrema(series: list[dict[str, Any]]) -> dict[str, float]:
    xs = [float(item["x"]) for item in series if "x" in item]
    ys = [float(item["y"]) for item in series if "y" in item]
    vs = [float(item["v"]) for item in series if "v" in item]
    out: dict[str, float] = {}
    if xs:
        out["x_max"] = max(xs)
        out["x_min"] = min(xs)
        out["x_abs_max"] = max(abs(v) for v in xs)
    if ys:
        out["y_max"] = max(ys)
        out["y_min"] = min(ys)
    if vs:
        out["v_abs_max"] = max(abs(v) for v in vs)
    return out


def _counterexamples(bounds: list[dict[str, Any]], extrema: dict[str, float]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for bound in bounds:
        quantity = bound["quantity"]
        limit = float(bound["value"])
        key = f"{quantity}_abs_max" if quantity in {"x", "v"} else f"{quantity}_max"
        observed = extrema.get(key)
        if observed is None and quantity == "x":
            observed = extrema.get("x_max")
        if observed is None:
            continue
        if bound["kind"] == "upper" and observed > limit:
            found.append(
                {
                    "kind": "prediction_violated",
                    "prediction": bound["text"],
                    "observed": observed,
                    "limit": limit,
                    "quantity": quantity,
                }
            )
    return found


def investigate_physics_theory(
    payload: dict[str, Any] | None = None,
    *,
    events: Any = None,
) -> dict[str, Any]:
    """Scenario 2 theory path for the physics lab pack."""
    body = payload if isinstance(payload, dict) else {}
    model_id = str(body.get("model_id") or "constant_acceleration")
    model = get_model(model_id)
    if model is None:
        return {"ok": False, "error": f"unknown model_id={model_id}", "discovery_claim": False}
    assumptions = list(body.get("assumptions") or model["assumptions"])
    predictions = [str(item) for item in (body.get("predictions") or []) if str(item).strip()]
    parameters = body.get("parameters") if isinstance(body.get("parameters"), dict) else {}

    sim = run_lab_simulation(
        {"model_id": model_id, "parameters": parameters, "visualization_mode": body.get("visualization_mode") or "live"},
        events=events,
    )
    series = list(sim["trajectory"]["series"])
    extrema = _series_extrema(series)
    bounds = _extract_prediction_bounds(predictions)
    counterexamples = _counterexamples(bounds, extrema)

                                                                       
    sensitivity: dict[str, Any] | None = None
    for key in ("acceleration", "omega", "v0", "angle_deg"):
        if key in sim["session"]["parameters"] and isinstance(sim["session"]["parameters"][key], (int, float)):
            base = float(sim["session"]["parameters"][key])
            if base == 0:
                continue
            perturbed = run_lab_simulation(
                {
                    "model_id": model_id,
                    "parameters": {**sim["session"]["parameters"], key: base * 1.1},
                    "visualization_mode": "resim",
                }
            )
            base_ext = extrema
            pert_ext = _series_extrema(perturbed["trajectory"]["series"])
            sensitivity = {
                "parameter": key,
                "base_value": base,
                "perturbed_value": base * 1.1,
                "base_extrema": base_ext,
                "perturbed_extrema": pert_ext,
            }
            break

    status = "predictions_hold" if predictions and not counterexamples else (
        "counterexamples_found" if counterexamples else "simulated_without_predictions"
    )
    return {
        "kind": "physics_theory_investigation",
        "schema_version": 1,
        "ok": True,
        "model_id": model_id,
        "assumptions": assumptions,
        "predictions": predictions,
        "simulation": {
            "session": sim["session"],
            "trajectory_fingerprint": sim["trajectory"]["artifact_fingerprint"],
            "sample_count": sim["trajectory"]["sample_count"],
            "extrema": extrema,
        },
        "sensitivity": sensitivity,
        "counterexamples": counterexamples,
        "status": status,
        "conclusion": {
            "label": status,
            "summary": (
                "Simulation completed under stated model assumptions. "
                + (
                    f"{len(counterexamples)} prediction counterexample(s) found."
                    if counterexamples
                    else "No prediction violations detected in this run."
                    if predictions
                    else "No quantitative predictions were supplied."
                )
            ),
            "discovery_claim": False,
            "physical_experiment": False,
        },
        "honesty_labels": list(HONESTY_LABELS),
        "discovery_claim": False,
        "trajectory": sim["trajectory"],
        "_session": sim.get("_session"),
    }
