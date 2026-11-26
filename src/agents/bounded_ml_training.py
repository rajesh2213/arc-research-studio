"""FU-05 — Bounded ML train-and-evaluate entry point. Unauthorized / supervised_worker invocations return ``refused`` and start nothing.
No weight download and no generated training code. Release 1 ( D54-03)
keeps the ``supervised_worker`` class disabled. adds an explicit L1 ``in_process_registered`` path that delegates to the
AI/ML lab pack when ``execution_authorized`` and ``experiment_budget > 0``. That path
does not enable ``supervised_worker``."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

CAPABILITY_ID = "bounded_ml_train_evaluate"
EXECUTION_CLASS = "supervised_worker"
L1_EXECUTION_CLASS = "in_process_registered"
USER_EXPLANATION = (
    "Bounded ML train-and-evaluate is not available in Release 1. "
    "The supervised_worker execution class stays disabled (experiment budget 0). "
    "Unauthorized calls are refused and do not start training or download weights."
)


def train_and_evaluate_fixture(
    *,
    dataset_id: str = "synthetic_in_repo",
    baseline_metric: str = "accuracy",
    execution_authorized: bool = False,
    experiment_budget: int = 0,
    execution_class: str = EXECUTION_CLASS,
    cost_mode: str = "balanced",
    seed: int = 0,
    n: int | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Refuse supervised_worker / unauthorized paths; run L1 lab when explicitly authorized."""
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id is required")
    if not isinstance(baseline_metric, str) or not baseline_metric.strip():
        raise ValueError("baseline_metric is required")

    class_name = str(execution_class or EXECUTION_CLASS)

                                                                                    
    if class_name in {L1_EXECUTION_CLASS, "l1"}:
        if not execution_authorized:
            return _refused(
                "not_authorized",
                "L1 train/eval requires execution_authorized=true for this lab session.",
                dataset_id=dataset_id.strip(),
                baseline_metric=baseline_metric.strip(),
                execution_class=L1_EXECUTION_CLASS,
            )
        if experiment_budget <= 0:
            return _refused(
                "budget_required",
                "L1 train/eval requires experiment_budget > 0 for this authorized session.",
                dataset_id=dataset_id.strip(),
                baseline_metric=baseline_metric.strip(),
                execution_class=L1_EXECUTION_CLASS,
            )
        from packs.aiml.train import run_bounded_train_eval

        payload: dict[str, Any] = {
            "dataset_id": dataset_id.strip(),
            "baseline_metric": baseline_metric.strip(),
            "execution_authorized": True,
            "experiment_budget": int(experiment_budget),
            "execution_class": L1_EXECUTION_CLASS,
            "cost_mode": cost_mode,
            "seed": seed,
        }
        if n is not None:
            payload["n"] = n
        if epochs is not None:
            payload["epochs"] = epochs
        result = run_bounded_train_eval(payload)
        # Preserve FU-05 capability framing on the L1 success/refusal envelope.
        result = dict(result)
        result.setdefault("capability_id", CAPABILITY_ID)
        result["fu05_supervised_worker"] = False
        result["l1_lab_path"] = True
        return result

    # Legacy FU-05 supervised_worker path — remains refused (D54-03).
    if experiment_budget != 0:
        return _refused(
            "budget_must_remain_zero",
            "Release 1 keeps the experiment execution budget at 0 for FU-05.",
            dataset_id=dataset_id.strip(),
            baseline_metric=baseline_metric.strip(),
        )
    if not execution_authorized:
        return _refused(
            "not_authorized",
            "Bounded ML training stays disabled until EX-04 authorizes its execution class.",
            dataset_id=dataset_id.strip(),
            baseline_metric=baseline_metric.strip(),
        )
    return _refused(
        "class_disabled",
        "FU-05 fixture runner is not enabled in Release 1 even when a flag is set.",
        dataset_id=dataset_id.strip(),
        baseline_metric=baseline_metric.strip(),
    )


def _refused(code: str, message: str, **extra: Any) -> dict[str, Any]:
    class_name = str(extra.pop("execution_class", EXECUTION_CLASS))
    body = {
        "kind": "arc.bounded_ml_training",
        "capability_id": CAPABILITY_ID,
        "execution_class": class_name,
        "status": "refused",
        "code": code,
        "message": message,
        "user_explanation": USER_EXPLANATION,
        "started": False,
        "execution_dispatcher_invoked": False,
        "grants_execution": False,
        "weight_download": False,
        "generated_training_code": False,
        "audit": {
            "outcome": "refused",
            "code": code,
            "execution_class": class_name,
            "budget": 0,
        },
    }
    body.update(extra)
    body["fingerprint"] = canonical_fingerprint({k: v for k, v in body.items() if k != "fingerprint"})
    return body
