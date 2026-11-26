"""FU-05 — unauthorized bounded ML training refuses (Release 1 deferred enablement)."""

from __future__ import annotations

from agents.bounded_ml_training import USER_EXPLANATION, train_and_evaluate_fixture


def test_unauthorized_invocation_refuses() -> None:
    result = train_and_evaluate_fixture(execution_authorized=False, experiment_budget=0)
    assert result["status"] == "refused"
    assert result["code"] == "not_authorized"
    assert result["started"] is False
    assert result["execution_dispatcher_invoked"] is False
    assert result["grants_execution"] is False
    assert result["weight_download"] is False
    assert result["generated_training_code"] is False
    assert result["user_explanation"] == USER_EXPLANATION
    assert result["audit"]["outcome"] == "refused"
    assert result["audit"]["budget"] == 0
    assert "fingerprint" in result


def test_nonzero_budget_refused() -> None:
    result = train_and_evaluate_fixture(execution_authorized=True, experiment_budget=1)
    assert result["status"] == "refused"
    assert result["code"] == "budget_must_remain_zero"
    assert result["started"] is False
    assert result["execution_dispatcher_invoked"] is False


def test_authorized_flag_still_refuses_while_class_disabled() -> None:
    result = train_and_evaluate_fixture(execution_authorized=True, experiment_budget=0)
    assert result["status"] == "refused"
    assert result["code"] == "class_disabled"
    assert result["started"] is False
    assert result["grants_execution"] is False


def test_l1_in_process_path_runs_when_authorized() -> None:
    """: explicit L1 class may train; supervised_worker stays refused."""
    result = train_and_evaluate_fixture(
        dataset_id="synthetic_in_repo",
        baseline_metric="accuracy",
        execution_authorized=True,
        experiment_budget=1,
        execution_class="in_process_registered",
        seed=0,
    )
    assert result["status"] == "completed"
    assert result["ok"] is True
    assert result["started"] is True
    assert result["weight_download"] is False
    assert result["generated_training_code"] is False
    assert result["l1_lab_path"] is True
    assert result["model"]["artifact_id"]
