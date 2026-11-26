""": AI/ML interactive model laboratory — train/eval, curves, predict, Scenario 1."""

from __future__ import annotations

from pathlib import Path

from agents.bounded_ml_training import train_and_evaluate_fixture
from capabilities.invocation import CapabilityInvoker
from packs.aiml.artifacts import clear_registry, compare_weight_digests, export_weight_artifact, refuse_third_party_weights
from packs.aiml.baselines import list_baselines
from packs.aiml.curves import validate_curve_document
from packs.aiml.datasets import list_datasets, load_split
from packs.aiml.efficiency import resolve_train_caps
from packs.aiml.lab import lab_catalog, run_lab_session
from packs.aiml.pack import INVESTIGATE_ID, PREDICT_ID, TRAIN_EVAL_ID, aiml_lab_pack
from packs.aiml.templates import train_eval_l1_specification
from packs.aiml.train import run_bounded_train_eval
from packs.aiml.workflow import investigate_architecture_idea
from packs.registry import DomainPackRegistry, builtin_pack_registry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def setup_function() -> None:
    clear_registry()


def test_synthetic_datasets_and_caps() -> None:
    ids = {item["dataset_id"] for item in list_datasets()}
    assert ids >= {"synthetic_blobs_2d", "synthetic_xor", "synthetic_in_repo"}
    split = load_split("synthetic_blobs_2d", split="train", n=32, seed=0)
    assert split["downloaded"] is False
    assert split["n_split"] >= 1
    assert {item["baseline_id"] for item in list_baselines()} >= {"majority_class", "logistic_l2"}
    eco = resolve_train_caps("economical")
    high = resolve_train_caps("high_rigor")
    assert eco["max_samples"] < high["max_samples"]
    assert eco["max_epochs"] < high["max_epochs"]
    assert eco["gpu"] is False


def test_unauthorized_train_refuses() -> None:
    refused = run_bounded_train_eval({"execution_authorized": False, "experiment_budget": 1})
    assert refused["status"] == "refused"
    assert refused["started"] is False
    assert refused["weight_download"] is False
    assert refused["generated_training_code"] is False


def test_authorized_l1_train_eval_curves_and_baselines() -> None:
    result = run_bounded_train_eval(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "execution_class": "in_process_registered",
            "dataset_id": "synthetic_blobs_2d",
            "cost_mode": "balanced",
            "seed": 0,
            "n": 48,
            "epochs": 40,
        }
    )
    assert result["ok"] is True
    assert result["status"] == "completed"
    assert result["started"] is True
    assert result["weight_download"] is False
    assert result["generated_training_code"] is False
    assert result["novelty_claim"] is False
    assert result["metrics"]["test_accuracy"] >= result["metrics"]["majority_test_accuracy"] - 1e-9
    assert result["curves"]["loss"]
    assert result["curves"]["accuracy"]
    assert result["model"]["artifact_id"]
    assert result["model"]["weights_digest"]
    assert result["model"]["third_party_weights"] is False
    render = validate_curve_document(result["curve_document"])
    assert render["renderable"] is True
    assert render["renderer_id"] == "aiml.training_curves"
    assert result["curve_document"]["representation"] == "chart"
    assert result["curve_document"]["content_fingerprint"]


def test_weight_export_compare_and_third_party_refusal() -> None:
    train = run_bounded_train_eval(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "dataset_id": "synthetic_blobs_2d",
            "seed": 1,
        }
    )
    artifact_id = train["model"]["artifact_id"]
    export = export_weight_artifact(artifact_id=artifact_id)
    assert export["ok"] is True
    assert export["weights_digest"] == train["model"]["weights_digest"]
    assert export["third_party_weights"] is False
    assert export["weight_download"] is False

    train2 = run_bounded_train_eval(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "dataset_id": "synthetic_blobs_2d",
            "seed": 2,
            "epochs": 5,
        }
    )
    compare = compare_weight_digests(artifact_id, train2["model"]["artifact_id"])
    assert compare["ok"] is True
    assert compare["digests_equal"] is False

    refused = refuse_third_party_weights("download")
    assert refused["status"] == "refused"
    assert refused["code"] == "third_party_weights_forbidden"


def test_prediction_playground_on_registered_artifact() -> None:
    session = run_lab_session(
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "dataset_id": "synthetic_blobs_2d",
            "seed": 0,
        }
    )
    assert session["ok"] is True
    assert session["curves_inspectable"] is True
    artifact_id = session["train_eval"]["model"]["artifact_id"]

    registry = DomainPackRegistry()
    registry.register(aiml_lab_pack())
    invoker = CapabilityInvoker()
    pred = registry.invoke(
        PREDICT_ID,
        {"artifact_id": artifact_id, "features": [[1.0, 1.0], [-1.0, -1.0]]},
        invoker=invoker,
    )
    assert pred.ok is True
    assert pred.result["ok"] is True
    assert len(pred.result["predictions"]) == 2
    assert pred.result["third_party_weights"] is False
    assert pred.result["novelty_claim"] is False


def test_scenario1_architecture_idea_flow() -> None:
    result = investigate_architecture_idea(
        {
            "idea": "Use L2 logistic regression as a linear classifier on synthetic blobs",
            "execution_authorized": True,
            "experiment_budget": 1,
            "cost_mode": "economical",
            "dataset_id": "synthetic_blobs_2d",
            "run_predict": True,
        }
    )
    assert result["ok"] is True
    assert result["entry_mode"] == "idea"
    assert result["scenario"].startswith("Scenario 1")
    assert result["discovery_claim"] is False
    assert result["novelty_claim"] is False
    assert result["prior_art"]
    assert any(item.get("baseline_id") == "logistic_l2" for item in result["prior_art"])
    assert result["train_eval"]["ok"] is True
    assert result["curves_inspectable"] is True
    assert result["curve_document"]["representation"] == "chart"
    assert result["weight_export"]["ok"] is True
    assert result["predict"]["ok"] is True
    assert result["efficiency"]["rigor_equivalence_claimed"] is False
    conclusion = result["conclusion"]
    assert conclusion["discovery_claim"] is False
    assert conclusion["novelty_claim"] is False
    assert conclusion["status"] == "rediscovery_or_baseline_match"


def test_fu05_supervised_worker_still_refuses_nonzero_budget() -> None:
    result = train_and_evaluate_fixture(execution_authorized=True, experiment_budget=1)
    assert result["status"] == "refused"
    assert result["code"] == "budget_must_remain_zero"
    assert result["started"] is False


def test_fu05_l1_path_runs_when_authorized() -> None:
    result = train_and_evaluate_fixture(
        dataset_id="synthetic_in_repo",
        baseline_metric="accuracy",
        execution_authorized=True,
        experiment_budget=1,
        execution_class="in_process_registered",
        cost_mode="balanced",
        seed=0,
    )
    assert result["ok"] is True
    assert result["status"] == "completed"
    assert result["l1_lab_path"] is True
    assert result["fu05_supervised_worker"] is False
    assert result["weight_download"] is False
    assert result["model"]["artifact_id"]


def test_l1_template_and_lab_catalog() -> None:
    spec = train_eval_l1_specification()
    assert spec["complete"] is True
    assert spec["execution_level"] == "L1"
    assert spec["operation"] == TRAIN_EVAL_ID
    assert spec["specification_fingerprint"]
    catalog = lab_catalog()
    assert catalog["supervised_worker_enabled"] is False
    assert "synthetic_blobs_2d" in {item["dataset_id"] for item in catalog["datasets"]}


def test_pack_registers_and_invokes_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "aiml:train_eval" not in source
    assert "aiml.lab" not in source

    registry = DomainPackRegistry()
    bundle = registry.register(aiml_lab_pack())
    assert bundle.pack_id == "aiml.lab"
    assert bundle.manifest.version == "1.0.0"
    invoker = CapabilityInvoker()
    train = registry.invoke(
        TRAIN_EVAL_ID,
        {
            "execution_authorized": True,
            "experiment_budget": 1,
            "dataset_id": "synthetic_xor",
            "cost_mode": "economical",
        },
        invoker=invoker,
    )
    assert train.ok is True
    assert train.result["ok"] is True

    idea = registry.invoke(
        INVESTIGATE_ID,
        {
            "idea": "majority class baseline for binary labels",
            "execution_authorized": True,
            "experiment_budget": 1,
            "run_predict": False,
        },
        invoker=invoker,
    )
    assert idea.ok is True
    assert idea.result["ok"] is True
    assert idea.result["discovery_claim"] is False
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_registry_includes_aiml_pack() -> None:
    registry = builtin_pack_registry(include_hello=False, include_molecular=False)
    assert "aiml.lab" in registry.pack_ids()
