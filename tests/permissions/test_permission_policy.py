"""Permission policy semantics: default deny, scopes, denials, data classes and fail-closed configuration."""

from __future__ import annotations

import json
from typing import Any

import pytest

from config.workspace import WorkspaceConfigError, validate_config
from permissions import PermissionConfigError, PermissionPolicy, classify_model_input

PLANTED = "sk-test-PLANTED0000000000000000000000"
_GRAPH_DATA = ["research_question", "retrieved_literature", "generated_artifacts"]


def _config(permissions: dict[str, Any] | None = None, **budgets: Any) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.invalid/v1", "credential": "cloud-key"},
                "local": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
                "scripted": {"kind": "scripted", "locality": "local"},
            },
            "permissions": permissions or {},
            "budgets": budgets,
        }
    )


_GRANTS = {
    "providers": ["cloud", "local"],
    "provider_data": {"cloud": ["research_question"], "local": _GRAPH_DATA},
    "literature_sources": ["openalex"],
    "source_actions": {"openalex": ["search"]},
    "datasets": ["data/train.csv"],
    "capability_classes": ["literature", "computation"],
    "execution_classes": ["in_process_registered"],
    "downloads": True,
    "download_targets": ["model_weights:sentence-transformers/all-MiniLM-L6-v2"],
}


def _all_checks(policy: PermissionPolicy) -> list[Any]:
    return [
        policy.check_model_call("local", ["research_question"]),
        policy.check_literature_source("openalex", "search"),
        policy.check_dataset("data/train.csv"),
        policy.check_download("model_weights:sentence-transformers/all-MiniLM-L6-v2"),
        policy.check_capability("computation"),
        policy.check_execution("in_process_registered"),
    ]


def test_nothing_is_allowed_without_a_grant() -> None:
    decisions = _all_checks(PermissionPolicy(_config()))
    assert [decision.allowed for decision in decisions] == [False] * 6
    assert {decision.reason for decision in decisions} == {"no_grant"}
    assert all(decision.scope is None for decision in decisions)
    requests = [decision.approval_request() for decision in decisions]
    assert all(request["grantable"] and request["grant_scope"] == "run" and request["required_grant"] for request in requests)
    assert requests[0]["required_grant"] == {"providers": ["local"]}
    assert requests[1]["required_grant"] == {"literature_sources": ["openalex"], "source_actions": {"openalex": ["search"]}}
    assert requests[3]["required_grant"] == {"downloads": True, "download_targets": ["model_weights:sentence-transformers/all-MiniLM-L6-v2"]}


def test_valid_grants_allow_each_action_and_name_the_granting_scope() -> None:
    decisions = _all_checks(PermissionPolicy(_config(_GRANTS)))
    assert [(decision.allowed, decision.reason, decision.scope) for decision in decisions] == [(True, "granted", "workspace")] * 6
    assert all(decision.approval_request() is None for decision in decisions)


def test_budgets_never_grant_permission() -> None:
    generous = _config(None, max_spend_usd=1000.0, max_model_calls=100_000, max_capability_calls=100_000)
    assert not any(decision.allowed for decision in _all_checks(PermissionPolicy(generous)))
    assert "budgets" not in json.dumps(PermissionPolicy(_config(_GRANTS)).record())


def test_an_explicit_denial_beats_every_grant_at_any_scope() -> None:
    narrow_deny = PermissionPolicy(_config(_GRANTS), run={"deny": {"providers": ["local"], "datasets": ["data/train.csv"]}})
    assert (narrow_deny.check_model_call("local", []).reason, narrow_deny.check_model_call("local", []).scope) == ("explicitly_denied", "run")
    assert narrow_deny.check_dataset("data/train.csv").reason == "explicitly_denied"

    broad_deny = PermissionPolicy(
        _config({"deny": {"providers": ["cloud"], "execution_classes": ["in_process_registered"]}}),
        run={"providers": ["cloud"], "provider_data": {"cloud": ["research_question"]}, "execution_classes": ["in_process_registered"]},
    )
    decision = broad_deny.check_model_call("cloud", ["research_question"])
    assert (decision.allowed, decision.reason, decision.scope) == (False, "explicitly_denied", "workspace")
    assert not decision.grantable and decision.approval_request()["required_grant"] is None
    assert broad_deny.check_execution("in_process_registered").reason == "explicitly_denied"

    data_deny = PermissionPolicy(_config(_GRANTS), project={"deny": {"data_classes": ["retrieved_literature"]}})
    decision = data_deny.check_model_call("local", _GRAPH_DATA)
    assert (decision.reason, decision.scope) == ("explicitly_denied", "project")
    assert data_deny.check_model_call("local", ["research_question"]).allowed


def test_scope_precedence() -> None:
    run_only = PermissionPolicy(_config(), run={"capability_classes": ["literature"]})
    assert (run_only.check_capability("literature").allowed, run_only.check_capability("literature").scope) == (True, "run")
    assert not PermissionPolicy(_config()).check_capability("literature").allowed

    both = PermissionPolicy(_config({"capability_classes": ["literature"]}), project={"capability_classes": ["literature"]})
    assert both.check_capability("literature").scope == "workspace"

    workspace_local = PermissionPolicy(
        _config({"local_only": True}),
        run={"providers": ["cloud"], "provider_data": {"cloud": ["research_question"]}},
    )
    decision = workspace_local.check_model_call("cloud", ["research_question"])
    assert (decision.reason, decision.scope) == ("local_only", "workspace")

    run_local = PermissionPolicy(_config(_GRANTS), run={"local_only": True})
    assert (run_local.check_model_call("cloud", ["research_question"]).reason, run_local.check_model_call("cloud", []).scope) == ("local_only", "run")
    assert run_local.check_literature_source("openalex", "search").reason == "local_only"
    assert run_local.check_download("model_weights:sentence-transformers/all-MiniLM-L6-v2").reason == "local_only"
    assert run_local.check_model_call("local", _GRAPH_DATA).allowed
    assert run_local.check_dataset("data/train.csv").allowed
    assert run_local.record()["local_only"] is True


def test_a_provider_grant_does_not_cover_every_data_class() -> None:
    policy = PermissionPolicy(_config(_GRANTS))
    decision = policy.check_model_call("cloud", _GRAPH_DATA)
    assert (decision.allowed, decision.reason) == (False, "data_class_not_granted")
    assert decision.required_grant == {"provider_data": {"cloud": ["generated_artifacts", "retrieved_literature"]}}
    assert decision.data_classes == ("generated_artifacts", "research_question", "retrieved_literature")
    assert policy.check_model_call("cloud", ["research_question"]).allowed
    assert policy.check_model_call("cloud", []).allowed

    added = PermissionPolicy(_config(_GRANTS), run={"provider_data": {"cloud": ["retrieved_literature", "generated_artifacts"]}})
    assert added.check_model_call("cloud", _GRAPH_DATA).allowed

    restricted = PermissionPolicy(_config({**_GRANTS, "provider_data": {"cloud": ["restricted"], "local": ["restricted"]}}))
    assert restricted.check_model_call("cloud", ["restricted"]).reason == "restricted_data_remote"
    assert restricted.check_model_call("local", ["restricted"]).allowed


def test_literature_actions_are_granted_separately() -> None:
    policy = PermissionPolicy(_config(_GRANTS))
    assert policy.check_literature_source("openalex", "search").allowed
    full_text = policy.check_literature_source("openalex", "fetch_full_text")
    assert (full_text.reason, full_text.target) == ("no_grant", "openalex:fetch_full_text")
    assert policy.check_literature_source("crossref", "search").reason == "no_grant"


@pytest.mark.parametrize(
    ("check", "argument"),
    [
        ("check_model_call", "ghost"),
        ("check_model_call", PLANTED),
        ("check_dataset", "../outside.csv"),
        ("check_dataset", "/etc/passwd"),
        ("check_dataset", PLANTED),
        ("check_download", "weights"),
        ("check_download", "model_weights:https://example.invalid/w.bin"),
        ("check_capability", "execution"),
        ("check_execution", "quantum"),
    ],
)
def test_unknown_or_malformed_targets_are_denied_without_echo(check: str, argument: str) -> None:
    decision = getattr(PermissionPolicy(_config(_GRANTS)), check)(argument)
    assert (decision.allowed, decision.reason) == (False, "unknown_target")
    assert PLANTED not in json.dumps(decision.describe())
    assert not decision.grantable


def test_other_unknown_requests_are_denied() -> None:
    policy = PermissionPolicy(_config(_GRANTS))
    assert policy.check_literature_source("openalex", "scrape").reason == "unknown_target"
    assert policy.check_literature_source("Open Alex", "search").reason == "unknown_target"
    assert policy.check_model_call("local", ["secrets"]).reason == "unknown_target"
    assert policy.check_model_call("local", [], locality="remote").reason == "unknown_target"


@pytest.mark.parametrize("execution_class", ["supervised_worker"])
def test_execution_classes_with_unmet_prerequisites_stay_denied_when_granted(execution_class: str) -> None:
    policy = PermissionPolicy(_config({"execution_classes": [execution_class]}), run={"execution_classes": [execution_class]})
    decision = policy.check_execution(execution_class)
    assert (decision.allowed, decision.reason, decision.grantable) == (False, "prerequisite_unmet", False)


@pytest.mark.parametrize("execution_class", ["container", "generated_code"])
def test_container_and_generated_code_grantable_after_container_isolation(
    execution_class: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: True)
    policy = PermissionPolicy(_config({"execution_classes": [execution_class]}), run={"execution_classes": [execution_class]})
    decision = policy.check_execution(execution_class)
    assert decision.allowed is True
    assert decision.reason == "granted"


@pytest.mark.parametrize(
    ("scope", "permissions", "field"),
    [
        ("run", {"providers": ["local"], "deny": {"providers": ["local"]}}, "run.permissions.providers"),
        ("run", {"providers": ["ghost"]}, "run.permissions.providers"),
        ("project", {"provider_data": {"ghost": ["research_question"]}}, "project.permissions.provider_data"),
        ("run", {"deny": {"providers": ["ghost"]}}, "run.permissions.deny.providers"),
        ("run", {"download_targets": ["dataset:foo"]}, "run.permissions.download_targets"),
        ("run", {"local_only": True, "downloads": True}, "run.permissions.downloads"),
        ("run", {"local_only": True, "literature_sources": ["openalex"]}, "run.permissions.literature_sources"),
        ("run", {"local_only": True, "providers": ["cloud"]}, "run.permissions.providers"),
        ("run", {"source_actions": {"openalex": ["search"]}}, "run.permissions.source_actions"),
        ("project", {"datasets": ["a.csv"], "deny": {"datasets": ["a.csv"]}}, "project.permissions.datasets"),
        ("project", {"typo": []}, "project.typo"),
        ("run", {"execution_classes": ["anything"]}, "run.execution_classes.0"),
        ("run", {"provider_data": {"local": []}}, "run.provider_data"),
        ("run", {"datasets": ["../escape.csv"]}, "run.datasets"),
    ],
)
def test_contradictory_or_invalid_scopes_fail_closed(scope: str, permissions: dict[str, Any], field: str) -> None:
    with pytest.raises(PermissionConfigError) as caught:
        PermissionPolicy(_config(), **{scope: permissions})
    assert field in {item["field"] for item in caught.value.errors}


def test_contradictory_workspace_permissions_are_rejected_at_load() -> None:
    with pytest.raises(WorkspaceConfigError) as caught:
        _config({"datasets": ["a.csv"], "deny": {"datasets": ["a.csv"]}, "download_targets": ["dataset:x"]})
    assert {("permissions.datasets", "contradiction"), ("permissions.download_targets", "contradiction")} <= {
        (item["field"], item["code"]) for item in caught.value.errors
    }


def test_a_planted_secret_in_a_scope_is_refused_and_never_repeated() -> None:
    for permissions in ({"providers": [PLANTED]}, {"datasets": [PLANTED]}, {"download_targets": [f"dataset:{PLANTED}"], "downloads": True}):
        with pytest.raises(PermissionConfigError) as caught:
            PermissionPolicy(_config(), run=permissions)
        rendered = str(caught.value) + json.dumps(caught.value.errors)
        assert PLANTED not in rendered and PLANTED[3:] not in rendered


def test_graph_inputs_are_classified_and_anything_else_is_not() -> None:
    assert classify_model_input({"instructions": "x", "question": "q"}) == (("research_question",), ())
    assert classify_model_input(
        {
            "instructions": "x",
            "question": "q",
            "plan": {},
            "evidence": [],
            "citeable_ids": ["lora_2021"],
            "allowed_claim_ids": ["claim-001"],
            "gap_id": "gap-001",
            "hypothesis_id": "hypothesis-001",
            "previous_error": "Research task plan is invalid",
        }
    ) == (("generated_artifacts", "research_question", "retrieved_literature"), ())
    assert classify_model_input({"instructions": "x", "question": "q", "evidence": [], "synthesis": {}, "physics_operations": []}) == (
        ("generated_artifacts", "research_question", "retrieved_literature"),
        (),
    )
    assert classify_model_input({"question": "q", "notes": "x", PLANTED: 1}) == (("research_question",), ("(unnamed)", "notes"))
    assert classify_model_input("free text") == ((), ("(input)",))


def test_records_are_deterministic_and_hold_no_credentials() -> None:
    first = PermissionPolicy(_config(_GRANTS), run={"capability_classes": ["literature"]}).record()
    second = PermissionPolicy(_config(_GRANTS), run={"capability_classes": ["literature"]}).record()
    assert first == second and len(first["fingerprint"]) == 64
    assert set(first["scopes"]) == {"workspace", "project", "run"} and first["scopes"]["project"] is None
    assert "cloud-key" not in json.dumps(first)
    assert first != PermissionPolicy(_config(_GRANTS)).record()
