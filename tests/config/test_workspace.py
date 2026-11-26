from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, get_args

import pytest

from agents.research_intake import Activity
from config.settings import ROOT, RetrievalSettings
from config.workspace import (
    CAPABILITY_CLASSES,
    CONFIG_FILENAME,
    MAX_CONFIG_BYTES,
    Role,
    RetrievalConfig,
    Workspace,
    WorkspaceConfig,
    WorkspaceConfigError,
    WorkspaceConfigNotFound,
    WorkspaceError,
    WorkspaceExists,
    WorkspaceNotFound,
    config_record,
    configuration_fingerprint,
    init_workspace,
    load_workspace,
    serialize_config,
    validate_config,
)

PLANTED = "sk-test-PLANTED0000000000000000000000"
_RETRIEVAL_ENV = (
    "ARC_RETRIEVAL_MODE",
    "ARC_RETRIEVAL_PRE_FUSION_K",
    "ARC_RETRIEVAL_RERANK_POOL",
    "ARC_RETRIEVAL_RRF_K0",
    "ARC_RETRIEVAL_BM25_WEIGHT",
    "ARC_RETRIEVAL_VECTOR_WEIGHT",
    "ARC_RETRIEVAL_EXPAND",
)


def _full() -> dict[str, Any]:
    """A valid configuration using every section, with fake values only."""
    return {
        "schema_version": 1,
        "providers": {
            "cloud": {
                "kind": "openai_compatible",
                "locality": "remote",
                "base_url": "https://api.example.invalid/v1",
                "credential": "cloud-key",
            },
            "local": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
            "scripted": {"kind": "scripted", "locality": "local"},
        },
        "routing": {
            "default": {"provider": "local", "model": "qwen2.5:7b"},
            "critic": {"provider": "cloud", "model": "gpt-4o-mini"},
        },
        "permissions": {
            "providers": ["local", "cloud", "scripted"],
            "literature_sources": ["arxiv"],
            "capability_classes": ["literature", "computation"],
        },
        "budgets": {"max_spend_usd": 2.5, "max_model_calls": 40},
        "capabilities": {"enabled": ["registered_operations:physics", "literature_review"]},
        "corpus": {"catalog": "corpus/chunk_catalog.jsonl", "retrieval": {"final_k": 4}},
    }


def _errors(data: Any) -> list[dict[str, str]]:
    with pytest.raises(WorkspaceConfigError) as caught:
        validate_config(data)
    return caught.value.errors


def _fields(data: Any) -> set[tuple[str, str]]:
    return {(item["field"], item["code"]) for item in _errors(data)}


def _write(root: Path, text: str | bytes) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / CONFIG_FILENAME
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


                                                                                


def test_init_writes_every_default_and_reload_matches(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    created = init_workspace(root)
    text = (root / CONFIG_FILENAME).read_bytes().decode("ascii")
    loaded = load_workspace(root)

    assert sorted(path.name for path in root.iterdir()) == [CONFIG_FILENAME]
    assert loaded.config == created.config == WorkspaceConfig()
    assert text == serialize_config(loaded.config)
    assert json.loads(text) == config_record(WorkspaceConfig())
    assert set(json.loads(text)) == {"schema_version", "providers", "routing", "permissions", "budgets", "pricing", "capabilities", "corpus"}
    assert "\r" not in text and text.endswith("}\n")
    assert loaded.fingerprint == created.fingerprint
    assert loaded.root == root.resolve()


def test_default_configuration_is_safe() -> None:
    config = WorkspaceConfig()
    assert config.providers == {} and config.routing == {}
    assert config.permissions.providers == [] and config.permissions.capability_classes == []
    assert config.permissions.downloads is False
    assert config.capabilities.enabled == []
    assert config.budgets.max_spend_usd == 0.0
    assert config.budgets.refinement.experiment_execution_budget == 0
    assert config.corpus.catalog is None


def test_serialization_and_fingerprint_do_not_depend_on_location(tmp_path: Path) -> None:
    first = init_workspace(tmp_path / "a", validate_config(_full()))
    second = init_workspace(tmp_path / "b", validate_config(_full()))
    assert (first.config_path).read_bytes() == (second.config_path).read_bytes()
    assert first.fingerprint == second.fingerprint
    assert load_workspace(tmp_path / "a").config == validate_config(_full())


def test_init_refuses_to_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root)
    before = (root / CONFIG_FILENAME).read_bytes()
    with pytest.raises(WorkspaceExists, match="overwrite=True"):
        init_workspace(root, validate_config(_full()))
    assert (root / CONFIG_FILENAME).read_bytes() == before

    replaced = init_workspace(root, validate_config(_full()), overwrite=True)
    assert load_workspace(root).config == replaced.config == validate_config(_full())
    assert sorted(path.name for path in root.iterdir()) == [CONFIG_FILENAME]


def test_init_uses_an_existing_directory_and_keeps_its_files(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "notes.txt").write_text("kept", encoding="utf-8")
    init_workspace(root)
    assert (root / "notes.txt").read_text(encoding="utf-8") == "kept"


def test_init_creates_only_the_workspace_directory(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceNotFound, match="does not exist"):
        init_workspace(tmp_path / "missing" / "ws")
    assert not (tmp_path / "missing").exists()
    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="not a directory"):
        init_workspace(file_path)
    with pytest.raises(WorkspaceError, match="empty"):
        init_workspace("")


def test_init_validates_a_constructed_configuration(tmp_path: Path) -> None:
    unchecked = WorkspaceConfig.model_validate({**_full(), "routing": {"default": {"provider": "nowhere", "model": "m"}}})
    with pytest.raises(WorkspaceConfigError, match="routing.default.provider"):
        init_workspace(tmp_path / "ws", unchecked)
    assert not (tmp_path / "ws").exists()


def test_load_reports_missing_workspace_and_configuration(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceNotFound, match="init_workspace"):
        load_workspace(tmp_path / "absent")
    (tmp_path / "plain").write_text("x", encoding="utf-8")
    with pytest.raises(WorkspaceNotFound, match="not a directory"):
        load_workspace(tmp_path / "plain")
    (tmp_path / "empty").mkdir()
    with pytest.raises(WorkspaceConfigNotFound, match=CONFIG_FILENAME):
        load_workspace(tmp_path / "empty")
    (tmp_path / "dir" / CONFIG_FILENAME).mkdir(parents=True)
    with pytest.raises(WorkspaceConfigError) as caught:
        load_workspace(tmp_path / "dir")
    assert caught.value.errors[0]["code"] == "not_a_file"


def test_load_reports_an_unreadable_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "ws"
    init_workspace(root)

    def refuse(self: Path) -> bytes:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    with pytest.raises(WorkspaceConfigError) as caught:
        load_workspace(root)
    assert caught.value.errors == [
        {"field": "(file)", "code": "unreadable", "message": f"{CONFIG_FILENAME} cannot be read (Permission denied)"}
    ]


def test_load_refuses_an_oversized_file(tmp_path: Path) -> None:
    _write(tmp_path, b" " * (MAX_CONFIG_BYTES + 1))
    with pytest.raises(WorkspaceConfigError) as caught:
        load_workspace(tmp_path)
    assert caught.value.errors[0]["code"] == "too_large"


def test_load_does_not_write(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root)
    before = (root / CONFIG_FILENAME).stat().st_mtime_ns, (root / CONFIG_FILENAME).read_bytes()
    load_workspace(root)
    assert ((root / CONFIG_FILENAME).stat().st_mtime_ns, (root / CONFIG_FILENAME).read_bytes()) == before
    assert sorted(path.name for path in root.iterdir()) == [CONFIG_FILENAME]


def test_a_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    _write(tmp_path, b"\xef\xbb\xbf" + serialize_config(WorkspaceConfig()).encode("ascii"))
    assert load_workspace(tmp_path).config == WorkspaceConfig()


                                                                                  


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b'{"schema_version": 1,', "malformed"),
        (b"", "malformed"),
        (b'{"schema_version": 1, "schema_version": 1}', "duplicate_key"),
        (b'{"schema_version": 1, "budgets": {"max_spend_usd": NaN}}', "malformed"),
        (b"\xff\xfe{}", "encoding"),
    ],
)
def test_malformed_files_fail_with_a_file_error(tmp_path: Path, raw: bytes, code: str) -> None:
    _write(tmp_path, raw)
    with pytest.raises(WorkspaceConfigError) as caught:
        load_workspace(tmp_path)
    assert [(item["field"], item["code"]) for item in caught.value.errors] == [("(file)", code)]


def test_malformed_json_names_the_position(tmp_path: Path) -> None:
    _write(tmp_path, '{\n  "schema_version": 1,\n  "providers": {,}\n}')
    with pytest.raises(WorkspaceConfigError, match="line 3 column"):
        load_workspace(tmp_path)


@pytest.mark.parametrize(
    ("data", "code"),
    [
        ([], "type"),
        ({}, "missing"),
        ({"schema_version": "1"}, "type"),
        ({"schema_version": True}, "type"),
        ({"schema_version": 2}, "unsupported_version"),
        ({"schema_version": 0}, "unsupported_version"),
    ],
)
def test_schema_version_is_checked_first(data: Any, code: str) -> None:
    errors = _errors(data)
    assert len(errors) == 1 and errors[0]["code"] == code


def test_unsupported_version_is_reported_even_with_unknown_fields() -> None:
    errors = _errors({"schema_version": 2, "future_section": {}})
    assert errors[0]["message"] == "version 2 is not supported; this ARC reads version 1"


@pytest.mark.parametrize(
    ("path", "value", "field"),
    [
        ((), ("telemetry", True), "telemetry"),
        (("providers", "cloud"), ("timeout", 3), "providers.cloud.timeout"),
        (("routing", "default"), ("fallback", "x"), "routing.default.fallback"),
        (("permissions",), ("network", True), "permissions.network"),
        (("budgets",), ("max_gpu_hours", 1), "budgets.max_gpu_hours"),
        (("budgets",), ("refinement", {"max_rounds": 1, "extra": 1}), "budgets.refinement.extra"),
        (("corpus", "retrieval"), ("depth", 3), "corpus.retrieval.depth"),
    ],
)
def test_unknown_fields_are_rejected_by_name(path: tuple[str, ...], value: tuple[str, Any], field: str) -> None:
    data = _full()
    target = data
    for key in path:
        target = target[key]
    target[value[0]] = value[1]
    errors = _errors(data)
    assert (field, "extra_forbidden") in {(item["field"], item["code"]) for item in errors}
    assert all("remove it" in item["message"] for item in errors if item["code"] == "extra_forbidden")


def test_unknown_role_is_rejected() -> None:
    data = _full()
    data["routing"]["summarizer"] = {"provider": "local", "model": "m"}
    assert any(item["field"].startswith("routing.summarizer") for item in _errors(data))


@pytest.mark.parametrize(
    ("section", "values", "field"),
    [
        ("budgets", {"max_retries": 11}, "budgets.max_retries"),
        ("budgets", {"max_spend_usd": -1}, "budgets.max_spend_usd"),
        ("budgets", {"wall_clock_seconds": 0}, "budgets.wall_clock_seconds"),
        ("budgets", {"max_model_calls": True}, "budgets.max_model_calls"),
        ("budgets", {"max_model_calls": "5"}, "budgets.max_model_calls"),
        ("budgets", {"max_concurrent_runs": 0}, "budgets.max_concurrent_runs"),
        ("budgets", {"refinement": {"experiment_execution_budget": 1}}, "budgets.refinement.experiment_execution_budget"),
        ("budgets", {"refinement": {"max_rounds": 0}}, "budgets.refinement.max_rounds"),
        ("budgets", {"method": {"max_candidates": 0, "max_revisions": 0, "max_depth": 0}}, "budgets.method.max_candidates"),
        ("budgets", {"method": {"max_candidates": True, "max_revisions": 0, "max_depth": 0}}, "budgets.method"),
        ("permissions", {"downloads": "yes"}, "permissions.downloads"),
        ("permissions", {"capability_classes": ["execution"]}, "permissions.capability_classes.0"),
    ],
)
def test_types_and_ranges_are_checked_per_field(section: str, values: dict[str, Any], field: str) -> None:
    data = _full()
    data[section].update(values)
    assert field in {item["field"] for item in _errors(data)}


@pytest.mark.parametrize(
    ("values", "field"),
    [
        ({"final_k": 0}, "corpus.retrieval.final_k"),
        ({"pre_fusion_k": 1001}, "corpus.retrieval.pre_fusion_k"),
        ({"bm25_weight": -0.5}, "corpus.retrieval.bm25_weight"),
        ({"mode": "bm25"}, "corpus.retrieval.mode"),
        ({"reranker_device": "tpu"}, "corpus.retrieval.reranker_device"),
        ({"embedding_model": "has space"}, "corpus.retrieval.embedding_model"),
    ],
)
def test_retrieval_fields_are_checked(values: dict[str, Any], field: str) -> None:
    data = _full()
    data["corpus"]["retrieval"].update(values)
    assert field in {item["field"] for item in _errors(data)}


def test_corpus_policy_and_identifiers_are_checked() -> None:
    data = _full()
    data["corpus"]["policy"] = "everything"
    data["permissions"]["literature_sources"] = ["Arxiv"]
    data["capabilities"]["enabled"] = ["registered_operations:chemistry"]
    fields = {item["field"] for item in _errors(data)}
    assert {"corpus.policy", "permissions.literature_sources", "capabilities.enabled"} <= fields


def test_every_shape_error_is_reported_together() -> None:
    data = _full()
    data["budgets"]["max_retries"] = -1
    data["corpus"]["retrieval"]["k0"] = 0
    data["permissions"]["typo"] = []
    fields = {item["field"] for item in _errors(data)}
    assert {"budgets.max_retries", "corpus.retrieval.k0", "permissions.typo"} <= fields


def _mutate(data: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    keys = dotted.split(".")
    target = data
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return data


@pytest.mark.parametrize(
    ("dotted", "value", "field", "code"),
    [
        ("routing.default.provider", "missing", "routing.default.provider", "unknown_provider"),
        ("permissions.providers", ["local", "scripted"], "routing.critic.provider", "not_permitted"),
        ("permissions.providers", ["local", "cloud", "scripted", "ghost"], "permissions.providers", "unknown_provider"),
        ("permissions.local_only", True, "permissions.providers", "contradiction"),
        ("providers.scripted.base_url", "http://127.0.0.1:1", "providers.scripted.base_url", "contradiction"),
        ("providers.scripted.locality", "remote", "providers.scripted.locality", "contradiction"),
        ("providers.scripted.credential", "some-key", "providers.scripted.credential", "contradiction"),
        ("providers.local.base_url", "http://192.168.1.20:8000/v1", "providers.local.base_url", "contradiction"),
        ("providers.local.base_url", None, "providers.local.base_url", "missing"),
        ("providers.cloud.base_url", "http://api.example.invalid/v1", "providers.cloud.base_url", "contradiction"),
        ("permissions.capability_classes", ["literature"], "capabilities.enabled", "not_permitted"),
        ("corpus.catalog", None, "corpus.catalog", "missing"),
        ("corpus.retrieval.final_k", 21, "corpus.retrieval.final_k", "range"),
        ("corpus.retrieval.bm25_weight", 0, "corpus.retrieval.vector_weight", "contradiction"),
    ],
)
def test_contradictions_name_the_field(dotted: str, value: Any, field: str, code: str) -> None:
    data = _mutate(_full(), dotted, value)
    if dotted == "corpus.retrieval.bm25_weight":
        data["corpus"]["retrieval"]["vector_weight"] = 0
    if dotted == "corpus.catalog":
        data["permissions"]["literature_sources"] = []
        data["permissions"]["source_actions"] = {}
    assert (field, code) in _fields(data)


def test_a_loopback_remote_server_may_use_http_and_rerank_off_ignores_final_k() -> None:
    data = _full()
    data["providers"]["cloud"]["base_url"] = "http://localhost:9000/v1"
    data["corpus"]["retrieval"].update({"mode": "hybrid_rrf", "final_k": 50})
    validate_config(data)


@pytest.mark.parametrize(
    "url",
    ["ftp://example.invalid", "https://user:pw@example.invalid", "https://example.invalid/v1?key=abc", "https://example.invalid#x", "https://:80", "https://example.invalid:99999"],
)
def test_bad_provider_urls_are_rejected(url: str) -> None:
    data = _full()
    data["providers"]["cloud"]["base_url"] = url
    assert "providers.cloud.base_url" in {item["field"] for item in _errors(data)}


                                                                        


@pytest.mark.parametrize(
    ("given", "stored"),
    [("corpus/chunks.jsonl", "corpus/chunks.jsonl"), ("./corpus//chunks.jsonl", "corpus/chunks.jsonl"), ("chunks.jsonl", "chunks.jsonl")],
)
def test_relative_paths_are_canonical(given: str, stored: str) -> None:
    data = _full()
    data["corpus"]["catalog"] = given
    assert validate_config(data).corpus.catalog == stored


@pytest.mark.parametrize("given", ["../chunks.jsonl", "corpus/../../x", "/etc/chunks", "C:/data/chunks", "C:chunks", "corpus\\chunks.jsonl", ".", ""])
def test_paths_outside_the_workspace_are_rejected(given: str) -> None:
    data = _full()
    data["corpus"]["catalog"] = given
    assert "corpus.catalog" in {item["field"] for item in _errors(data)}


def test_paths_resolve_against_the_workspace_root(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", validate_config(_full()))
    assert workspace.catalog_path() == (tmp_path / "ws").resolve() / "corpus" / "chunk_catalog.jsonl"
    assert workspace.resolve("a/b.txt") == (tmp_path / "ws").resolve() / "a" / "b.txt"
    with pytest.raises(WorkspaceError, match="leave the workspace"):
        workspace.resolve("../outside")
    assert Workspace(root=(tmp_path / "ws").resolve(), config=WorkspaceConfig()).catalog_path() is None


def test_a_link_out_of_the_workspace_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = init_workspace(tmp_path / "ws")
    try:
        os.symlink(outside, tmp_path / "ws" / "corpus", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating a symbolic link is not permitted here")
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        workspace.resolve("corpus/chunks.jsonl")


                                                                              


def test_fingerprint_is_stable_under_key_order_set_order_and_number_spelling() -> None:
    base = configuration_fingerprint(validate_config(_full()))
    reordered = _full()
    reordered["permissions"]["providers"] = ["scripted", "cloud", "local"]
    reordered["capabilities"]["enabled"] = list(reversed(reordered["capabilities"]["enabled"]))
    reordered["budgets"]["max_spend_usd"] = 2.50
    reordered["corpus"]["retrieval"]["bm25_weight"] = 1
    reordered["corpus"]["catalog"] = "./corpus/chunk_catalog.jsonl"
    shuffled = {key: reordered[key] for key in reversed(list(reordered))}
    assert configuration_fingerprint(validate_config(shuffled)) == base
    assert configuration_fingerprint(validate_config(_full())) == base


def test_explicit_defaults_and_omitted_defaults_have_one_fingerprint() -> None:
    explicit = config_record(validate_config({"schema_version": 1}))
    assert configuration_fingerprint(validate_config(explicit)) == configuration_fingerprint(WorkspaceConfig())


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("budgets.max_model_calls", 41),
        ("budgets.refinement", {"max_rounds": 2}),
        ("routing.default.model", "qwen2.5:14b"),
        ("providers.cloud.credential", "cloud-key-2"),
        ("corpus.catalog", "corpus/other.jsonl"),
        ("corpus.retrieval.final_k", 3),
        ("permissions.downloads", True),
        ("capabilities.enabled", ["registered_operations:physics", "literature_review", "registered_operations:computer_science"]),
    ],
)
def test_fingerprint_changes_when_a_setting_changes(dotted: str, value: Any) -> None:
    changed = _mutate(_full(), dotted, value)
    if dotted == "capabilities.enabled":
        changed["permissions"]["capability_classes"] = ["literature", "computation"]
    assert configuration_fingerprint(validate_config(changed)) != configuration_fingerprint(validate_config(_full()))


def test_fingerprint_is_pinned_for_the_default_configuration() -> None:
    record = {"fingerprint_version": 1, "configuration": config_record(WorkspaceConfig())}
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert configuration_fingerprint(WorkspaceConfig()) == hashlib.sha256(encoded).hexdigest()


                                                                              


def _secret_cases() -> list[tuple[str, dict[str, Any]]]:
    unknown = _full()
    unknown["providers"]["cloud"]["api_key"] = PLANTED
    credential = _full()
    credential["providers"]["cloud"]["credential"] = PLANTED
    userinfo = _full()
    userinfo["providers"]["cloud"]["base_url"] = f"https://user:{PLANTED}@api.example.invalid/v1"
    query = _full()
    query["providers"]["cloud"]["base_url"] = f"https://api.example.invalid/v1?api_key={PLANTED}"
    name = _full()
    name["providers"][PLANTED] = {"kind": "scripted", "locality": "local"}
    model = _full()
    model["routing"]["default"]["model"] = PLANTED
    top = _full()
    top["openai_api_key"] = PLANTED
    source = _full()
    source["permissions"]["literature_sources"] = [PLANTED]
    return [
        ("unknown field", unknown),
        ("credential", credential),
        ("url userinfo", userinfo),
        ("url query", query),
        ("provider name", name),
        ("model", model),
        ("top-level key", top),
        ("source", source),
    ]


@pytest.mark.parametrize(("label", "data"), _secret_cases(), ids=[label for label, _ in _secret_cases()])
def test_a_planted_secret_is_rejected_and_never_repeated(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, label: str, data: dict[str, Any]
) -> None:
    caplog.set_level(logging.DEBUG)
    _write(tmp_path, json.dumps(data))
    with pytest.raises(WorkspaceConfigError) as caught:
        load_workspace(tmp_path)
    error = caught.value
    rendered = "\n".join([str(error), repr(error), json.dumps(error.errors), caplog.text])
    assert PLANTED not in rendered
    assert PLANTED[3:] not in rendered
    assert error.__cause__ is None and error.__context__ is None
    logging.getLogger("arc.test").exception("load failed", exc_info=error)
    assert PLANTED not in caplog.text


def test_credentials_are_kept_as_reference_names(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", validate_config(_full()))
    text = workspace.config_path.read_text(encoding="ascii")
    assert '"credential": "cloud-key"' in text
    cloud = set(json.loads(text)["providers"]["cloud"])
    assert {"kind", "locality", "base_url", "credential"} <= cloud
    assert cloud <= {"kind", "locality", "base_url", "credential", "models", "structured_output"}
    assert "sk-" not in text and "api_key" not in text.lower()
    assert workspace.manifest_record() == {"config_schema_version": 1, "config_fingerprint": workspace.fingerprint}


def test_a_credential_reference_is_not_resolved() -> None:
    data = _full()
    data["providers"]["cloud"]["credential"] = "never-stored-anywhere"
    assert validate_config(data).providers["cloud"].credential == "never-stored-anywhere"


                                                                                          


def test_retrieval_section_mirrors_retrieval_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _RETRIEVAL_ENV:
        monkeypatch.delenv(name, raising=False)
    assert set(RetrievalConfig.model_fields) == set(RetrievalSettings.model_fields)
    assert RetrievalConfig().to_settings() == RetrievalSettings()
    monkeypatch.setenv("ARC_RETRIEVAL_RERANK_POOL", "7")
    monkeypatch.setenv("ARC_RETRIEVAL_MODE", "hybrid_rrf")
    settings = RetrievalConfig(rerank_pool=25).to_settings()
    assert settings.rerank_pool == 25 and settings.mode == "hybrid_rrf_rerank"


def test_capability_classes_and_roles_match_the_code() -> None:
    assert set(CAPABILITY_CLASSES) == set(get_args(Activity))
    for role in get_args(Role):
        if role != "default":
            assert (ROOT / "src" / "prompts" / f"{role}.txt").is_file()


def test_name_sets_refuse_duplicates_and_are_stored_sorted() -> None:
    data = _full()
    assert validate_config(data).permissions.providers == ["cloud", "local", "scripted"]
    data["permissions"]["providers"] = ["local", "local"]
    assert ("permissions.providers", "value_error") in _fields(data)
