"""The provider contract and the scripted provider. No network."""

from __future__ import annotations

import json
import socket
from typing import Any

import pytest

from agents.research_schemas import ResearchPlan, SynthesisResult
from providers import (
    ModelIdentity,
    ProviderError,
    ScriptedFailure,
    ScriptedModelProvider,
    ScriptedResponse,
    Usage,
    model_identity_label,
)
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _graph, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _plan_dict() -> dict[str, Any]:
    return _PLAN.model_dump()


def test_a_scripted_response_returns_the_validated_output_with_its_usage() -> None:
    provider = ScriptedModelProvider(
        [ScriptedResponse(_PLAN, usage=Usage("reported", input_tokens=12, output_tokens=5), response_model="scripted-v1")]
    )
    result = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"instructions": "plan", "question": "q"})

    assert result.output is _PLAN
    assert result.call.status == "succeeded"
    assert result.call.usage.describe() == {"status": "reported", "input_tokens": 12, "output_tokens": 5, "total_tokens": None}
    assert result.call.response_model == "scripted-v1"
    assert result.call.identity.describe() == {
        "provider": "scripted",
        "kind": "scripted",
        "model": "scripted",
        "locality": "local",
        "context_length": None,
    }
    assert [(item.schema, item.input) for item in provider.consumed] == [(ResearchPlan, {"instructions": "plan", "question": "q"})]
    assert provider.remaining == 0
    assert provider.calls == [result.call]


@pytest.mark.parametrize(
    "output",
    [
        lambda: _plan_dict(),
        lambda: json.dumps(_plan_dict()),
        lambda: "```json\n" + json.dumps(_plan_dict()) + "\n```",
    ],
    ids=["dict", "json-text", "fenced-json"],
)
def test_dicts_and_json_text_are_validated_against_the_schema(output: Any) -> None:
    provider = ScriptedModelProvider([output()])
    assert provider.with_structured_output(ResearchPlan).invoke("q") == _PLAN
    assert provider.last_call is not None and provider.last_call.usage.status == "unavailable"


@pytest.mark.parametrize(
    ("output", "code"),
    [
        ({"subquestions": "not a list"}, "schema_mismatch"),
        (SynthesisResult.model_construct(), "schema_mismatch"),
        ("{not json", "malformed_output"),
        ("   ", "empty_output"),
    ],
)
def test_invalid_outputs_fail_with_a_code_and_are_recorded(output: Any, code: str) -> None:
    provider = ScriptedModelProvider([ScriptedResponse(output, usage=Usage("reported", input_tokens=3))])
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == code
    assert caught.value.usage.input_tokens == 3
    assert "not a list" not in str(caught.value)
    assert provider.last_call is not None
    assert (provider.last_call.status, provider.last_call.error_code, provider.last_call.usage.input_tokens) == ("failed", code, 3)


def test_a_scripted_failure_raises_its_code_with_usage() -> None:
    provider = ScriptedModelProvider([ScriptedFailure("timeout", usage=Usage("reported", input_tokens=40))])
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "timeout"
    assert caught.value.identity == provider.identity
    assert provider.last_call is not None and provider.last_call.error_code == "timeout"
    assert provider.last_call.usage.input_tokens == 40


def test_an_exception_entry_is_raised_as_given() -> None:
    boom = RuntimeError("adapter defect")
    provider = ScriptedModelProvider([boom])
    with pytest.raises(RuntimeError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value is boom
    assert provider.last_call is not None and provider.last_call.error_code == "unexpected_error"


def test_an_exhausted_script_fails_without_fallback() -> None:
    provider = ScriptedModelProvider([_PLAN])
    provider.with_structured_output(ResearchPlan).invoke("q")
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "script_exhausted"
    assert [call.status for call in provider.calls] == ["succeeded", "failed"]
    provider.add(_PLAN)
    assert provider.with_structured_output(ResearchPlan).invoke("q") == _PLAN


def test_only_pydantic_schemas_are_accepted() -> None:
    with pytest.raises(TypeError):
        ScriptedModelProvider().with_structured_output(dict)  # type: ignore[arg-type]


def test_usage_never_invents_counts() -> None:
    assert Usage.from_counts(None, None, None) == Usage.unavailable()
    assert Usage.from_counts(10, None) == Usage("reported", input_tokens=10)
    assert Usage.from_counts(True, -1, "5") == Usage.unavailable()
    with pytest.raises(ValueError):
        Usage("unavailable", input_tokens=1)
    with pytest.raises(ValueError):
        Usage("reported")
    with pytest.raises(ValueError):
        Usage("reported", input_tokens=-2)


def test_identity_validation_and_labels() -> None:
    identity = ModelIdentity(provider="local", kind="openai_compatible", model="qwen2.5:7b", locality="local", context_length=32768)
    assert identity.label == "local/qwen2.5:7b"
    assert identity.describe()["context_length"] == 32768
    with pytest.raises(ValueError):
        ModelIdentity(provider="p", kind="k", model="m", locality="nearby")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ModelIdentity(provider="p", kind="k", model="m", locality="local", context_length=0)

    class Legacy:
        model_name = "legacy-model"

    assert model_identity_label(ScriptedModelProvider(identity=identity)) == "local/qwen2.5:7b"
    assert model_identity_label(Legacy()) == "legacy-model"
    assert model_identity_label(object()) == "object"


def test_provider_errors_use_known_codes() -> None:
    with pytest.raises(ValueError):
        ProviderError("made_up", "x")


def test_the_graph_runs_on_the_scripted_provider_and_records_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )
    result = graph.invoke({"question": _QUESTION})

    assert result.get("error") is None
    assert model.remaining == 0
    assert all(call.status == "succeeded" for call in model.calls)
    assert [call.schema for call in model.calls] == [schema.__name__ for schema in model.schemas]
    assert model.schemas[0] is ResearchPlan
    assert model.inputs[0]["question"] == _QUESTION
    assert "scripted/scripted" in json.dumps(result["decision_records"], default=str)


def test_a_failed_scripted_call_takes_the_graph_error_path(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, model = _graph(monkeypatch, [ScriptedFailure("timeout")], RecordingExecutor({"ok": True, "result": [], "error": None}))
    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Planning failed"
    assert [(call.status, call.error_code) for call in model.calls] == [("failed", "timeout")]
