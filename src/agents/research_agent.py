from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import numpy as np

from agents.openai_adapter import OpenAIAdapter
from safe_logging import log_handled_failure
from tools.executor import ToolExecutor
from tools.registry import TOOLS_REGISTRY

logger = logging.getLogger(__name__)

_MIN_RESULT_CHARS = 80
_TEXT_FIELDS = {"text", "quote", "content", "support", "explanation"}


class ResearchAgent:
    def __init__(
        self,
        adapter: OpenAIAdapter,
        executor: ToolExecutor,
        max_steps: int = 5,
        max_result_chars: int = 4000,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if (
            isinstance(max_result_chars, bool)
            or not isinstance(max_result_chars, int)
            or max_result_chars < _MIN_RESULT_CHARS
        ):
            raise ValueError(
                f"max_result_chars must be an integer of at least {_MIN_RESULT_CHARS}"
            )
        self.adapter = adapter
        self.executor = executor
        self.max_steps = max_steps
        self.max_result_chars = max_result_chars

    def run(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            return _result(False, None, 0, "Question is required")

        schemas = [entry["schema"] for entry in TOOLS_REGISTRY.values()]
        messages: list[Mapping[str, Any]] = [
            {"role": "user", "content": question.strip()}
        ]
        previous_response_id: str | None = None
        seen_calls: set[tuple[str, str]] = set()
        steps = 0

        while steps < self.max_steps:
            steps += 1
            try:
                response = self.adapter.complete(
                    messages,
                    tools=schemas,
                    previous_response_id=previous_response_id,
                )
            except Exception:
                log_handled_failure(logger, "Research agent model request failed")
                return _result(False, None, steps, "Model request failed")

            calls = _function_calls(response)
            if calls is None:
                return _result(False, None, steps, "Model response was malformed")
            if not calls:
                answer = _final_answer(response)
                if answer is None:
                    return _result(
                        False,
                        None,
                        steps,
                        "Model response did not include an answer",
                    )
                return _result(True, answer, steps, None)

            outputs: list[dict[str, str]] = []
            for call in calls:
                try:
                    outputs.append(
                        _function_output(
                            call,
                            self.executor,
                            self.max_result_chars,
                            seen_calls,
                        )
                    )
                except ValueError:
                    return _result(False, None, steps, "Model response was malformed")
            if len(outputs) != len(calls):
                return _result(False, None, steps, "Model response was malformed")
            if steps >= self.max_steps:
                return _result(False, None, steps, "Tool step limit reached")

            response_id = _response_id(response)
            if response_id is None:
                return _result(False, None, steps, "Model response was malformed")
            previous_response_id = response_id
            messages = outputs

        return _result(False, None, steps, "Tool step limit reached")


def serialize_tool_result(envelope: Mapping[str, Any], limit: int) -> str:
    """Serialize an executor envelope without dropping provenance identifiers."""
    document = _jsonable(dict(envelope))
    encoded = json.dumps(document, ensure_ascii=False)
    if len(encoded) <= limit:
        return encoded

    shortened = _shorten_text(document)
    if isinstance(shortened, dict):
        shortened["truncated"] = True
    encoded = json.dumps(shortened, ensure_ascii=False)
    if len(encoded) <= limit:
        return encoded

    compact = {
        "ok": document.get("ok") if isinstance(document, dict) else False,
        "tool": document.get("tool") if isinstance(document, dict) else None,
        "error": document.get("error") if isinstance(document, dict) else None,
        "truncated": True,
        "provenance": _provenance(document),
    }
    encoded = json.dumps(compact, ensure_ascii=False)
    if len(encoded) <= limit:
        return encoded
    return json.dumps(
        {"ok": False, "truncated": True, "error": "Tool result exceeded the size limit"},
        ensure_ascii=False,
    )


def _function_output(
    call: Any,
    executor: ToolExecutor,
    limit: int,
    seen_calls: set[tuple[str, str]],
) -> dict[str, str]:
    call_id = _field(call, "call_id")
    name = _field(call, "name")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        raise ValueError("function call is missing call_id or name")
    arguments, error = _parse_arguments(_field(call, "arguments"))
    if error is not None:
        envelope = {"tool": name, "ok": False, "result": None, "error": error}
    else:
        signature = _call_signature(name, arguments)
        if signature in seen_calls:
            envelope = {
                "tool": name,
                "ok": False,
                "result": None,
                "error": "Repeated tool call",
            }
        else:
            seen_calls.add(signature)
            try:
                envelope = executor.execute(name, arguments)
            except Exception:
                log_handled_failure(logger, "Research agent tool execution failed")
                envelope = {
                    "tool": name,
                    "ok": False,
                    "result": None,
                    "error": "Tool execution failed",
                }
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": serialize_tool_result(envelope, limit),
    }


def _call_signature(name: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
    canonical = json.dumps(
        arguments,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return name, canonical


def _parse_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw, str):
        return None, "Invalid tool arguments"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, "Invalid tool arguments"
    if not isinstance(parsed, dict):
        return None, "Invalid tool arguments"
    return parsed, None


def _function_calls(response: Any) -> list[Any] | None:
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return None
    calls: list[Any] = []
    for item in output:
        if _field(item, "type") == "function_call":
            if not isinstance(_field(item, "call_id"), str) or not isinstance(
                _field(item, "name"), str
            ):
                return None
            calls.append(item)
    return calls


def _final_answer(response: Any) -> str | None:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return None


def _response_id(response: Any) -> str | None:
    value = getattr(response, "id", None)
    if isinstance(value, str) and value.strip():
        return value
    return None


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    return "<non-serializable>"


def _shorten_text(value: Any) -> Any:
    if isinstance(value, dict):
        shortened = {}
        for key, item in value.items():
            if key in _TEXT_FIELDS and isinstance(item, str) and len(item) > 120:
                shortened[key] = item[:117] + "..."
            else:
                shortened[key] = _shorten_text(item)
        return shortened
    if isinstance(value, list):
        return [_shorten_text(item) for item in value]
    return value


def _provenance(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            record = {
                key: node[key]
                for key in ("paper_id", "chunk_id", "page_start", "page_end", "quote")
                if key in node and isinstance(node[key], (str, int))
            }
            if record:
                found.append(record)
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


def _result(
    ok: bool,
    answer: str | None,
    steps: int,
    error: str | None,
) -> dict[str, Any]:
    return {"ok": ok, "answer": answer, "steps": steps, "error": error}
