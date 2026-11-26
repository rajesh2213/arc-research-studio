from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

DEFAULT_MODEL_NAME = "gpt-4o-mini"


class OpenAIAdapter:
    def __init__(
        self,
        model_name: str | None = None,
        client: Any | None = None,
        *,
        api_key: str | None = None,
        credentials: Any | None = None,
        credential_reference: str | None = None,
    ) -> None:
        self.model_name = (
            model_name
            or os.getenv("ARC_EVAL_MODEL")
            or os.getenv("ARC_ANSWER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or DEFAULT_MODEL_NAME
        )
        if client is None:
            from openai import OpenAI

            try:
                key = resolve_openai_api_key(
                    api_key=api_key,
                    credentials=credentials,
                    reference=credential_reference,
                )
            except OpenAIKeyUnavailable as exc:
                raise ValueError(str(exc)) from exc
            self.client = OpenAI(api_key=key)
        else:
            self.client = client

    def format_tools(
        self,
        schemas: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Convert registry schemas into Responses API function tools."""
        if schemas is None:
            from tools.registry import TOOLS_REGISTRY

            schemas = [entry["schema"] for entry in TOOLS_REGISTRY.values()]

        tools: list[dict[str, Any]] = []
        for schema in schemas:
            name = schema.get("name")
            parameters = schema.get("input_schema")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Tool schema is missing a name")
            if not isinstance(parameters, dict):
                raise ValueError(f"Tool schema {name!r} is missing input_schema")
            tools.append(
                {
                    "type": "function",
                    "name": name,
                    "description": schema.get("description") or "",
                    "parameters": parameters,
                    "strict": False,
                }
            )
        return tools

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        previous_response_id: str | None = None,
        temperature: float = 0.0,
    ) -> Any:
        if not messages:
            raise ValueError("messages are required")
        formatted_tools = self.format_tools(tools)
        request: dict[str, Any] = {
            "model": self.model_name,
            "input": list(messages),
            "tools": formatted_tools,
            "temperature": temperature,
            "store": False,
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id
        response = self.client.responses.create(**request)
        output = getattr(response, "output", None)
        if not output:
            raise RuntimeError("OpenAI returned no response output.")
        return response
