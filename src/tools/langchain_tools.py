from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import ConfigDict, Field, create_model

from tools.executor import ToolExecutor
from tools.registry import TOOLS_REGISTRY
from agents.research_agent import serialize_tool_result


def _build_args_schema(schema: dict[str, Any]) -> type:
    input_schema = schema["input_schema"]
    properties = input_schema["properties"]
    required = input_schema.get("required") or []

    fields: dict[str, Any] = {}
    for name, spec in properties.items():
        python_type = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
        }.get(spec["type"], Any)
        enum_values = spec.get("enum")
        if isinstance(enum_values, list) and enum_values:
            python_type = Literal[tuple(enum_values)]
        if name in required:
            default = ...
        else:
            default = spec.get("default", None)

        constraints: dict[str, Any] = {"description": spec.get("description", "")}
        if spec.get("type") == "integer":
            constraints["strict"] = True
            if spec.get("minimum") is not None:
                constraints["ge"] = spec["minimum"]
            if spec.get("maximum") is not None:
                constraints["le"] = spec["maximum"]
        fields[name] = (python_type, Field(default=default, **constraints))
    return create_model(
        f"{schema['name'].title().replace('_', '')}Args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _make_tool_callable(
    executor: ToolExecutor,
    tool_name: str,
):
    def execute_tool(**arguments: Any) -> str:
        arguments = {
            key: value
            for key, value in arguments.items()
            if value is not None
        }
        result = executor.execute(tool_name, arguments)
        return serialize_tool_result(result, 4000)
    return execute_tool


def build_langchain_tools(executor: ToolExecutor) -> list[StructuredTool]:
    tools: list[StructuredTool] = []

    for tool_name, entry in TOOLS_REGISTRY.items():
        schema = entry["schema"]
        args_schema = _build_args_schema(schema)

        tool = StructuredTool.from_function(
            func=_make_tool_callable(executor, tool_name),
            name=tool_name,
            description=schema.get("description", ""),
            args_schema=args_schema,
        )
        tools.append(tool)

    return tools
