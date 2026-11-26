from __future__ import annotations

from typing import Any
import json

from langchain_core.messages import HumanMessage, ToolMessage

from agents.langchain_adapter import LangChainModelAdapter
from agents.research_agent import _call_signature, serialize_tool_result
from tools.executor import ToolExecutor
from tools.langchain_tools import build_langchain_tools


class LangChainResearchAgent:
    def __init__(
        self,
        adapter: LangChainModelAdapter,
        executor: ToolExecutor,
        max_steps: int = 5,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")

        self.adapter = adapter
        self.executor = executor
        self.tools = build_langchain_tools(executor)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.max_steps = max_steps

    def run(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            return {
                "ok": False,
                "answer": None,
                "steps": 0,
                "error": "Invalid question",
            }

        messages = [HumanMessage(content=question.strip())]
        seen_calls: set[tuple[str, str]] = set()
        step = 0

        try:
            model = self.adapter.bind_tools(self.tools)

            for step in range(1, self.max_steps+1):
                response = model.invoke(messages)

                if not response.tool_calls:
                    answer = response.content

                    if not isinstance(answer, str) or not answer.strip():
                        return {
                            "ok": False,
                            "answer": None,
                            "steps": step,
                            "error": "Model response did not include an answer",
                        }

                    return {
                        "ok": True,
                        "answer": answer,
                        "steps": step,
                        "error": None,
                    }

                if step == self.max_steps:
                    return {
                        "ok": False,
                        "answer": None,
                        "steps": step,
                        "error": "Tool step limit reached",
                    }

                messages.append(response)

                for call in response.tool_calls:
                    tool_name = call["name"]
                    arguments = call["args"]
                    call_id = call["id"]

                    tool = self.tools_by_name.get(tool_name)

                    if tool is None:
                        return {
                            "ok": False,
                            "answer": None,
                            "steps": step,
                            "error": f"Unknown tool: {tool_name}",
                        }

                    signature = (
                        _call_signature(tool_name, arguments)
                        if isinstance(arguments, dict)
                        else None
                    )
                    if signature is not None and signature in seen_calls:
                        tool_output = serialize_tool_result(
                            {
                                "tool": tool_name,
                                "ok": False,
                                "result": None,
                                "error": "Repeated tool call",
                            },
                            4000,
                        )
                    else:
                        if signature is not None:
                            seen_calls.add(signature)
                        try:
                            tool_output = tool.invoke(arguments)
                        except Exception:
                            tool_output = json.dumps({
                                "ok": False,
                                "answer": None,
                                "steps": step,
                                "error": f"Tool {tool_name} invocation failed",
                            })

                    messages.append(
                        ToolMessage(
                            content=tool_output,
                            tool_call_id=call_id,
                        )
                    )

        except Exception:
            return {
                "ok": False,
                "answer": None,
                "steps": step,
                "error": "An unexpected error occurred",
            }
        return {
            "ok": False,
            "answer": None,
            "steps": self.max_steps,
            "error": "Tool step limit reached",
        }
