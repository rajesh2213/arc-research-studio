from __future__ import annotations

import os
from typing import Any

from langchain_openai import ChatOpenAI


class LangChainModelAdapter:
    def __init__(
        self,
        model_name: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = (
            model_name
            or os.getenv("ARC_EVAL_MODEL")
            or os.getenv("ARC_ANSWER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-4o-mini"
        )

        if model is not None:
            self.model = model
        else:
            self.model = ChatOpenAI(
                model=self.model_name,
                temperature=0,
            )


    def bind_tools(
        self,
        tools: list[Any],
    ) -> Any:
        return self.model.bind_tools(tools)


    def with_structured_output(self, schema: type):
        return self.model.with_structured_output(schema)
