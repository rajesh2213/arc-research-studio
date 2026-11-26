"""Per-stage token tables from stored run events ()."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StageTokens:
    stage: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_calls: int = 0
    tool_calls: int = 0


@dataclass
class TokenStageTable:
    stages: list[StageTokens] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    model_calls: int = 0
    note: str = "Counts come from recorded Usage/events only — not invented estimates."

    def record(self) -> dict[str, Any]:
        return {
            "stages": [asdict(item) for item in self.stages],
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "model_calls": self.model_calls,
            "note": self.note,
        }


def build_token_stage_table(events: list[dict[str, Any]] | None) -> TokenStageTable:
    by_stage: dict[str, StageTokens] = {}
    table = TokenStageTable()
    for event in events or []:
        if not isinstance(event, dict):
            continue
        event_type = event.get("event_type")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
                                                 
        if not metadata and isinstance(event.get("ops"), dict):
            metadata = event["ops"]
        if not metadata and isinstance(event.get("tokens"), dict):
            metadata = event["tokens"]
        stage = payload.get("stage") or event.get("stage") or "unspecified"
        if not isinstance(stage, str) or not stage:
            stage = "unspecified"
        row = by_stage.setdefault(stage, StageTokens(stage=stage))
        if event_type == "model_call" or event_type == "token_burn":
            if event_type == "model_call":
                row.model_calls += 1
                table.model_calls += 1
            inp = metadata.get("input_tokens")
            out = metadata.get("output_tokens")
            tot = metadata.get("total_tokens")
            if isinstance(inp, int) and not isinstance(inp, bool):
                row.input_tokens += inp
                table.total_input_tokens += inp
            if isinstance(out, int) and not isinstance(out, bool):
                row.output_tokens += out
                table.total_output_tokens += out
            if isinstance(tot, int) and not isinstance(tot, bool):
                row.total_tokens += tot
                table.total_tokens += tot
            elif isinstance(inp, int) or isinstance(out, int):
                add = (inp if isinstance(inp, int) else 0) + (out if isinstance(out, int) else 0)
                row.total_tokens += add
                table.total_tokens += add
        elif event_type == "tool_call":
            row.tool_calls += 1
    table.stages = [by_stage[key] for key in sorted(by_stage)]
    return table
