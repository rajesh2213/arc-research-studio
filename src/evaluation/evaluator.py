from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class EvaluationResult:
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EvaluationResult:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            score=float(data.get("score", 0.0)),
            metrics={k: float(v) for k, v in (data.get("metrics") or {}).items()},
            errors=list(data.get("errors") or []),
            meta=dict(data.get("meta") or {}),
        )


class Evaluator:
    def __init__(self, name: str = "eval"):
        self.name = name
        self.metrics: dict[str, float] = {}
        self.errors: list[str] = []
        self.meta: dict[str, Any] = {"name": name}

    def add(self, key: str, value: float) -> None:
        self.metrics[key] = float(value)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def update_meta(self, **kwargs: Any) -> None:
        self.meta.update(kwargs)

    def finalize(
        self,
        weights: dict[str, float] | None = None,
        score_fn: Callable[[dict[str, float]], float] | None = None,
    ) -> EvaluationResult:
        if score_fn is not None:
            score = float(score_fn(self.metrics))
        elif weights:
            total_w = sum(weights.get(k, 0.0) for k in self.metrics) or 1.0
            score = (
                sum(self.metrics[k] * weights.get(k, 0.0) for k in self.metrics)
                / total_w
            )
        elif self.metrics:
            score = sum(self.metrics.values()) / len(self.metrics)
        else:
            score = 0.0
            self.error("No metrics recorded.")

        return EvaluationResult(
            score=score,
            metrics=dict(self.metrics),
            errors=list(self.errors),
            meta=dict(self.meta),
        )    



def compare_results(results: dict[str, EvaluationResult]) -> dict[str, Any]:
    return {
        name: {
            "score": r.score,
            "metrics": r.metrics,
            "errors": r.errors,
        }
        for name, r in results.items()
    }
