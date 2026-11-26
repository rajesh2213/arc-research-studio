"""Minimal RAGAS Faithfulness / Answer Relevancy smoke for .venv-ragas ONLY.

Usage:
  .venv-ragas\\Scripts\\python.exe experiments/evaluation/ragas_isolated_smoke.py

Does not modify the main ARC environment. Records evaluator_impl=ragas.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


async def main() -> None:
    load_dotenv(ROOT / ".env")
                                                                      
    try:
        import ragas  # noqa: F401
        from ragas.metrics import AnswerRelevancy, Faithfulness  # noqa: F401
    except ImportError as exc:
        print(
            "RAGAS import failed. Use the isolated .venv-ragas environment:\n"
            "  python -m venv .venv-ragas\n"
            "  .venv-ragas\\Scripts\\python.exe -m pip install -r requirements-ragas.txt\n"
            f"Error: {exc}"
        )
        raise SystemExit(2) from exc
    print(f"ragas {getattr(ragas, '__version__', '?')} import ok")

    from evaluation.ragas_evaluator import RagasAnswerEvaluator

    evaluator = RagasAnswerEvaluator()
    question = "What does LoRA freeze during adaptation?"
    answer = (
        "LoRA freezes the pretrained model weights and trains low-rank "
        "update matrices instead of full fine-tuning."
    )
    contexts = [
        {
            "chunk_id": "demo_1",
            "paper_id": "lora_2021",
            "text": (
                "We propose LoRA, which freezes the pretrained model weights "
                "and injects trainable rank decomposition matrices."
            ),
        }
    ]

    t0 = time.perf_counter()
    result = await evaluator.evaluate_one(question, answer, contexts)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    result = dict(result)
    result["evaluator_impl"] = "ragas"
    result["ragas_version"] = getattr(__import__("ragas"), "__version__", None)
    result["latency_ms"] = round(latency_ms, 2)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "experiments" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ragas_isolated_smoke_{stamp}.json"
    latest = out_dir / "ragas_isolated_smoke_latest.json"
    payload = {
        "generated_at": stamp,
        "environment": "isolated-.venv-ragas",
        "note": "Not interchangeable with openai_llm_judge scores without disclosure.",
        "result": result,
    }
    text = json.dumps(payload, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    latest.write_text(text, encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Wrote {path}")
    if result.get("status") != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
