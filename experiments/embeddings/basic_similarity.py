from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from embeddings.encoder import EmbeddingModel

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"


def load_papers() -> list[dict]:
    with PAPERS_PATH.open(encoding="utf-8-sig") as f:
        return json.load(f)


def paper_text(paper: dict) -> str:
    return f"{paper['title']}. {paper['text']}"


def print_pair(label: str, a: dict, b: dict, score: float) -> None:
    print(label)
    print(f"Paper A: [{a['id']}] {a['title']}")
    print(f"Paper B: [{b['id']}] {b['title']}")
    print(f"Similarity: {score:.2f}")
    print()


def main() -> None:
    papers = {p["id"]: p for p in load_papers()}
    encoder = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")

    related_ids = ("paper_001", "paper_003")
    unrelated_ids = ("paper_007", "paper_012")

    selected = [papers[i] for i in (*related_ids, *unrelated_ids)]
    vectors = encoder.encode([paper_text(p) for p in selected])
    by_id = {p["id"]: (p, vectors[i]) for i, p in enumerate(selected)}

    a, va = by_id[related_ids[0]]
    b, vb = by_id[related_ids[1]]
    print_pair("--- Related papers ---", a, b, encoder.similarity(va, vb))

    c, vc = by_id[unrelated_ids[0]]
    d, vd = by_id[unrelated_ids[1]]
    print_pair("--- Unrelated papers ---", c, d, encoder.similarity(vc, vd))


if __name__ == "__main__":
    main()
