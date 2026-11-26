from __future__ import annotations

from typing import Any

from .answer_metrics import (
    abstention_correctness,
    answer_schema_validity,
    citation_correctness,
    citation_coverage,
    claim_groundedness,
    normalize_answer_output,
)


class AnswerEvaluator:
    """Deterministic answer checks for ARC RAG outputs.

    Semantic Faithfulness / Answer Relevancy belong in ``RagasAnswerEvaluator``.
    Contradiction preservation belongs in ``ContradictionJudge``.
    """

    def evaluate(
        self,
        output: Any,
        *,
        retrieved_chunks: list[dict[str, Any]],
        answerable: bool = True,
        corpus_paper_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        errors: list[str] = []
        schema = answer_schema_validity(output)
        if not schema["valid"]:
            errors.extend(schema["errors"])

        if output is None or (isinstance(output, dict) and not str(output.get("answer") or "").strip()):
            if isinstance(output, dict) and output.get("evidence_sufficient") is False:
                pass  # abstention may have empty-ish answer text
            elif not isinstance(output, dict):
                errors.append("Empty or malformed answer output")

        normalized = normalize_answer_output(output if isinstance(output, dict) else {})
        claims = normalized["claims"]
        citations = normalized["citations"]

        citation_result = citation_correctness(
            claims,
            retrieved_chunks,
            top_level_citations=citations,
        )
        coverage = citation_coverage(claims)
        grounded = claim_groundedness(claims, retrieved_chunks)

        expected_abstention = not answerable
        actual_abstention = bool(normalized["insufficient_evidence"])
        abstention = abstention_correctness(expected_abstention, actual_abstention)

        # Optional corpus paper-id existence check for paper_ref values.
        paper_id_errors: list[dict[str, Any]] = []
        if corpus_paper_ids is not None:
            for citation in citations:
                ref = citation.get("paper_id") or citation.get("paper_ref")
                if not ref:
                    continue
                # paper_ref may be a title; only flag when it looks like an id and is unknown
                if ref in corpus_paper_ids:
                    continue
                # If any retrieved chunk uses this as title, accept it.
                titles = {c.get("paper_title") for c in retrieved_chunks}
                ids = {c.get("paper_id") for c in retrieved_chunks}
                if ref not in titles and ref not in ids and ref not in corpus_paper_ids:
                    paper_id_errors.append(
                        {"paper_ref": ref, "reason": "paper_ref not found in corpus/retrieved"}
                    )

        status = "ok" if schema["valid"] and not errors else "invalid_output"
        return {
            "status": status,
            "errors": errors + [e["reason"] for e in paper_id_errors],
            "schema": schema,
            "citation_correctness": citation_result,
            "citation_coverage": coverage,
            "claim_groundedness": grounded,
            "abstention": abstention,
            "paper_ref_errors": paper_id_errors,
            "n_claims": grounded["n_claims"],
            "zero_claim_answer": grounded["zero_claim_answer"],
        }
