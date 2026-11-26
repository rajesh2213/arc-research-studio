from __future__ import annotations

import re
from typing import Any


def normalize_answer_output(output: Any) -> dict[str, Any]:
    """Normalize ARC rag_answer.json shape into a claims-oriented view.

    ARC prompt schema uses:
      answer, citations[], reported_findings[], evidence_sufficient, ...
    Metrics also accept an explicit claims[] schema when present.
    """
    if not isinstance(output, dict):
        return {
            "answer": "",
            "claims": [],
            "citations": [],
            "insufficient_evidence": False,
            "raw": output,
        }

    citations = list(output.get("citations") or [])
    if isinstance(output.get("claims"), list):
        claims = list(output["claims"])
    elif "reported_findings" in output:
        # Explicit ARC findings list (possibly empty for abstentions).
        findings = output.get("reported_findings") or []
        claims = (
            [{"text": str(f), "citations": citations} for f in findings]
            if isinstance(findings, list)
            else []
        )
    elif output.get("answer"):
        claims = [{"text": str(output["answer"]), "citations": citations}]
    else:
        claims = []

    insufficient = output.get("insufficient_evidence")
    if insufficient is None:
        insufficient = output.get("evidence_sufficient") is False

    return {
        "answer": output.get("answer") if isinstance(output.get("answer"), str) else "",
        "claims": claims,
        "citations": citations,
        "insufficient_evidence": bool(insufficient),
        "raw": output,
    }


def citation_correctness(
    claims: list[dict[str, Any]] | None,
    retrieved_chunks: list[dict[str, Any]],
    *,
    top_level_citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate citation IDs/pages against retrieved evidence (not semantic support)."""
    chunk_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in retrieved_chunks
        if chunk.get("chunk_id")
    }

    citations: list[dict[str, Any]] = []
    if top_level_citations:
        citations.extend(c for c in top_level_citations if isinstance(c, dict))
    for claim in claims or []:
        if isinstance(claim, dict):
            citations.extend(
                c for c in (claim.get("citations") or []) if isinstance(c, dict)
            )

    total = 0
    valid = 0
    errors: list[dict[str, Any]] = []

    for citation in citations:
        total += 1
        chunk_id = citation.get("chunk_id")
        chunk = chunk_by_id.get(chunk_id) if chunk_id else None

        if chunk is None:
            errors.append({"chunk_id": chunk_id, "reason": "Chunk not in retrieved evidence"})
            continue

        paper_ref = citation.get("paper_id") or citation.get("paper_ref")
        chunk_paper = chunk.get("paper_id")
        chunk_title = chunk.get("paper_title")
        if paper_ref is not None and chunk_paper is not None:
            if paper_ref not in {chunk_paper, chunk_title}:
                errors.append(
                    {
                        "chunk_id": chunk_id,
                        "reason": "Chunk paper ID / title mismatch",
                        "paper_ref": paper_ref,
                        "chunk_paper_id": chunk_paper,
                    }
                )
                continue

        start = citation.get("page_start")
        end = citation.get("page_end")
        chunk_start = chunk.get("page_start")
        chunk_end = chunk.get("page_end")

        if start is not None and end is not None:
            try:
                start_i, end_i = int(start), int(end)
            except (TypeError, ValueError):
                errors.append({"chunk_id": chunk_id, "reason": "Non-integer page range"})
                continue
            if start_i > end_i:
                errors.append({"chunk_id": chunk_id, "reason": "Invalid page range"})
                continue
            if (
                chunk_start is not None
                and chunk_end is not None
                and (start_i < int(chunk_start) or end_i > int(chunk_end))
            ):
                errors.append({"chunk_id": chunk_id, "reason": "Page range not in chunk"})
                continue

        valid += 1

    return {
        "total_citations": total,
        "valid_citations": valid,
        "citation_validity": (valid / total) if total else None,
        "errors": errors,
    }


def abstention_correctness(
    expected_abstention: bool,
    actual_abstention: bool,
) -> dict[str, Any]:
    return {
        "expected_abstention": expected_abstention,
        "actual_abstention": actual_abstention,
        "correct": expected_abstention == actual_abstention,
    }


def citation_coverage(claims: list[dict[str, Any]]) -> dict[str, Any]:
    total_claims = len(claims)
    cited_claims = sum(1 for claim in claims if claim.get("citations"))
    return {
        "total_claims": total_claims,
        "cited_claims": cited_claims,
        "uncited_claims": total_claims - cited_claims,
        "coverage": (cited_claims / total_claims) if total_claims > 0 else None,
    }


def answer_schema_validity(output: Any) -> dict[str, Any]:
    """Accept either ARC rag_answer schema or an explicit claims schema."""
    errors: list[str] = []

    if not isinstance(output, dict):
        return {"valid": False, "errors": ["Output is not a dictionary"]}

    if not isinstance(output.get("answer"), str):
        errors.append("Answer must be a string")

    has_claims = isinstance(output.get("claims"), list)
    has_arc = isinstance(output.get("citations"), list) and (
        "evidence_sufficient" in output or "reported_findings" in output
    )

    if has_claims:
        for i, claim in enumerate(output.get("claims") or []):
            if not isinstance(claim, dict):
                errors.append(f"Claim {i} must be a dictionary")
                continue
            if not isinstance(claim.get("text"), str):
                errors.append(f"Claim {i} text must be a string")
            if not isinstance(claim.get("citations"), list):
                errors.append(f"Claim {i} citations must be a list")
        if "insufficient_evidence" in output and not isinstance(
            output.get("insufficient_evidence"), bool
        ):
            errors.append("'insufficient_evidence' must be a boolean.")
    elif has_arc:
        if not isinstance(output.get("citations"), list):
            errors.append("citations must be a list")
        if "evidence_sufficient" in output and not isinstance(
            output.get("evidence_sufficient"), bool
        ):
            errors.append("'evidence_sufficient' must be a boolean.")
        if "reported_findings" in output and not isinstance(
            output.get("reported_findings"), list
        ):
            errors.append("reported_findings must be a list")
    else:
        errors.append(
            "Output must include claims[] or ARC fields "
            "(citations + evidence_sufficient/reported_findings)"
        )

    return {"valid": len(errors) == 0, "errors": errors}


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEGATION = {"not", "no", "never", "without", "unlike", "contrary", "contradict"}


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


def claim_groundedness(
    claims: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic claim-level grounding against retrieved evidence.

    Distinguishes citation *presence* from semantic support:
    - supported: claim has token overlap with at least one cited chunk
    - contradicted: claim and cited chunk both have content but opposing
      negation polarity with shared content tokens (weak heuristic)
    - unsupported: no usable citation evidence for the claim

    Answers with zero factual claims are reported separately (ratios=None).
    """
    chunk_by_id = {
        c["chunk_id"]: c for c in retrieved_chunks if c.get("chunk_id")
    }

    if not claims:
        return {
            "n_claims": 0,
            "supported": 0,
            "contradicted": 0,
            "unsupported": 0,
            "supported_ratio": None,
            "contradicted_ratio": None,
            "unsupported_ratio": None,
            "zero_claim_answer": True,
            "per_claim": [],
        }

    per_claim: list[dict[str, Any]] = []
    supported = contradicted = unsupported = 0

    for claim in claims:
        text = str(claim.get("text") or "")
        claim_toks = _tokens(text)
        citations = [c for c in (claim.get("citations") or []) if isinstance(c, dict)]
        status = "unsupported"
        evidence_ids: list[str] = []

        cited_texts: list[str] = []
        for citation in citations:
            cid = citation.get("chunk_id")
            chunk = chunk_by_id.get(cid) if cid else None
            if chunk is None:
                continue
            evidence_ids.append(str(cid))
            cited_texts.append(str(chunk.get("text") or ""))
            support = citation.get("support")
            if isinstance(support, str) and support.strip():
                cited_texts.append(support)

        if cited_texts and claim_toks:
            evidence_toks = set().union(*(_tokens(t) for t in cited_texts))
            overlap = claim_toks & evidence_toks
            claim_neg = bool(claim_toks & _NEGATION)
            evid_neg = bool(evidence_toks & _NEGATION)
            content_overlap = overlap - _NEGATION
            if content_overlap and claim_neg != evid_neg and (claim_neg or evid_neg):
                status = "contradicted"
            elif len(overlap) >= max(2, len(claim_toks) // 5):
                status = "supported"
            else:
                status = "unsupported"
        elif not citations:
            status = "unsupported"

        if status == "supported":
            supported += 1
        elif status == "contradicted":
            contradicted += 1
        else:
            unsupported += 1

        per_claim.append(
            {
                "text": text[:240],
                "status": status,
                "cited_chunk_ids": evidence_ids,
            }
        )

    n = len(claims)
    return {
        "n_claims": n,
        "supported": supported,
        "contradicted": contradicted,
        "unsupported": unsupported,
        "supported_ratio": supported / n,
        "contradicted_ratio": contradicted / n,
        "unsupported_ratio": unsupported / n,
        "zero_claim_answer": False,
        "per_claim": per_claim,
    }
