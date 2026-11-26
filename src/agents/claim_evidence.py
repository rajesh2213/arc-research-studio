"""Deterministic claim labels for one research-graph run.

A retrieved identifier shows that the source was supplied. Token overlap and
negation polarity do not establish that the source entails the claim, and they
are not a calibrated probability.
"""

from __future__ import annotations

import re
from typing import Any

from agents.research_schemas import ResearchClaim

UNSUPPORTED_REFERENCE = "Unsupported evidence reference"
CLAIM_ANALYSIS_FAILED = "Claim analysis failed"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEGATION = frozenset({"not", "no", "never", "without", "unlike", "contrary", "contradict"})
_QUOTE_MIN_CHARS = 12
_OVERLAP_MIN = 2

_QUOTED_BASIS = (
    "The claim text appears in the retrieved passage. Appearance does not establish entailment."
)
_CONTESTED_BASIS = (
    "Retrieved passages share content words and differ in negation. Both references are kept. "
    "The check does not decide which passage is correct."
)
_UNRESOLVED_BASIS = (
    "The retrieved passages differ in wording or scope, or a conflict was reported, "
    "but a negation check does not establish a contradiction."
)
_INSUFFICIENT_BASIS = (
    "The cited identifiers were retrieved. The retrieved text does not contain the claim. "
    "A citation is not entailment."
)
_SUPPLIED_CONFLICT_BASIS = (
    "A contradicting reference was supplied, and the retrieved wording does not establish "
    "that conflict. The relationship is unresolved."
)
_SCALE = "support_status is an evidence label, not a calibrated probability."


def assess_claims(
    synthesis: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> list[ResearchClaim]:
    """Build claim records from synthesis text and retrieved passages.

    Model-supplied claims are checked against retrieved ids. Their
    ``support_status`` is not kept. An unknown id raises ``ValueError`` with
    ``Unsupported evidence reference`` and is not copied into the result.
    """
    if not isinstance(synthesis, dict) or not isinstance(evidence, list):
        raise ValueError(CLAIM_ANALYSIS_FAILED)
    passages = _passages(evidence)
    retrieved = _retrieved_ids(evidence)
    cited = _known_ids(_string_list(synthesis.get("evidence_references")), retrieved)
    supplied = _supplied_claims(synthesis.get("claims"), retrieved)
    derived = [
        _build(f"claim-{index:03d}", text, passages, cited, reported_conflict=conflict)
        for index, (text, conflict) in enumerate(_statements(synthesis), start=1)
    ]
    claims = _merge(derived, supplied, passages, cited)
    if not claims:
        raise ValueError(CLAIM_ANALYSIS_FAILED)
    return claims


def uncertainty_summary(claims: list[ResearchClaim]) -> dict[str, Any]:
    """Count evidence labels. The counts are not probabilities."""
    counts = {status: 0 for status in ("supported", "contested", "insufficient", "unresolved")}
    for claim in claims:
        counts[claim.support_status] += 1
    return {
        "supported": counts["supported"],
        "contested": counts["contested"],
        "insufficient": counts["insufficient"],
        "unresolved": counts["unresolved"],
        "open_claim_ids": [claim.claim_id for claim in claims if claim.support_status != "supported"],
        "scale": _SCALE,
    }


def _statements(synthesis: dict[str, Any]) -> list[tuple[str, bool]]:
    rows: list[tuple[str, bool]] = []
    for key, conflict in (
        ("methods", False),
        ("agreements", False),
        ("contradictions", True),
        ("limitations", False),
    ):
        for value in _string_list(synthesis.get(key)):
            if value.strip():
                rows.append((value.strip(), conflict))
    return rows


def _supplied_claims(raw: Any, retrieved: set[str]) -> list[ResearchClaim]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(CLAIM_ANALYSIS_FAILED)
    claims: list[ResearchClaim] = []
    seen: set[str] = set()
    for item in raw:
        try:
            claim = item if isinstance(item, ResearchClaim) else ResearchClaim.model_validate(item)
        except ValueError as exc:
            raise ValueError(CLAIM_ANALYSIS_FAILED) from exc
        if claim.claim_id in seen:
            raise ValueError(CLAIM_ANALYSIS_FAILED)
        seen.add(claim.claim_id)
        refs = (
            claim.supporting_references
            + claim.contradicting_references
            + claim.unresolved_references
            + claim.cited_references
        )
        if any(reference not in retrieved for reference in refs):
            raise ValueError(UNSUPPORTED_REFERENCE)
        claims.append(claim)
    return claims


def _merge(
    derived: list[ResearchClaim],
    supplied: list[ResearchClaim],
    passages: dict[str, str],
    cited: list[str],
) -> list[ResearchClaim]:
    ordered = list(derived)
    positions = {claim.text.casefold(): index for index, claim in enumerate(ordered)}
    for claim in supplied:
        built = _build(claim.claim_id, claim.text, passages, cited, reported_conflict=False)
        merged = _merge_refs(built, claim)
        key = claim.text.casefold()
        if key in positions:
            current = ordered[positions[key]]
            merged = _merge_refs(current, claim)
            merged = merged.model_copy(update={"claim_id": current.claim_id})
            ordered[positions[key]] = merged
        else:
            ordered.append(merged)
            positions[key] = len(ordered) - 1
    return ordered


def _merge_refs(claim: ResearchClaim, supplied: ResearchClaim) -> ResearchClaim:
    supporting = list(claim.supporting_references)
    contradicting = list(claim.contradicting_references)
    unresolved = list(claim.unresolved_references)
    cited = list(claim.cited_references)
    status = claim.support_status
    verification = claim.verification
    basis = claim.basis
    for reference in supplied.contradicting_references:
        if reference in contradicting:
            continue
        if status == "contested":
            contradicting.append(reference)
        else:
            if reference not in unresolved:
                unresolved.append(reference)
            if status == "supported":
                status = "unresolved"
                verification = "unresolved_wording"
                basis = _SUPPLIED_CONFLICT_BASIS
    for reference in supplied.supporting_references + supplied.cited_references:
        if reference not in supporting and reference not in contradicting and reference not in cited:
            cited.append(reference)
    for reference in supplied.unresolved_references:
        if reference not in unresolved and reference not in supporting and reference not in contradicting:
            unresolved.append(reference)
    if status == "supported" and unresolved:
        status = "unresolved"
        verification = "unresolved_wording"
        basis = _SUPPLIED_CONFLICT_BASIS
    return claim.model_copy(
        update={
            "support_status": status,
            "supporting_references": _unique(supporting),
            "contradicting_references": _unique(contradicting),
            "unresolved_references": _unique(unresolved),
            "cited_references": _unique(cited),
            "verification": verification,
            "basis": basis,
        }
    )


def _build(
    claim_id: str,
    text: str,
    passages: dict[str, str],
    cited: list[str],
    *,
    reported_conflict: bool,
) -> ResearchClaim:
    claim_tokens = _tokens(text)
    claim_neg = bool(claim_tokens & _NEGATION)
    aligned: list[str] = []
    opposing: list[str] = []
    same_polarity: list[str] = []
    for reference, passage in sorted(passages.items()):
        content = (claim_tokens & _tokens(passage)) - _NEGATION
        quoted = _quoted(passage, text)
        if quoted:
            aligned.append(reference)
            continue
        if len(content) < _OVERLAP_MIN:
            continue
        passage_neg = bool(_tokens(passage) & _NEGATION)
        if passage_neg != claim_neg:
            opposing.append(reference)
        else:
            same_polarity.append(reference)
    if opposing and aligned:
        status = "contested"
        verification = "negation_polarity"
        basis = _CONTESTED_BASIS
        supporting = aligned
        contradicting = opposing
        unresolved: list[str] = []
    elif opposing and reported_conflict:
        status = "contested"
        verification = "negation_polarity"
        basis = _CONTESTED_BASIS
        supporting = []
        contradicting = opposing
        unresolved = []
    elif aligned and not opposing:
        status = "supported"
        verification = "quoted_in_source"
        basis = _QUOTED_BASIS
        supporting = aligned
        contradicting = []
        unresolved = []
    elif reported_conflict or same_polarity or opposing:
        status = "unresolved"
        verification = "unresolved_wording"
        basis = _UNRESOLVED_BASIS
        supporting = []
        contradicting = []
        unresolved = _unique(aligned + opposing + same_polarity + cited)
    else:
        status = "insufficient"
        verification = "citation_only"
        basis = _INSUFFICIENT_BASIS
        supporting = []
        contradicting = []
        unresolved = []
    return ResearchClaim(
        claim_id=claim_id,
        text=text,
        support_status=status,
        supporting_references=_unique(supporting),
        contradicting_references=_unique(contradicting),
        unresolved_references=_unique(unresolved),
        cited_references=_unique(cited),
        basis=basis,
        verification=verification,
    )


def _passages(evidence: list[dict[str, Any]]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}

    def add(reference: Any, text: Any) -> None:
        if not isinstance(reference, str) or not reference.strip():
            return
        if not isinstance(text, str) or not text.strip():
            return
        grouped.setdefault(reference.strip(), []).append(" ".join(text.split()))

    for item in evidence:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        result = item.get("result")
        if not isinstance(result, dict) or result.get("found") is not True or result.get("ok") is False:
            continue
        tool = item.get("tool")
        records: list[Any] = []
        if tool == "retrieve_evidence":
            records = result.get("evidence") or []
        elif tool == "federated_scholarly_search":
            # Materialized passages only — titles/metadata are not claim text.
            records = result.get("passages") or []
        elif tool == "query_research_graph":
            for relationship in result.get("relationships") or []:
                if isinstance(relationship, dict):
                    records.extend(relationship.get("evidence") or [])
        elif tool == "search_papers":
            for paper in result.get("papers") or []:
                if isinstance(paper, dict):
                    add(paper.get("id"), paper.get("abstract") or paper.get("text"))
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            add(record.get("chunk_id"), record.get("text"))
            add(record.get("paper_id"), record.get("text"))
    return {reference: " ".join(dict.fromkeys(parts)) for reference, parts in grouped.items()}


def _retrieved_ids(evidence: list[dict[str, Any]]) -> set[str]:
    from agents.research_graph import _citation_ids

    return _citation_ids(evidence)


def _known_ids(references: list[str], retrieved: set[str]) -> list[str]:
    return _unique([reference for reference in references if reference in retrieved])


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(CLAIM_ANALYSIS_FAILED)
    rows: list[str] = []
    for item in value:
        if isinstance(item, str):
            rows.append(item)
        else:
            raise ValueError(CLAIM_ANALYSIS_FAILED)
    return rows


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if len(token) > 2}


def _quoted(passage: str, claim: str) -> bool:
    folded = " ".join(claim.lower().split())
    if len(folded) < _QUOTE_MIN_CHARS:
        return False
    return folded in " ".join(passage.lower().split())


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
