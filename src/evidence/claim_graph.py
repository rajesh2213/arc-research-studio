"""Claim-graph honesty helpers . Inferences must never be presented as published evidence. Claims without spans
must be labelled as inferences (or insufficient), not as supported literature."""

from __future__ import annotations

from typing import Any

from contracts.evidence import Claim, claim_is_traceable
from contracts.enums import EVIDENCE_CLASSES


class ClaimGraphError(ValueError):
    """A claim or report row violates provenance honesty rules."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = [dict(item) for item in errors]
        lines = [f"{item['field']}: {item['message']}" for item in self.errors]
        super().__init__("Claim graph honesty violations:\n" + "\n".join(lines))


_PUBLISHED_CLASSES = frozenset(
    {
        "background_knowledge",
        "published_extraction",
        "experimental_observation",
        "independent_verification",
        "human_reviewed_conclusion",
    }
)

_PUBLISHED_PRESENTATIONS = frozenset(
    {
        "supported",
        "published",
        "published_evidence",
        "literature",
        "evidence_backed_claim",
    }
)


def published_evidence_violations(rows: list[dict[str, Any]] | list[Claim]) -> list[dict[str, str]]:
    """Return mislabels where inference is dressed as published evidence."""
    violations: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        if isinstance(row, Claim):
            data = row.model_dump(mode="json")
        elif isinstance(row, dict):
            data = row
        else:
            continue
        claim_id = str(data.get("claim_id") or f"row-{index}")
        classes = data.get("evidence_classes") or []
        if isinstance(classes, str):
            classes = [classes]
        is_inference = bool(data.get("is_inference")) or data.get("evidence_class") == "inference" or (
            "inference" in classes and not (data.get("evidence_span_ids") or [])
        )
        presented_as = str(
            data.get("presented_as") or data.get("category") or data.get("support_status") or ""
        )
        if is_inference and any(item in _PUBLISHED_CLASSES for item in classes):
            violations.append(
                {
                    "field": f"claims.{claim_id}.evidence_classes",
                    "code": "inference_as_published",
                    "message": "Inference must not carry published evidence classes.",
                }
            )
        if is_inference and presented_as in _PUBLISHED_PRESENTATIONS:
            violations.append(
                {
                    "field": f"claims.{claim_id}.presented_as",
                    "code": "inference_as_published",
                    "message": "Inference must not be presented as supported published evidence.",
                }
            )
        if data.get("presented_as") == "published_evidence" and not (
            data.get("evidence_span_ids") or data.get("evidence_references") or data.get("supporting_references")
        ):
            violations.append(
                {
                    "field": f"claims.{claim_id}",
                    "code": "published_without_spans",
                    "message": "Published evidence presentation requires span or source references.",
                }
            )
    return violations


def refuse_inference_as_published(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rewrite report/surface claim rows so inferences cannot look published."""
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        span_ids = [str(value) for value in (item.get("evidence_span_ids") or []) if value]
                                                                                         

        has_spans = bool(span_ids)
        marked_inference = bool(item.get("is_inference")) or item.get("evidence_class") == "inference"
        is_inference = marked_inference or not has_spans
        item["evidence_span_ids"] = span_ids
        item["is_inference"] = is_inference
        if is_inference:
            item["presented_as"] = "inference"
            item["evidence_classes"] = ["inference"]
            if item.get("category") == "supported":
                item["category"] = "insufficient"
                prior = str(item.get("basis") or "").strip()
                note = (
                    "Relabelled: statement without EvidenceSpan links cannot be reported "
                    "as supported published evidence."
                )
                item["basis"] = f"{prior} {note}".strip() if prior else note
        else:
            item["presented_as"] = "evidence_backed_claim"
            classes = [
                str(value)
                for value in (item.get("evidence_classes") or ["published_extraction"])
                if str(value) in EVIDENCE_CLASSES and str(value) != "inference"
            ]
            item["evidence_classes"] = classes or ["published_extraction"]
        item["traceable"] = bool(span_ids) or is_inference
        cleaned.append(item)

    violations = published_evidence_violations(cleaned)
    if not violations:
        return cleaned

    repaired: list[dict[str, Any]] = []
    for item in cleaned:
        claim_id = str(item.get("claim_id") or "")
        still_bad = any(
            claim_id and claim_id in violation.get("field", "") and violation.get("code") == "inference_as_published"
            for violation in violations
        )
        if still_bad or (
            item.get("presented_as") == "published_evidence" and not item.get("evidence_span_ids")
        ):
            item = {
                **item,
                "is_inference": True,
                "presented_as": "inference",
                "evidence_classes": ["inference"],
                "category": "insufficient" if item.get("category") == "supported" else item.get("category"),
            }
        repaired.append(item)
    return repaired


def annotate_research_claims(
    claims: list[Any],
    *,
    span_ids_by_claim: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Attach provenance fields to ResearchClaim dumps from the graph."""
    span_ids_by_claim = span_ids_by_claim or {}
    rows: list[dict[str, Any]] = []
    for claim in claims:
        if hasattr(claim, "model_dump"):
            data = claim.model_dump(mode="json")
        elif isinstance(claim, dict):
            data = dict(claim)
        else:
            continue
        claim_id = str(data.get("claim_id") or "")
        text = str(data.get("text") or data.get("statement") or "")
        spans = list(span_ids_by_claim.get(claim_id) or data.get("evidence_span_ids") or [])
        is_inference = bool(data.get("is_inference")) or not spans
        contract = Claim(
            claim_id=claim_id or "claim-unknown",
            statement=text or "(empty)",
            support_status="insufficient_evidence" if is_inference else "partially_supported",
            evidence_span_ids=spans,
            evidence_classes=["inference"] if is_inference else ["published_extraction"],
            is_inference=is_inference,
        )
        rows.append(
            {
                **data,
                "statement": text,
                "evidence_span_ids": spans,
                "is_inference": is_inference,
                "presented_as": "inference" if is_inference else "evidence_backed_claim",
                "evidence_classes": list(contract.evidence_classes),
                "traceable": claim_is_traceable(contract),
            }
        )
    return refuse_inference_as_published(rows)


def assert_claim_honesty(rows: list[dict[str, Any]]) -> None:
    """Raise ClaimGraphError when any row still mislabels inference as published."""
    violations = published_evidence_violations(rows)
    if violations:
        raise ClaimGraphError(violations)
